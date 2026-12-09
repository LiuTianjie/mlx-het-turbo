"""Optimized Z-Image-Turbo adapter for Apple Silicon MLX."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Callable

import mlx.core as mx
from mflux.models.common.config import ModelConfig
from mflux.models.common.config.config import Config
from mflux.models.z_image.latent_creator import ZImageLatentCreator
from mflux.models.z_image.model.z_image_text_encoder.prompt_encoder import PromptEncoder
from mflux.models.z_image.variants.z_image import ZImage
from mflux.utils.image_util import ImageUtil

from mlx_het_turbo.adapters.base import (
    BaseImageAdapter,
    GenerationResult,
    ModelSpec,
    ProgressCallback,
    QualityPreset,
    StepTelemetry,
    resolve_model_dir,
)
from mlx_het_turbo.core.tuner import ensure_host_calibrated
from mlx_het_turbo.optimizations.fast_text import FastZImageTextEncoder
from mlx_het_turbo.optimizations.memory import (
    configure_metal_memory,
    release_memory,
    requantize_module_linear_layers,
    should_use_low_ram_text_encoder,
)
from mlx_het_turbo.optimizations.ssd_flash import FlashZImageTextEncoder, select_flash_memory_policy
from mlx_het_turbo.optimizations.taylorseer import SigmaTaylorSeer
from mlx_het_turbo.optimizations.zimage_ane import (
    Z_ANE_CACHE_SUBDIR,
    ZImageFastHeterogeneousRunner,
    export_zimage_ane_cache,
    is_zimage_ane_cache_ready,
    select_zimage_ane_slices,
)
from mlx_het_turbo.optimizations.zimage_fast import build_fast_zimage_vae_decoder

ZIMAGE_SPEC = ModelSpec(
    id="z-image-turbo",
    name="Z-Image-Turbo",
    tagline="6B DiT — sub-10s native 4-step & 9-step bilingual generation on Apple Silicon.",
    hf_repo="mflux-community/z-image-turbo-mflux-q8",
    local_dir="z-image-turbo-mflux-q8",
    parameters="6.0B DiT + Qwen3-4B",
    default_width=768,
    default_height=768,
    supported_sizes=((512, 512), (768, 768), (768, 1024), (1024, 768), (1024, 1024)),
    presets=(
        QualityPreset(
            id="fast",
            label="Fast (4/4)",
            description="Native 4-step Z-Image-Turbo schedule — sub-10s zero-loss generation.",
            compute_steps=(0, 1, 2, 3),
            total_steps=4,
        ),
        QualityPreset(
            id="balanced",
            label="Balanced (6/6)",
            description="Native 6-step shifted linear schedule — zero trajectory extrapolation.",
            compute_steps=(0, 1, 2, 3, 4, 5),
            total_steps=6,
        ),
        QualityPreset(
            id="exact",
            label="Exact (9/9)",
            description="Full 9-step Z-Image-Turbo schedule with all zero-loss optimizations.",
            compute_steps=(0, 1, 2, 3, 4, 5, 6, 7, 8),
            total_steps=9,
        ),
    ),
    default_preset="fast",
    optimizations=(
        "Zero-copy IOSurface Metal GPU + 16-core ANE concurrent QKV + FFN (30L, headroom=64)",
        "Apple 'LLM-in-a-Flash' sequential read-only NVMe text offload (0 SSD writes, 0.00s 32-LRU)",
        "Stacked 30-layer adaLN + constant-captured shapeless SDPA across 512/768/1024px",
        "Pure NHWC FP16 + 4-way tiled mid-attn VAE (~0.18s @ 512px, ~0.53s @ 768px, ~1.06s @ 1024px)",
    ),
)


class ZImageTurboAdapter(BaseImageAdapter):
    spec = ZIMAGE_SPEC

    def __init__(
        self,
        compress_text_encoder_4bit: bool | None = None,
        use_ane_het: bool | None = None,
    ) -> None:
        self._compress_text_encoder_4bit = (
            should_use_low_ram_text_encoder() if compress_text_encoder_4bit is None else compress_text_encoder_4bit
        )
        self._use_ane_het = use_ane_het
        self._model: ZImage | None = None
        self._fast_text: FlashZImageTextEncoder | FastZImageTextEncoder | None = None
        self._runner: ZImageFastHeterogeneousRunner | None = None
        self._fast_vae: Callable[[mx.array], mx.array] | None = None
        self._warmup_feats: mx.array | None = None
        self._last_dims: tuple[int, int] | None = None
        self._presets = {p.id: p for p in self.spec.presets}

    @property
    def ane_active(self) -> bool:
        return bool(self._runner is not None and self._runner.ane_active)

    def load(self, models_root: Path, progress_cb: Callable[[str], None] | None = None) -> None:
        configure_metal_memory()
        model_dir, _source = resolve_model_dir(self.spec, models_root)
        if model_dir is None:
            expected = models_root / self.spec.local_dir
            raise FileNotFoundError(
                f"Model directory not found at {expected}, MLX_HET_TURBO_MODELS_DIR, or Hugging Face Hub cache. "
                f"Download {self.spec.hf_repo} into {expected} first."
            )

        # One-click first-run auto-adaptation:
        # 1) Compile CoreML INT8 ANE shards (MIL on M4+, NNv7 on M1–M3) BEFORE heavy MLX weights occupy RAM.
        # 2) Run 4-second Auto-Nash silicon calibration once if `chip_profile.json` does not exist yet.
        if (
            self._use_ane_het is not False
            and not is_zimage_ane_cache_ready(models_root)
            and (model_dir / "transformer" / "model.safetensors.index.json").is_file()
        ):
            try:
                if progress_cb:
                    progress_cb("Compiling 30-layer CoreML ANE cache for your Apple Silicon (one-time)...")
                export_zimage_ane_cache(
                    models_root,
                    workers=4,
                    progress_cb=(
                        (lambda done, total, msg: progress_cb(f"Compiling ANE cache ({done}/{total}) — {msg}"))
                        if progress_cb
                        else None
                    ),
                )
            except Exception as exc:
                if progress_cb:
                    progress_cb(f"ANE auto-compile skipped ({exc}); continuing on Metal GPU...")

        ensure_host_calibrated(models_root=models_root, progress_cb=progress_cb)

        if progress_cb:
            progress_cb("Loading Z-Image-Turbo 8-bit weights...")
        self._model = ZImage(
            model_path=str(model_dir),
            model_config=ModelConfig.z_image_turbo(),
        )

        stream_te, use_bf16, ane_win = select_flash_memory_policy("zimage")
        if self._compress_text_encoder_4bit and not stream_te and self._model.text_encoder is not None:
            if progress_cb:
                progress_cb("Compressing resident text encoder to 4-bit...")
            requantize_module_linear_layers(self._model.text_encoder, target_bits=4, group_size=32)

        if self._model.text_encoder is not None and "z_image" in getattr(self._model, "tokenizers", {}):
            if progress_cb:
                mode_lbl = "SSD sequential mmap" if stream_te else "resident"
                progress_cb(f"Configuring unpadded causal-GQA Qwen3-4B text encoder ({mode_lbl})...")
            self._fast_text = FlashZImageTextEncoder(
                model_dir=model_dir,
                tokenizer=self._model.tokenizers["z_image"],
                initial_te=self._model.text_encoder,
                stream_from_ssd=False,
                pack_mlp=not stream_te,
            )
            # Staggered peak elimination: pre-encode warmup token while DiT is still 6.1 GB q8,
            # then drop the 4.2 GB text encoder BEFORE expanding DiT to 12 GB BF16 + ANE!
            self._warmup_feats = self._fast_text("warmup", use_cache=False)
            if stream_te:
                self._fast_text.stream_from_ssd = True
                self._model.text_encoder = None
                self._fast_text.offload()
        else:
            self._fast_text = None
            self._warmup_feats = None

        want_ane = is_zimage_ane_cache_ready(models_root) if self._use_ane_het is None else self._use_ane_het
        ane_dir = (models_root / Z_ANE_CACHE_SUBDIR) if (want_ane and is_zimage_ane_cache_ready(models_root)) else None
        configure_metal_memory(ane_active=ane_dir is not None)
        if ane_dir is not None and progress_cb:
            progress_cb(f"Loading 30-layer IOSurface INT8 ANE QKV+FFN pool (win={ane_win}) & Metal graphs...")
        elif progress_cb:
            progress_cb("Building shared-graph DiT runner & pure-NHWC FP16 VAE decoder...")

        self._runner = ZImageFastHeterogeneousRunner(
            self._model.transformer,
            ane_cache_dir=ane_dir,
            use_bf16_gpu=use_bf16,
            window_size=ane_win,
        )
        self._fast_vae = build_fast_zimage_vae_decoder(self._model.vae)
        self._last_dims = None
        release_memory()

    def _encode(self, prompt: str, use_cache: bool = True) -> mx.array:
        assert self._model is not None
        if self._fast_text is not None:
            return self._fast_text(prompt, use_cache=use_cache)
        cap_feats = PromptEncoder.encode_prompt(
            prompt=prompt,
            tokenizer=self._model.tokenizers["z_image"],
            text_encoder=self._model.text_encoder,
        )
        mx.eval(cap_feats)
        return cap_feats

    def warmup(self) -> float:
        if self._model is None or self._runner is None or self._fast_vae is None:
            raise RuntimeError("Adapter must be loaded before warmup.")
        t0 = time.perf_counter()
        cap_feats_short = (
            self._warmup_feats
            if self._warmup_feats is not None
            else self._encode("warmup", use_cache=False)
        )
        self._warmup_feats = None

        for sz in (512, 768, 1024):
            latents = ZImageLatentCreator.create_noise(seed=0, height=sz, width=sz)
            noise = self._runner(latents=latents, timestep=mx.array([0.0], dtype=mx.float32), cap_feats=cap_feats_short)
            mx.eval(noise)
            del noise
            mx.clear_cache()
            unpacked = ZImageLatentCreator.unpack_latents(latents, sz, sz)
            mx.eval(self._fast_vae(unpacked))
            del latents, unpacked
            release_memory()

        del cap_feats_short
        self._runner.clear_cache()
        if self._fast_text is not None:
            self._fast_text.clear_cache()
        self._last_dims = None
        release_memory()
        return time.perf_counter() - t0

    def generate(
        self,
        prompt: str,
        width: int,
        height: int,
        seed: int,
        preset_id: str | None = None,
        progress_cb: ProgressCallback | None = None,
    ) -> GenerationResult:
        if self._model is None or self._runner is None or self._fast_vae is None:
            raise RuntimeError("Adapter is not loaded.")

        preset = self._presets.get(preset_id or self.spec.default_preset, self._presets[self.spec.default_preset])
        if self._last_dims is not None and self._last_dims != (width, height):
            release_memory()
        self._last_dims = (width, height)
        mx.reset_peak_memory()
        t_all0 = time.perf_counter()

        # 1. Prompt encoding
        if progress_cb:
            progress_cb(0, preset.total_steps, "Encoding prompt")
        t_txt0 = time.perf_counter()
        cap_feats = self._encode(prompt, use_cache=True)
        t_txt = time.perf_counter() - t_txt0

        # 2. Shared-graph IOSurface GPU+ANE denoising loop
        cfg = Config(
            width=width,
            height=height,
            guidance=0.0,
            scheduler="linear",
            model_config=self._model.model_config,
            num_inference_steps=preset.total_steps,
        )
        sigmas = [float(s) for s in cfg.scheduler.sigmas.tolist()]
        latents = ZImageLatentCreator.create_noise(seed=seed, height=height, width=width)
        mx.eval(latents)

        seer = SigmaTaylorSeer(set(preset.compute_steps))
        step_times: list[float] = []
        est_seq = (width // 16) * (height // 16) + 32
        used_ane = bool(self._runner.ane_active and self._runner._select_slices(est_seq)[1] > 0)
        backend_label = (
            self._runner.backend_summary
            if used_ane
            else ("Metal BF16 (Fused Prologue)" if self._runner.use_bf16_gpu else "Metal GPU (Fused Prologue)")
        )
        t_dit0 = time.perf_counter()

        for idx in range(preset.total_steps):
            ts = time.perf_counter()
            s_cur = sigmas[idx]
            if seer.should_compute(idx):
                if progress_cb:
                    tag = "GPU+ANE" if used_ane else "DiT"
                    progress_cb(idx, preset.total_steps, f"{tag} step {idx + 1}/{preset.total_steps}")
                sigma_t = cfg.scheduler.sigmas[idx].reshape((1,))
                timestep = mx.ones_like(sigma_t) - sigma_t
                velocity = self._runner(latents=latents, timestep=timestep, cap_feats=cap_feats)
                seer.record(s_cur, velocity)
            else:
                if progress_cb:
                    progress_cb(idx, preset.total_steps, f"TaylorSeer step {idx + 1}/{preset.total_steps}")
                velocity = seer.predict(s_cur)
            latents = cfg.scheduler.step(noise=velocity, timestep=idx, latents=latents)
            mx.eval(latents)
            step_times.append(round(time.perf_counter() - ts, 3))

        t_dit = time.perf_counter() - t_dit0
        # Only flush Metal cache before >=1024px VAE on <=24 GB Macs; on 32 GB+ Macs
        # keeping Metal's buffer pool hot saves 0.30-0.49s per VAE decode with 0 swapouts!
        mem_gb = float(mx.device_info().get("memory_size", 0)) / (1024**3)
        if mem_gb < 30.0 and width * height >= 768 * 768:
            mx.clear_cache()

        # 3. Pure NHWC FP16 fused-GroupNorm VAE decode
        if progress_cb:
            progress_cb(preset.total_steps, preset.total_steps, "Decoding VAE")
        t_vae0 = time.perf_counter()
        unpacked = ZImageLatentCreator.unpack_latents(latents, height, width)
        decoded = self._fast_vae(unpacked)
        mx.eval(decoded)
        t_vae = time.perf_counter() - t_vae0

        total_s = time.perf_counter() - t_all0
        peak_gb = mx.get_peak_memory() / 1e9

        gen_img = ImageUtil.to_image(
            decoded_latents=decoded,
            config=cfg,
            seed=seed,
            prompt=prompt,
            quantization=self._model.bits,
            generation_time=total_s,
        )
        self._runner.clear_cache()

        return GenerationResult(
            image=gen_img.image,
            seed=seed,
            width=width,
            height=height,
            model_id=self.spec.id,
            preset_id=preset.id,
            prompt=prompt,
            telemetry=StepTelemetry(
                text_encode_s=round(t_txt, 3),
                dit_s=round(t_dit, 3),
                vae_s=round(t_vae, 3),
                total_s=round(total_s, 3),
                peak_memory_gb=round(peak_gb, 2),
                computed_steps=len(preset.compute_steps),
                total_steps=preset.total_steps,
                per_step_s=step_times,
                backend=backend_label,
            ),
        )

    def unload(self) -> None:
        if self._runner is not None:
            self._runner.unload()
        if self._fast_text is not None:
            self._fast_text.clear_cache()
            self._fast_text = None
        self._runner = None
        self._fast_vae = None
        self._warmup_feats = None
        self._last_dims = None
        self._model = None
        configure_metal_memory(cache_limit_mb=0)
        release_memory()
