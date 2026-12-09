"""Optimized Qwen-Image-2.1-Turbo adapter for Apple Silicon MLX."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Callable

import mlx.core as mx
from mflux.models.common.config import ModelConfig
from mflux.models.common.config.config import Config
from mflux.models.qwen21.latent_creator.qwen21_latent_creator import Qwen21LatentCreator
from mflux.models.qwen21.model.qwen21_scheduler import Qwen21TurboScheduler
from mflux.models.qwen21.variants.txt2img.qwen_image_21 import QwenImage21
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
from mlx_het_turbo.optimizations.fast_text import FastQwen21TextEncoder
from mlx_het_turbo.optimizations.memory import (
    configure_metal_memory,
    release_memory,
    requantize_module_linear_layers,
    should_use_low_ram_text_encoder,
)
from mlx_het_turbo.optimizations.qwen21_ane_ffn import (
    ANE_CACHE_SUBDIR,
    NUM_LAYERS as ANE_NUM_LAYERS,
    Qwen21HeterogeneousRunner,
    is_ane_cache_ready,
    select_qwen21_ane_slices,
)
from mlx_het_turbo.optimizations.qwen21_fast_vae import build_fast_qwen21_vae_decoder
from mlx_het_turbo.optimizations.ssd_flash import FlashQwen21TextEncoder, select_flash_memory_policy
from mlx_het_turbo.optimizations.taylorseer import SigmaTaylorSeer

QWEN21_SPEC = ModelSpec(
    id="qwen-image-2.1-turbo",
    name="Qwen-Image-2.1-Turbo",
    tagline="7B DiT — photorealism, fine textures, and accurate Chinese/English typography.",
    hf_repo="OsaurusAI/Qwen-Image-2.1-Turbo-mflux-8bit",
    local_dir="Qwen-Image-2.1-Turbo-mflux-8bit",
    parameters="7.0B DiT + Qwen3-VL",
    default_width=768,
    default_height=768,
    supported_sizes=((512, 512), (768, 768), (768, 1024), (1024, 768), (1024, 1024)),
    presets=(
        QualityPreset(
            id="fast",
            label="Fast (4/8)",
            description="4-of-8 trajectory schedule (0,2,5,7) with SigmaTaylorSeer & GPU+ANE.",
            compute_steps=(0, 2, 5, 7),
            total_steps=8,
        ),
        QualityPreset(
            id="balanced",
            label="Balanced (6/8)",
            description="6-step schedule preserving structure and high-detail tail steps.",
            compute_steps=(0, 1, 3, 5, 6, 7),
            total_steps=8,
        ),
        QualityPreset(
            id="exact",
            label="Exact (8/8)",
            description="Full 8-step official sample_sigmas schedule — zero quality loss.",
            compute_steps=(0, 1, 2, 3, 4, 5, 6, 7),
            total_steps=8,
        ),
    ),
    default_preset="exact",
    optimizations=(
        "Zero-copy IOSurface Metal GPU + 16-core ANE concurrent QKV + SwiGLU FFN (up to 7.32 TF ANE)",
        "Apple 'LLM-in-a-Flash' sequential read-only NVMe Qwen3-VL offload (frees 8.8 GB, 0 SSD writes)",
        "Constant-captured shapeless SDPA + compiled text-KV builder across 512/768/1024px",
        "Scale-equivariant pure NHWC FP16 + fused RMSNorm VAE (~0.35s @ 512px, ~0.77s @ 768px, ~1.44s @ 1024px)",
    ),
)


class QwenImage21TurboAdapter(BaseImageAdapter):
    spec = QWEN21_SPEC

    def __init__(
        self,
        compress_text_encoder_4bit: bool | None = None,
        use_ane_het: bool | None = None,
        ane_layers: int = ANE_NUM_LAYERS,
    ) -> None:
        self._compress_text_encoder_4bit = (
            should_use_low_ram_text_encoder() if compress_text_encoder_4bit is None else compress_text_encoder_4bit
        )
        self._use_ane_het = use_ane_het
        self._ane_layers = ane_layers
        self._model: QwenImage21 | None = None
        self._fast_text: FlashQwen21TextEncoder | FastQwen21TextEncoder | None = None
        self._het_runner: Qwen21HeterogeneousRunner | None = None
        self._fast_vae: Callable[[mx.array], mx.array] | None = None
        self._warmup_pair: tuple[mx.array, mx.array] | None = None
        self._last_dims: tuple[int, int] | None = None
        self._presets = {p.id: p for p in self.spec.presets}

    @property
    def ane_active(self) -> bool:
        return self._het_runner is not None

    def load(self, models_root: Path, progress_cb: Callable[[str], None] | None = None) -> None:
        configure_metal_memory()
        model_dir, _source = resolve_model_dir(self.spec, models_root)
        if model_dir is None:
            expected = models_root / self.spec.local_dir
            raise FileNotFoundError(
                f"Model directory not found at {expected}, MLX_HET_TURBO_MODELS_DIR, or Hugging Face Hub cache. "
                f"Download {self.spec.hf_repo} into {expected} first."
            )

        if progress_cb:
            progress_cb("Loading Qwen-Image-2.1-Turbo 8-bit weights...")
        self._model = QwenImage21(
            model_path=str(model_dir),
            model_config=ModelConfig.qwen_image_21_turbo(),
        )

        stream_te, use_bf16, ane_win = select_flash_memory_policy("qwen21")
        if self._compress_text_encoder_4bit and not stream_te and self._model.text_encoder is not None:
            if progress_cb:
                progress_cb("Compressing resident Qwen3-VL text encoder to 4-bit...")
            requantize_module_linear_layers(self._model.text_encoder, target_bits=4, group_size=32)

        if self._model.text_encoder is not None and "qwen21" in getattr(self._model, "tokenizers", {}):
            if progress_cb:
                mode_lbl = "SSD sequential mmap" if stream_te else "resident"
                progress_cb(f"Configuring causal-GQA Qwen3-VL text encoder ({mode_lbl})...")
            self._fast_text = FlashQwen21TextEncoder(
                model_dir=model_dir,
                tokenizer=self._model.tokenizers["qwen21"],
                initial_te=self._model.text_encoder,
                stream_from_ssd=stream_te,
            )
            if stream_te:
                self._model.text_encoder = None
                # Staggered peak elimination: stream warmup prompt BEFORE 14 GB BF16 DiT + ANE load!
                self._warmup_pair = self._fast_text("warmup", use_cache=False)
                self._fast_text.offload()
            else:
                self._warmup_pair = None
        else:
            self._fast_text = None
            self._warmup_pair = None

        if progress_cb:
            progress_cb("Compiling scale-equivariant FP16 NHWC RMSNorm VAE decoder...")
        self._fast_vae = build_fast_qwen21_vae_decoder(self._model.vae)

        want_ane = is_ane_cache_ready(models_root, self._ane_layers) if self._use_ane_het is None else self._use_ane_het
        if want_ane and is_ane_cache_ready(models_root, self._ane_layers):
            if progress_cb:
                progress_cb(f"Loading {self._ane_layers}-layer IOSurface INT8 ANE QKV+FFN pool (win={ane_win})...")
            configure_metal_memory(ane_active=True)
            self._het_runner = Qwen21HeterogeneousRunner(
                transformer=self._model.transformer,
                cache_dir=models_root / ANE_CACHE_SUBDIR,
                active_layers=self._ane_layers,
                window_size=ane_win,
                use_bf16_gpu=use_bf16,
            )
        else:
            configure_metal_memory(ane_active=False)
            self._het_runner = None
        self._last_dims = None
        release_memory()

    def _encode(self, prompt: str, use_cache: bool = True) -> tuple[mx.array, mx.array]:
        assert self._model is not None
        if self._fast_text is not None:
            return self._fast_text(prompt, use_cache=use_cache)
        self._model.prompt_cache.clear()
        embeds, mask = self._model._encode_prompt(prompt)
        mx.eval(embeds, mask)
        return embeds, mask

    def warmup(self) -> float:
        if self._model is None or self._fast_vae is None:
            raise RuntimeError("Adapter must be loaded before warmup.")
        t0 = time.perf_counter()
        embeds, mask = (
            self._warmup_pair
            if self._warmup_pair is not None
            else self._encode("warmup", use_cache=False)
        )
        self._warmup_pair = None

        dit_fn = self._het_runner if self._het_runner is not None else self._model.transformer
        for sz in (512, 768, 1024):
            cfg = Config(
                width=sz,
                height=sz,
                guidance=1.0,
                scheduler=Qwen21TurboScheduler.for_model(self._model.model_config, "linear"),
                model_config=self._model.model_config,
                num_inference_steps=8,
            )
            latents = Qwen21LatentCreator.create_noise(seed=0, height=sz, width=sz).astype(ModelConfig.precision)
            noise = dit_fn(
                t=0,
                config=cfg,
                hidden_states=latents,
                encoder_hidden_states=embeds,
                encoder_hidden_states_mask=mask,
            )
            mx.eval(noise)
            del noise
            mx.clear_cache()
            unpacked = Qwen21LatentCreator.unpack_latents(latents=latents, height=sz, width=sz)
            mx.eval(self._fast_vae(unpacked))
            del latents, unpacked
            release_memory()

        del embeds, mask
        self._model.transformer.clear_text_cache()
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
        if self._model is None or self._fast_vae is None:
            raise RuntimeError("Adapter is not loaded.")

        preset = self._presets.get(preset_id or self.spec.default_preset, self._presets[self.spec.default_preset])
        if self._last_dims is not None and self._last_dims != (width, height):
            release_memory()
        self._last_dims = (width, height)
        mx.reset_peak_memory()
        t_all0 = time.perf_counter()

        # 1. Text encoding
        if progress_cb:
            progress_cb(0, preset.total_steps, "Encoding prompt")
        t_txt0 = time.perf_counter()
        embeds, mask = self._encode(prompt, use_cache=True)
        t_txt = time.perf_counter() - t_txt0

        # 2. Denoising loop
        cfg = Config(
            width=width,
            height=height,
            guidance=1.0,
            scheduler=Qwen21TurboScheduler.for_model(self._model.model_config, "linear"),
            model_config=self._model.model_config,
            num_inference_steps=preset.total_steps,
        )
        sigmas = [float(s) for s in cfg.scheduler.sigmas.tolist()]
        latents = Qwen21LatentCreator.create_noise(seed=seed, height=height, width=width).astype(ModelConfig.precision)
        mx.eval(latents)

        seer = SigmaTaylorSeer(set(preset.compute_steps))
        step_times: list[float] = []
        dit_fn = self._het_runner if self._het_runner is not None else self._model.transformer
        seq_len = (width // 16) * (height // 16)
        used_ane = self._het_runner is not None and self._het_runner._select_slices(seq_len)[1] > 0
        backend_label = (
            self._het_runner.backend_summary if used_ane and self._het_runner is not None else "Metal GPU"
        )
        t_dit0 = time.perf_counter()

        for idx in range(preset.total_steps):
            ts = time.perf_counter()
            latents = cfg.scheduler.scale_model_input(latents, idx)
            s_cur = sigmas[idx]
            if seer.should_compute(idx):
                if progress_cb:
                    tag = "GPU+ANE" if used_ane else "DiT"
                    progress_cb(idx, preset.total_steps, f"{tag} step {idx + 1}/{preset.total_steps}")
                velocity = dit_fn(
                    t=idx,
                    config=cfg,
                    hidden_states=latents,
                    encoder_hidden_states=embeds,
                    encoder_hidden_states_mask=mask,
                )
                seer.record(s_cur, velocity)
            else:
                if progress_cb:
                    progress_cb(idx, preset.total_steps, f"TaylorSeer step {idx + 1}/{preset.total_steps}")
                velocity = seer.predict(s_cur)
            latents = cfg.scheduler.step(noise=velocity, timestep=idx, latents=latents)
            mx.eval(latents)
            step_times.append(round(time.perf_counter() - ts, 3))

        t_dit = time.perf_counter() - t_dit0
        mem_gb = float(mx.device_info().get("memory_size", 0)) / (1024**3)
        if mem_gb < 30.0 and width * height >= 768 * 768:
            mx.clear_cache()

        # 3. Fast lossless FP16 NHWC RMSNorm VAE decode
        if progress_cb:
            progress_cb(preset.total_steps, preset.total_steps, "Decoding VAE")
        t_vae0 = time.perf_counter()
        unpacked = Qwen21LatentCreator.unpack_latents(latents=latents, height=height, width=width)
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
        if self._het_runner is not None:
            self._het_runner.unload()
            self._het_runner = None
        if self._fast_text is not None:
            self._fast_text.clear_cache()
            self._fast_text = None
        if self._model is not None:
            self._model.transformer.clear_text_cache()
            self._model.prompt_cache.clear()
        self._model = None
        self._fast_vae = None
        self._warmup_pair = None
        self._last_dims = None
        configure_metal_memory(cache_limit_mb=0)
        release_memory()
