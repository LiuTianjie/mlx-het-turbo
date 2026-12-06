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
)
from mlx_het_turbo.optimizations.memory import (
    configure_metal_memory,
    release_memory,
    requantize_module_linear_layers,
    should_use_low_ram_text_encoder,
)
from mlx_het_turbo.optimizations.taylorseer import SigmaTaylorSeer
from mlx_het_turbo.optimizations.zimage_ane import (
    Z_ANE_CACHE_SUBDIR,
    ZImageFastHeterogeneousRunner,
    is_zimage_ane_cache_ready,
)
from mlx_het_turbo.optimizations.zimage_fast import build_fast_zimage_vae_decoder

ZIMAGE_SPEC = ModelSpec(
    id="z-image-turbo",
    name="Z-Image-Turbo",
    tagline="6B DiT — ultra-fast bilingual generation with 4-to-9 step schedules.",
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
            description="Native 4-step Turbo schedule with compiled maskless Flash SDPA.",
            compute_steps=(0, 1, 2, 3),
            total_steps=4,
        ),
        QualityPreset(
            id="balanced",
            label="Balanced (5/8)",
            description="8-step schedule with TaylorSeer 5 anchor steps [0, 2, 5, 6, 7].",
            compute_steps=(0, 2, 5, 6, 7),
            total_steps=8,
        ),
        QualityPreset(
            id="exact",
            label="Exact (9/9)",
            description="Full 9-step official Z-Image-Turbo schedule with all zero-loss optimizations.",
            compute_steps=(0, 1, 2, 3, 4, 5, 6, 7, 8),
            total_steps=9,
        ),
    ),
    default_preset="balanced",
    optimizations=(
        "End-to-end Metal GPU + Apple Neural Engine (ANE) concurrent QKV + FFN (30L, FP16 headroom=64)",
        "Custom Metal fused QK-Norm (eps=1e-5) + RoPE + transpose kernel (7.7x prologue speedup)",
        "Per-block compiled DiT + packed q8 QKV/Gate+Up + maskless Flash SDPA (-5 GB RAM vs monolithic compile)",
        "Static caching of cap_embedder, 2-layer context_refiner, 3D RoPE & per-block FP16 VAE",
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
        self._runner: ZImageFastHeterogeneousRunner | None = None
        self._fast_vae: Callable[[mx.array], mx.array] | None = None
        self._presets = {p.id: p for p in self.spec.presets}

    @property
    def ane_active(self) -> bool:
        return bool(self._runner is not None and self._runner.ane_active)

    def load(self, models_root: Path, progress_cb: Callable[[str], None] | None = None) -> None:
        configure_metal_memory()
        model_dir = models_root / self.spec.local_dir
        if not model_dir.exists():
            raise FileNotFoundError(
                f"Model directory not found: {model_dir}. "
                f"Download {self.spec.hf_repo} into {model_dir} first."
            )

        if progress_cb:
            progress_cb("Loading Z-Image-Turbo 8-bit weights...")
        self._model = ZImage(
            model_path=str(model_dir),
            model_config=ModelConfig.z_image_turbo(),
        )

        if self._compress_text_encoder_4bit and self._model.text_encoder is not None:
            if progress_cb:
                progress_cb("Compressing resident text encoder to 4-bit...")
            requantize_module_linear_layers(self._model.text_encoder, target_bits=4, group_size=64)

        want_ane = is_zimage_ane_cache_ready(models_root) if self._use_ane_het is None else self._use_ane_het
        ane_dir = (models_root / Z_ANE_CACHE_SUBDIR) if (want_ane and is_zimage_ane_cache_ready(models_root)) else None
        if ane_dir is not None:
            mx.set_cache_limit(2048 * 1024 * 1024)
            if progress_cb:
                progress_cb("Loading 30-layer INT8 CoreML ANE QKV+FFN pool & fused Metal prologue...")
        elif progress_cb:
            progress_cb("Building fused-prologue per-block DiT runner & FP16 VAE decoder...")

        self._runner = ZImageFastHeterogeneousRunner(self._model.transformer, ane_cache_dir=ane_dir)
        self._fast_vae = build_fast_zimage_vae_decoder(self._model.vae)
        release_memory()

    def warmup(self) -> float:
        if self._model is None or self._runner is None or self._fast_vae is None:
            raise RuntimeError("Adapter must be loaded before warmup.")
        t0 = time.perf_counter()
        cap_feats = PromptEncoder.encode_prompt(
            prompt="warmup",
            tokenizer=self._model.tokenizers["z_image"],
            text_encoder=self._model.text_encoder,
        )
        mx.eval(cap_feats)

        w, h = self.spec.default_width, self.spec.default_height
        latents = ZImageLatentCreator.create_noise(seed=0, height=h, width=w)
        noise = self._runner(latents=latents, timestep=mx.array([0.0], dtype=mx.float32), cap_feats=cap_feats)
        mx.eval(noise)
        unpacked = ZImageLatentCreator.unpack_latents(latents, h, w)
        mx.eval(self._fast_vae(unpacked))
        self._runner.clear_cache()
        mx.clear_cache()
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
        mx.reset_peak_memory()
        t_all0 = time.perf_counter()

        # 1. Live prompt encoding
        if progress_cb:
            progress_cb(0, preset.total_steps, "Encoding prompt")
        t_txt0 = time.perf_counter()
        cap_feats = PromptEncoder.encode_prompt(
            prompt=prompt,
            tokenizer=self._model.tokenizers["z_image"],
            text_encoder=self._model.text_encoder,
        )
        mx.eval(cap_feats)
        t_txt = time.perf_counter() - t_txt0

        # 2. Compiled maskless-SDPA denoising loop + optional TaylorSeer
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
        used_ane = bool(self._runner.ane_active and (width // 16) * (height // 16) >= 1024)
        backend_label = self._runner.backend_summary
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

        # 3. Fast compiled FP16 VAE decode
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
        self._runner = None
        self._fast_vae = None
        self._model = None
        release_memory()
