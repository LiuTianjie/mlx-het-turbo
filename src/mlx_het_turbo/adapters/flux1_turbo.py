"""Optimized FLUX.1-schnell Turbo adapter for Apple Silicon MLX."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Callable

import mlx.core as mx
from mlx import nn
from mflux.models.common.config import ModelConfig
from mflux.models.common.config.config import Config
from mflux.models.common.vae.vae_util import VAEUtil
from mflux.models.flux.latent_creator.flux_latent_creator import FluxLatentCreator
from mflux.models.flux.model.flux_text_encoder.prompt_encoder import PromptEncoder
from mflux.models.flux.variants.txt2img.flux import Flux1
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
from mlx_het_turbo.core.chip import detect_chip_profile
from mlx_het_turbo.core.lora import HetLoRAOverlay
from mlx_het_turbo.optimizations.memory import (
    configure_metal_memory,
    release_memory,
    requantize_module_linear_layers,
    should_use_low_ram_text_encoder,
)
from mlx_het_turbo.optimizations.taylorseer import SigmaTaylorSeer

FLUX1_SCHNELL_SPEC = ModelSpec(
    id="flux1-schnell-turbo",
    name="FLUX.1-schnell Turbo",
    tagline="12B MMDiT — fast 2-step turbo & 4-step native rectified-flow generation on Apple Silicon.",
    hf_repo="mflux-community/FLUX.1-schnell-8bit",
    local_dir="flux1-schnell-mflux-q8",
    parameters="12.0B DiT + T5-XXL + CLIP-L",
    default_width=768,
    default_height=768,
    supported_sizes=((512, 512), (768, 768), (768, 1024), (1024, 768), (1024, 1024)),
    presets=(
        QualityPreset(
            id="turbo",
            label="Turbo (2/2)",
            description="2-step FLUX.1-schnell schedule for ultra-fast interactive drafts.",
            compute_steps=(0, 1),
            total_steps=2,
        ),
        QualityPreset(
            id="fast",
            label="Fast (4/4)",
            description="Official 4-step FLUX.1-schnell rectified-flow schedule with full fidelity.",
            compute_steps=(0, 1, 2, 3),
            total_steps=4,
        ),
    ),
    default_preset="fast",
    optimizations=(
        "Adaptive Metal buffer-pool & wired working-set governance for 12B MMDiT",
        "Auto 4-bit T5-XXL text encoder compression on <=24 GB unified memory Macs",
        "Bounded 32-entry T5-XXL + CLIP-L prompt embedding LRU cache (0.00s repeat prompts)",
        "Native mflux LoRA pass-through + zero-recompile HetLoRAOverlay GPU residual hooks",
    ),
)

_MAX_PROMPT_CACHE = 32
_LORA_KEY_PREFIXES = ("", "transformer.", "diffusion_model.", "base_model.model.")


class _OverlayLinearWrapper(nn.Module):
    """Lightweight reversible linear wrapper applying `HetLoRAOverlay` residuals on Metal GPU."""

    def __init__(self, base: nn.Module, target_key: str, overlay: HetLoRAOverlay) -> None:
        super().__init__()
        self.base = base
        self._target_key = target_key
        self._overlay = overlay

    def __call__(self, x: mx.array) -> mx.array:
        out = self.base(x)
        return self._overlay.apply(self._target_key, x, out)


def _match_overlay_key(module_path: str, overlay: HetLoRAOverlay) -> str | None:
    """Resolve an `overlay` target key matching `module_path` (with common Diffusers/Flux prefixes)."""
    adapters = overlay._adapters
    if not adapters:
        return None
    for prefix in _LORA_KEY_PREFIXES:
        cand = f"{prefix}{module_path}"
        if cand in adapters:
            return cand
    return None


def install_lora_overlay_hooks(transformer: nn.Module, overlay: HetLoRAOverlay) -> int:
    """Attach zero-recompile `HetLoRAOverlay` hooks onto matching linear projections in `transformer`."""
    if not overlay.active:
        return 0
    hooked = 0

    def _visit(parent: nn.Module, prefix: str) -> None:
        nonlocal hooked
        for key, child in list(parent.children().items()):
            path = f"{prefix}.{key}" if prefix else key
            if isinstance(child, list):
                real_list = getattr(parent, key, child)
                for idx, item in enumerate(child):
                    item_path = f"{path}.{idx}"
                    if isinstance(item, _OverlayLinearWrapper):
                        matched = _match_overlay_key(item_path, overlay)
                        if matched is not None:
                            item._target_key = matched
                            item._overlay = overlay
                            hooked += 1
                    elif isinstance(item, (nn.Linear, nn.QuantizedLinear)):
                        matched = _match_overlay_key(item_path, overlay)
                        if matched is not None:
                            real_list[idx] = _OverlayLinearWrapper(item, matched, overlay)
                            hooked += 1
                    elif isinstance(item, nn.Module):
                        _visit(item, item_path)
            elif isinstance(child, _OverlayLinearWrapper):
                matched = _match_overlay_key(path, overlay)
                if matched is not None:
                    child._target_key = matched
                    child._overlay = overlay
                    hooked += 1
            elif isinstance(child, (nn.Linear, nn.QuantizedLinear)):
                matched = _match_overlay_key(path, overlay)
                if matched is not None:
                    setattr(parent, key, _OverlayLinearWrapper(child, matched, overlay))
                    hooked += 1
            elif isinstance(child, nn.Module):
                _visit(child, path)

    _visit(transformer, "")
    return hooked


def remove_lora_overlay_hooks(transformer: nn.Module) -> int:
    """Restore original unwrapped linear projections previously hooked by `install_lora_overlay_hooks`."""
    restored = 0

    def _visit(parent: nn.Module) -> None:
        nonlocal restored
        for key, child in list(parent.children().items()):
            if isinstance(child, list):
                real_list = getattr(parent, key, child)
                for idx, item in enumerate(child):
                    if isinstance(item, _OverlayLinearWrapper):
                        real_list[idx] = item.base
                        restored += 1
                    elif isinstance(item, nn.Module):
                        _visit(item)
            elif isinstance(child, _OverlayLinearWrapper):
                setattr(parent, key, child.base)
                restored += 1
            elif isinstance(child, nn.Module):
                _visit(child)

    _visit(transformer)
    return restored


class Flux1TurboAdapter(BaseImageAdapter):
    """Apple Silicon MLX adapter for FLUX.1-schnell using real `mflux` 0.24+ pipelines."""

    spec = FLUX1_SCHNELL_SPEC

    def __init__(
        self,
        compress_text_encoder_4bit: bool | None = None,
        quantize: int | None = None,
        lora_paths: list[str] | None = None,
        lora_scales: list[float] | None = None,
        bake_lora: bool = True,
        lora_overlay: HetLoRAOverlay | None = None,
    ) -> None:
        self._compress_text_encoder_4bit = (
            should_use_low_ram_text_encoder() if compress_text_encoder_4bit is None else compress_text_encoder_4bit
        )
        self._quantize = quantize
        self._lora_paths = list(lora_paths) if lora_paths else None
        self._lora_scales = list(lora_scales) if lora_scales else None
        self._bake_lora = bool(bake_lora)
        self._lora_overlay = lora_overlay if lora_overlay is not None else HetLoRAOverlay()

        self._model: Flux1 | None = None
        self._hooked_overlay_layers: int = 0
        self._last_dims: tuple[int, int] | None = None
        self._presets = {p.id: p for p in self.spec.presets}
        self._chip = detect_chip_profile()

    @property
    def ane_active(self) -> bool:
        return False

    @property
    def lora_overlay(self) -> HetLoRAOverlay:
        return self._lora_overlay

    @property
    def hooked_overlay_layers(self) -> int:
        return self._hooked_overlay_layers

    def attach_lora_overlay(
        self,
        path: Path | str,
        strength: float = 1.0,
        dtype: mx.Dtype = mx.bfloat16,
    ) -> int:
        """Load a LoRA `.safetensors` file into `HetLoRAOverlay` and hook matching transformer layers."""
        loaded = self._lora_overlay.load_safetensors(path=path, strength=strength, dtype=dtype)
        if self._model is not None and self._lora_overlay.active:
            self._hooked_overlay_layers = install_lora_overlay_hooks(self._model.transformer, self._lora_overlay)
        return loaded

    def sync_lora_overlay_hooks(self) -> int:
        """Install or refresh `HetLoRAOverlay` hooks on the currently loaded Flux transformer."""
        if self._model is None:
            return 0
        if not self._lora_overlay.active:
            remove_lora_overlay_hooks(self._model.transformer)
            self._hooked_overlay_layers = 0
            return 0
        self._hooked_overlay_layers = install_lora_overlay_hooks(self._model.transformer, self._lora_overlay)
        return self._hooked_overlay_layers

    def clear_lora_overlay(self) -> None:
        """Clear dynamic residual LoRA adapters and restore base linear layers."""
        self._lora_overlay.clear()
        if self._model is not None:
            remove_lora_overlay_hooks(self._model.transformer)
        self._hooked_overlay_layers = 0

    def load(self, models_root: Path, progress_cb: Callable[[str], None] | None = None) -> None:
        configure_metal_memory(ane_active=False)
        model_dir, _source = resolve_model_dir(self.spec, models_root)
        if model_dir is None:
            expected = models_root / self.spec.local_dir
            raise FileNotFoundError(
                f"Model directory not found at {expected}, MLX_HET_TURBO_MODELS_DIR, or Hugging Face Hub cache. "
                f"Download {self.spec.hf_repo} into {expected} first."
            )

        if progress_cb:
            progress_cb("Loading FLUX.1-schnell weights via mflux...")
        self._model = Flux1(
            quantize=self._quantize,
            model_path=str(model_dir),
            lora_paths=self._lora_paths,
            lora_scales=self._lora_scales,
            bake_lora=self._bake_lora,
            model_config=ModelConfig.schnell(),
        )

        if self._compress_text_encoder_4bit and self._model.t5_text_encoder is not None:
            if progress_cb:
                progress_cb("Compressing T5-XXL text encoder to 4-bit for low-RAM headroom...")
            requantize_module_linear_layers(self._model.t5_text_encoder, target_bits=4, group_size=32)

        if self._lora_overlay.active:
            if progress_cb:
                progress_cb("Attaching zero-recompile HetLoRAOverlay hooks to FLUX.1 transformer...")
            self._hooked_overlay_layers = install_lora_overlay_hooks(self._model.transformer, self._lora_overlay)
        else:
            self._hooked_overlay_layers = 0

        self._last_dims = None
        release_memory()

    def _encode(self, prompt: str, use_cache: bool = True) -> tuple[mx.array, mx.array]:
        assert self._model is not None
        cache = self._model.prompt_cache if use_cache else {}
        if use_cache and len(cache) >= _MAX_PROMPT_CACHE and prompt not in cache:
            oldest_key = next(iter(cache))
            cache.pop(oldest_key, None)

        prompt_embeds, pooled_prompt_embeds = PromptEncoder.encode_prompt(
            prompt=prompt,
            prompt_cache=cache,
            t5_tokenizer=self._model.tokenizers["t5"],
            clip_tokenizer=self._model.tokenizers["clip"],
            t5_text_encoder=self._model.t5_text_encoder,
            clip_text_encoder=self._model.clip_text_encoder,
        )
        mx.eval(prompt_embeds, pooled_prompt_embeds)
        return prompt_embeds, pooled_prompt_embeds

    def _backend_label(self) -> str:
        base = "Metal GPU (NAX)" if self._chip.has_gpu_nax else "Metal GPU"
        extras: list[str] = []
        if self._model is not None and getattr(self._model, "lora_paths", None):
            extras.append(f"{len(self._model.lora_paths)} LoRA")
        if self._hooked_overlay_layers > 0:
            extras.append(f"HetLoRA({self._hooked_overlay_layers})")
        return f"{base} + {' + '.join(extras)}" if extras else base

    def warmup(self) -> float:
        if self._model is None:
            raise RuntimeError("Adapter must be loaded before warmup.")
        t0 = time.perf_counter()
        prompt_embeds, pooled_prompt_embeds = self._encode("warmup", use_cache=False)

        for sz in (512, 768):
            cfg = Config(
                width=sz,
                height=sz,
                guidance=0.0,
                scheduler="linear",
                model_config=self._model.model_config,
                num_inference_steps=2,
            )
            latents = FluxLatentCreator.create_noise(seed=0, height=sz, width=sz)
            noise = self._model.transformer(
                t=0,
                config=cfg,
                hidden_states=latents,
                prompt_embeds=prompt_embeds,
                pooled_prompt_embeds=pooled_prompt_embeds,
            )
            mx.eval(noise)
            del noise
            mx.clear_cache()

            unpacked = FluxLatentCreator.unpack_latents(latents=latents, height=sz, width=sz)
            decoded = VAEUtil.decode(vae=self._model.vae, latent=unpacked, tiling_config=self._model.tiling_config)
            mx.eval(decoded)
            del latents, unpacked, decoded
            release_memory()

        del prompt_embeds, pooled_prompt_embeds
        self._model.prompt_cache.clear()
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
        if self._model is None:
            raise RuntimeError("Adapter is not loaded.")

        preset = self._presets.get(preset_id or self.spec.default_preset, self._presets[self.spec.default_preset])
        if self._last_dims is not None and self._last_dims != (width, height):
            release_memory()
        self._last_dims = (width, height)

        mx.reset_peak_memory()
        t_all0 = time.perf_counter()

        # 1. T5-XXL + CLIP-L prompt encoding
        if progress_cb:
            progress_cb(0, preset.total_steps, "Encoding prompt (T5-XXL + CLIP-L)")
        t_txt0 = time.perf_counter()
        prompt_embeds, pooled_prompt_embeds = self._encode(prompt, use_cache=True)
        t_txt = time.perf_counter() - t_txt0

        # 2. FLUX.1-schnell rectified-flow denoising loop
        cfg = Config(
            width=width,
            height=height,
            guidance=0.0,
            scheduler="linear",
            model_config=self._model.model_config,
            num_inference_steps=preset.total_steps,
        )
        sigmas = [float(s) for s in cfg.scheduler.sigmas.tolist()]
        latents = FluxLatentCreator.create_noise(seed=seed, height=height, width=width)
        mx.eval(latents)

        seer = SigmaTaylorSeer(set(preset.compute_steps))
        step_times: list[float] = []
        t_dit0 = time.perf_counter()

        for idx in range(preset.total_steps):
            ts = time.perf_counter()
            latents = cfg.scheduler.scale_model_input(latents, idx)
            s_cur = sigmas[idx]
            if seer.should_compute(idx):
                if progress_cb:
                    progress_cb(idx, preset.total_steps, f"FLUX.1 DiT step {idx + 1}/{preset.total_steps}")
                noise = self._model.transformer(
                    t=idx,
                    config=cfg,
                    hidden_states=latents,
                    prompt_embeds=prompt_embeds,
                    pooled_prompt_embeds=pooled_prompt_embeds,
                )
                seer.record(s_cur, noise)
            else:
                if progress_cb:
                    progress_cb(idx, preset.total_steps, f"TaylorSeer step {idx + 1}/{preset.total_steps}")
                noise = seer.predict(s_cur)
            latents = cfg.scheduler.step(noise=noise, timestep=idx, latents=latents)
            mx.eval(latents)
            step_times.append(round(time.perf_counter() - ts, 3))

        t_dit = time.perf_counter() - t_dit0
        mem_gb = float(mx.device_info().get("memory_size", 0)) / (1024**3)
        if mem_gb < 30.0 and width * height >= 768 * 768:
            mx.clear_cache()

        # 3. VAE decode
        if progress_cb:
            progress_cb(preset.total_steps, preset.total_steps, "Decoding VAE")
        t_vae0 = time.perf_counter()
        unpacked = FluxLatentCreator.unpack_latents(latents=latents, height=height, width=width)
        decoded = VAEUtil.decode(vae=self._model.vae, latent=unpacked, tiling_config=self._model.tiling_config)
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
            lora_paths=self._model.lora_paths,
            lora_scales=self._model.lora_scales,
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
                backend=self._backend_label(),
            ),
        )

    def unload(self) -> None:
        if self._model is not None:
            if self._hooked_overlay_layers > 0:
                remove_lora_overlay_hooks(self._model.transformer)
            self._model.prompt_cache.clear()
            self._model = None
        self._hooked_overlay_layers = 0
        self._last_dims = None
        configure_metal_memory(cache_limit_mb=0)
        release_memory()


__all__ = [
    "FLUX1_SCHNELL_SPEC",
    "Flux1TurboAdapter",
    "install_lora_overlay_hooks",
    "remove_lora_overlay_hooks",
]
