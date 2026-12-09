"""Resident Apple Silicon Heterogeneous Audio-Video Adapter for MiniMax-H3 (Hailuo 3.0).

Unifies the 33.1B MiniMax-H3 joint Video + 32 kHz Stereo Audio engine into the same
`BaseMediaAdapter` lifecycle as Qwen-Image-2.1-Turbo, Z-Image-Turbo, and FLUX.1-schnell:
  - Automatic M1–M6+ / M5 Ultra / M6 Ultra Auto-Nash execution planning (`select_video_het_policy`)
  - Resident 50-layer DiT with zero-duplicate GPU + ANE QKV/SwiGLU concurrency (`fast_video_linear`)
  - Zero-swap 50-layer NVMe `FlashQwen3-VL-32B` text encoding (0 GB residual)
  - Official 24-layer `Sol-H3-VAE` non-causal clip decoder (4.1x faster, zero tile seams)
  - Exact MLX BigVGAN 32 kHz Stereo Audio VAE + `ffmpeg` synchronized MP4 muxer
"""

from __future__ import annotations

import gc
import math
import random
import tempfile
import time
from pathlib import Path
from typing import Callable

import mlx.core as mx
import numpy as np
from PIL import Image

from mlx_het_turbo.adapters.base import (
    BaseMediaAdapter,
    GenerationResult,
    ModelSpec,
    ProgressCallback,
    QualityPreset,
    StepTelemetry,
    VideoDurationSpec,
    resolve_model_dir,
)
from mlx_het_turbo.core.tuner import ensure_host_calibrated
from mlx_het_turbo.core.video_het import (
    MINIMAX_H3_SPEC,
    VideoHetPolicy,
    select_video_het_policy,
)
from mlx_het_turbo.optimizations.memory import release_memory
from mlx_het_turbo.optimizations.minimax_h3_het import (
    FRAME_PER_TOKEN,
    SIGMA_SHIFT_AUDIO,
    FlashQwen3VL32BEncoder,
    MiniMaxH3AudioVAEDecoder,
    MiniMaxH3HetRunner,
    MiniMaxH3VideoVAEDecoder,
    _default_video_shift_for_lora,
    _resolve_default_lora_path,
    _resolve_default_video_vae_path,
    _resolve_qwen3_tokenizer,
    _save_av_mp4,
    _vm_swapouts,
    build_h3_t2va_layout,
    export_minimax_h3_ane_cache,
    is_minimax_h3_ane_cache_ready,
    pdd_grid,
    resolve_minimax_h3_ane_cache_dir,
    time_shift_sigma,
)

MINIMAX_H3_ADAPTER_SPEC = ModelSpec(
    id="minimax-h3-turbo",
    name="MiniMax-H3 Turbo",
    tagline="33.1B Cinema Audio-Video DiT — 960x544 24fps video + 32 kHz stereo audio with Sol-H3-VAE.",
    hf_repo="Comfy-Org/MiniMax-H3",
    local_dir="MiniMax-H3-int8",
    parameters="33.1B DiT + Qwen3-VL-32B + Sol-H3-VAE + BigVGAN",
    default_width=960,
    default_height=544,
    supported_sizes=(
        (768, 448),
        (832, 480),
        (960, 544),
        (1024, 576),
        (1280, 704),
    ),
    presets=(
        QualityPreset(
            id="fast",
            label="Turbo 4-Step",
            description="Official 4-step v1.3 768p + Sol-H3-VAE (100% Full Attention, ~5.8m on M3 Max)",
            compute_steps=(0, 1, 2, 3),
            total_steps=4,
        ),
        QualityPreset(
            id="exact",
            label="Authentic 8-Step",
            description="Official 8-step v1.2 768p + Sol-H3-VAE (100% Full Attention, maximum micro-detail)",
            compute_steps=(0, 1, 2, 3, 4, 5, 6, 7),
            total_steps=8,
        ),
    ),
    default_preset="fast",
    optimizations=(
        "True Concurrent GPU+ANE QKV & SwiGLU (zero-copy IOSurface + DLPack, 32c/64c Dual-ANE on Ultra/M6)",
        "Bit-exact Fast-Q8 dequantize+BF16 GEMM (hits Metal 4 GPU-NAX on M5/M6)",
        "Zero-swap 50L NVMe FlashQwen3-VL-32B text stream (0 GB residual RAM)",
        "Official 24L Sol-H3-VAE non-causal whole-clip decoder (4.1x faster, zero tile seams)",
        "Native MLX BigVGAN 32 kHz stereo audio synthesis synchronized with video",
    ),
    capabilities=("txt2vid", "audio_video"),
    modality="video",
    default_num_frames=73,
    default_fps=24,
    supported_durations=(
        VideoDurationSpec(id="2s", label="2.3s (56f)", seconds=2.33, num_frames=56, latent_t=17),
        VideoDurationSpec(id="3s", label="3.0s (73f)", seconds=3.04, num_frames=73, latent_t=22),
        VideoDurationSpec(id="5s", label="5.2s (124f)", seconds=5.17, num_frames=124, latent_t=37),
    ),
    download_files=(
        (
            "Comfy-Org/MiniMax-H3",
            "split_files/diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors",
            "diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors",
        ),
        (
            "Comfy-Org/MiniMax-H3",
            "split_files/text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors",
            "text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors",
        ),
        (
            "Comfy-Org/MiniMax-H3",
            "vae/minimax_h3_sol_vae_fp16.safetensors",
            "vae/minimax_h3_sol_vae_fp16.safetensors",
        ),
        (
            "Comfy-Org/MiniMax-H3",
            "vae/minimax_h3_audio_vae_fp32.safetensors",
            "vae/minimax_h3_audio_vae_fp32.safetensors",
        ),
        (
            "lightx2v/Minimax-h3-Turbo",
            "minimax_h3_fl2v_turbo_4step_v1.3_768p_comfyui_bf16.safetensors",
            "loras/minimax_h3_fl2v_turbo_4step_v1.3_768p_comfyui_bf16.safetensors",
        ),
        (
            "lightx2v/Minimax-h3-Turbo",
            "minimax_h3_fl2v_turbo_8step_v1.2_768p_comfyui_bf16.safetensors",
            "loras/minimax_h3_fl2v_turbo_8step_v1.2_768p_comfyui_bf16.safetensors",
        ),
        (
            "Qwen/Qwen3-VL-32B-Instruct",
            "tokenizer.json",
            "tokenizer/tokenizer.json",
        ),
        (
            "Qwen/Qwen3-VL-32B-Instruct",
            "tokenizer_config.json",
            "tokenizer/tokenizer_config.json",
        ),
        (
            "Qwen/Qwen3-VL-32B-Instruct",
            "vocab.json",
            "tokenizer/vocab.json",
        ),
        (
            "Qwen/Qwen3-VL-32B-Instruct",
            "merges.txt",
            "tokenizer/merges.txt",
        ),
    ),
)


def align_h3_frames_to_latent_t(num_frames: int) -> tuple[int, int]:
    """Snap any requested frame count to MiniMax-H3's exact zero-pad `17*n + 5` rule -> `(frames, latent_t)`."""
    f = max(5, int(num_frames))
    # Pick closest valid 17*n + 5 (5, 22, 39, 56, 73, 90, 107, 124, ...)
    n = max(0, round((f - 5) / 17.0))
    snapped_f = 17 * n + 5
    latent_t = 5 * n + 2
    return snapped_f, latent_t


def compose_minimax_h3_prompt(visual_prompt: str, audio_prompt: str | None = None) -> str:
    """Compose MiniMax-H3's official 3-section multimodal prompt without altering pre-formatted prompts."""
    vis = visual_prompt.strip()
    if "integrated_multimodal_description:" in vis:
        return vis
    aud = (audio_prompt or "").strip()
    if not aud:
        return (
            f"integrated_multimodal_description: [Shot 1] {vis}\n\n"
            "overall_soundscape: Natural realistic ambient soundscape matching the visual scene.\n\n"
            "non_diegetic_music: N/A"
        )
    return (
        f"integrated_multimodal_description: [Shot 1] {vis}\n\n"
        f"overall_soundscape: {aud}\n\n"
        "non_diegetic_music: N/A"
    )


def is_minimax_h3_model_ready(models_root: Path) -> bool:
    """Return True when the core MiniMax-H3 DiT, text encoder, and VAEs are available."""
    resolved, _ = resolve_model_dir(MINIMAX_H3_ADAPTER_SPEC, models_root)
    if resolved is None:
        return False
    dit = resolved / "diffusion_models" / "minimax_h3_fl2va_pruned_int8_convrot.safetensors"
    te = resolved / "text_encoders" / "qwen3vl_32b_minimax_h3_int8_convrot.safetensors"
    v_vae = _resolve_default_video_vae_path(resolved)
    return dit.is_file() and te.is_file() and v_vae.is_file()


class MiniMaxH3TurboAdapter(BaseMediaAdapter):
    """Resident adapter keeping the active 50-layer MiniMax-H3 DiT hot in Unified Memory."""

    spec = MINIMAX_H3_ADAPTER_SPEC

    def __init__(self) -> None:
        self._model_root: Path | None = None
        self._policy: VideoHetPolicy | None = None
        self._runner: MiniMaxH3HetRunner | None = None
        self._loaded_lora_path: Path | None = None
        self._tokenizer = None
        self._ane_active: bool = False

    @property
    def ane_active(self) -> bool:
        return self._ane_active

    @property
    def execution_policy(self) -> VideoHetPolicy | None:
        return self._policy

    def _resolve_preset(self, preset_id: str | None) -> QualityPreset:
        pid = (preset_id or self.spec.default_preset).strip().lower()
        for p in self.spec.presets:
            if p.id == pid:
                return p
        return self.spec.presets[0]

    def _ensure_runner_for_steps(
        self,
        steps: int,
        progress_cb: Callable[[str], None] | None = None,
    ) -> tuple[MiniMaxH3HetRunner, Path | None]:
        assert self._model_root is not None
        assert self._policy is not None
        dit_path = self._model_root / "diffusion_models" / "minimax_h3_fl2va_pruned_int8_convrot.safetensors"
        lora_path = _resolve_default_lora_path(self._model_root, steps=steps)

        if self._runner is not None and self._loaded_lora_path == lora_path:
            return self._runner, lora_path

        # Close previous runner cleanly before switching LoRA (4-step <-> 8-step)
        if self._runner is not None:
            self._runner.close()
            self._runner = None
            self._loaded_lora_path = None
            release_memory()

        use_het = (self._policy.c_ane_ffn > 0) or (self._policy.c_ane_qkv > 0)
        ane_dir: Path | None = None
        if use_het:
            ane_dir = resolve_minimax_h3_ane_cache_dir(dit_path, lora_path=lora_path)
            if not is_minimax_h3_ane_cache_ready(dit_path, ane_dir, lora_path=lora_path):
                if progress_cb:
                    progress_cb(f"Compiling 50-layer ANE cache for {lora_path.name if lora_path else 'base'} (one-time)...")
                ane_dir, self._policy = export_minimax_h3_ane_cache(
                    dit_path,
                    ane_dir,
                    lora_path=lora_path,
                    policy=self._policy,
                    workers=4,
                )

        if progress_cb:
            progress_cb(f"Loading 50-layer MiniMax-H3 DiT ({self._policy.execution_mode})...")

        prev_limit = mx.set_cache_limit(256 * 1024 * 1024)
        _ = prev_limit
        gpu_qbits = None if self._policy.use_bf16_gpu else 8
        runner = MiniMaxH3HetRunner(
            dit_path,
            lora_path=lora_path,
            lora_strength=1.0,
            policy=self._policy,
            use_het=use_het,
            ane_cache_dir=ane_dir,
            gpu_quant_bits=gpu_qbits,
            attn_mode="full",
        ).open()
        self._runner = runner
        self._loaded_lora_path = lora_path
        self._ane_active = bool(use_het and runner._pool is not None)
        return runner, lora_path

    def load(self, models_root: Path, progress_cb: Callable[[str], None] | None = None) -> None:
        resolved, _source = resolve_model_dir(self.spec, models_root)
        if resolved is None:
            raise FileNotFoundError(
                f"MiniMax-H3 weights not found under {models_root / self.spec.local_dir}. "
                "Download via the Engine tab or `mlx-het-turbo download-model --model minimax-h3-turbo`."
            )
        dit_path = resolved / "diffusion_models" / "minimax_h3_fl2va_pruned_int8_convrot.safetensors"
        if not dit_path.is_file():
            raise FileNotFoundError(f"Missing MiniMax-H3 DiT checkpoint: {dit_path}")

        self._model_root = resolved
        ensure_host_calibrated(models_root=models_root, progress_cb=progress_cb)
        self._policy = select_video_het_policy(MINIMAX_H3_SPEC)
        if progress_cb:
            progress_cb(f"Loading Qwen3-VL tokenizer & planning {self._policy.execution_mode}...")
        self._tokenizer = _resolve_qwen3_tokenizer(resolved)
        default_preset = self._resolve_preset(self.spec.default_preset)
        self._ensure_runner_for_steps(default_preset.total_steps, progress_cb=progress_cb)

    def warmup(self) -> float:
        t0 = time.perf_counter()
        if self._runner is not None:
            # Lightweight prompt-independent Metal pipeline warmup (text refiner + rope table)
            dummy_txt = mx.zeros((1, 8, 5120), dtype=mx.bfloat16)
            ref = self._runner.refine_text(dummy_txt)
            mx.eval(ref)
            del dummy_txt, ref
            mx.clear_cache()
        return round(time.perf_counter() - t0, 3)

    def generate(
        self,
        prompt: str,
        width: int,
        height: int,
        seed: int,
        preset_id: str | None = None,
        progress_cb: ProgressCallback | None = None,
    ) -> GenerationResult:
        return self.generate_video(
            prompt=prompt,
            width=width,
            height=height,
            seed=seed,
            preset_id=preset_id,
            num_frames=self.spec.default_num_frames,
            fps=self.spec.default_fps,
            audio_prompt=None,
            output_video_path=None,
            progress_cb=progress_cb,
        )

    def generate_video(
        self,
        prompt: str,
        width: int,
        height: int,
        seed: int,
        preset_id: str | None = None,
        num_frames: int | None = None,
        fps: int | None = None,
        audio_prompt: str | None = None,
        output_video_path: Path | None = None,
        progress_cb: ProgressCallback | None = None,
    ) -> GenerationResult:
        if self._model_root is None or self._policy is None:
            raise RuntimeError("MiniMaxH3TurboAdapter is not loaded.")

        preset = self._resolve_preset(preset_id)
        steps = preset.total_steps
        eff_fps = int(fps or self.spec.default_fps)
        req_frames = int(num_frames or self.spec.default_num_frames)
        snapped_frames, latent_t = align_h3_frames_to_latent_t(req_frames)

        # MiniMax-H3 latent dims must be multiples of 32px (16x VAE * 2x2 DiT patch)
        eff_w = max(256, (int(width) // 32) * 32)
        eff_h = max(256, (int(height) // 32) * 32)
        lat_h, lat_w = eff_h // 16, eff_w // 16
        est_frames = sum(FRAME_PER_TOKEN[k % 5] for k in range(latent_t))
        audio_t = max(16, round((est_frames / float(eff_fps)) * 40.0))

        actual_seed = seed if seed >= 0 else random.randint(0, 2**31 - 1)
        mx.random.seed(actual_seed)
        np.random.seed(actual_seed)

        formatted_prompt = compose_minimax_h3_prompt(prompt, audio_prompt)
        te_path = self._model_root / "text_encoders" / "qwen3vl_32b_minimax_h3_int8_convrot.safetensors"
        v_vae_path = _resolve_default_video_vae_path(self._model_root)
        a_vae_path = self._model_root / "vae" / "minimax_h3_audio_vae_fp32.safetensors"

        mx.reset_peak_memory()
        swap_start = _vm_swapouts()
        t_total_0 = time.perf_counter()

        # 1. Switch/ensure resident DiT matches preset LoRA (4-step v1.3 vs 8-step v1.2)
        runner, lora_path = self._ensure_runner_for_steps(
            steps,
            progress_cb=(lambda msg: progress_cb(0, steps, msg)) if progress_cb else None,
        )
        eff_shift_v = _default_video_shift_for_lora(lora_path)
        eff_shift_a = float(SIGMA_SHIFT_AUDIO)

        # 2. Zero-swap 50-layer NVMe FlashQwen3-VL-32B text encoding
        if progress_cb:
            progress_cb(0, steps, "Encoding prompt (FlashQwen3-VL-32B NVMe 50L)")
        t_te0 = time.perf_counter()
        if self._tokenizer is None:
            self._tokenizer = _resolve_qwen3_tokenizer(self._model_root)
        enc = self._tokenizer(formatted_prompt, return_tensors="np", add_special_tokens=True)
        input_ids = [int(i) for i in enc["input_ids"][0].tolist()]
        te_encoder = FlashQwen3VL32BEncoder(te_path)
        text_states = te_encoder.encode(input_ids)
        del te_encoder
        gc.collect()
        mx.clear_cache()
        text_sec = time.perf_counter() - t_te0
        text_len = int(text_states.shape[1])

        # 3. 50-layer Resident Heterogeneous Audio-Video DiT Denoising (100% Full Attention)
        layout = build_h3_t2va_layout(text_len, latent_t, lat_h, lat_w, audio_t)
        sigmas_v = pdd_grid(steps, eff_shift_v)
        rng = np.random.default_rng(actual_seed)
        v_lat = mx.array(rng.standard_normal((1, 24, latent_t, lat_h, lat_w)).astype(np.float32))
        a_lat = mx.array(rng.standard_normal((1, 32, 2, audio_t)).astype(np.float32))

        t_dit0 = time.perf_counter()
        refined_txt = runner.refine_text(text_states)
        rope_cos_sin = runner.precompute_rope(layout["position_ids"])
        per_step_s: list[float] = []
        for s_idx in range(steps):
            if progress_cb:
                progress_cb(s_idx, steps, f"DiT Denoising Step {s_idx + 1}/{steps} ({self._policy.execution_mode})")
            sv0, sv1 = sigmas_v[s_idx], sigmas_v[s_idx + 1]
            sa0 = time_shift_sigma(sv0, eff_shift_v, eff_shift_a)
            sa1 = time_shift_sigma(sv1, eff_shift_v, eff_shift_a)
            ts0 = time.perf_counter()
            v_vel, a_vel = runner.step_forward(
                v_lat,
                a_lat,
                refined_txt,
                sv0,
                sv1,
                layout,
                rope_cos_sin,
                shift_video=eff_shift_v,
                shift_audio=eff_shift_a,
                force_full_step=True,
            )
            v_lat = v_lat + (sv1 - sv0) * v_vel
            a_lat = a_lat + (sa1 - sa0) * a_vel
            mx.eval(v_lat, a_lat)
            mx.clear_cache()
            per_step_s.append(round(time.perf_counter() - ts0, 3))
        dit_sec = time.perf_counter() - t_dit0
        del refined_txt, rope_cos_sin, text_states
        mx.clear_cache()

        # 4. Official 24-layer Sol-H3-VAE Whole-Clip Decoding (zero tile seams)
        if progress_cb:
            progress_cb(steps, steps, "Decoding Video (Sol-H3-VAE 24L)")
        t_v0 = time.perf_counter()
        v_dec = MiniMaxH3VideoVAEDecoder(v_vae_path)
        frames_rgb = v_dec.decode(v_lat)
        del v_dec
        mx.clear_cache()
        video_vae_sec = time.perf_counter() - t_v0

        # 5. Native MLX BigVGAN 32 kHz Stereo Audio Decoding + MP4 Muxing
        if progress_cb:
            progress_cb(steps, steps, "Synthesizing 32 kHz Stereo Audio (BigVGAN) + MP4 Mux")
        t_a0 = time.perf_counter()
        audio_sr = 32000
        has_audio = a_vae_path.is_file()
        if has_audio:
            a_dec = MiniMaxH3AudioVAEDecoder(a_vae_path)
            wav_2l = a_dec.decode(a_lat)
            del a_dec
        else:
            wav_2l = np.zeros((2, int((frames_rgb.shape[0] / float(eff_fps)) * audio_sr)), dtype=np.float32)

        if output_video_path is None:
            tmp_fd, tmp_name = tempfile.mkstemp(prefix="mlx_het_h3_", suffix=".mp4")
            import os

            os.close(tmp_fd)
            out_mp4 = Path(tmp_name)
        else:
            out_mp4 = Path(output_video_path)

        _save_av_mp4(frames_rgb, wav_2l, out_mp4, fps=eff_fps, sr=audio_sr)
        audio_vae_sec = time.perf_counter() - t_a0

        total_sec = time.perf_counter() - t_total_0
        peak_gb = mx.get_peak_memory() / (1024**3)
        swap_delta = max(0, _vm_swapouts() - swap_start)

        # Extract frame 0 as crisp gallery poster thumbnail
        poster_img = Image.fromarray(frames_rgb[0], mode="RGB")
        actual_frames = int(frames_rgb.shape[0])
        duration_s = round(actual_frames / float(eff_fps), 2)

        telemetry = StepTelemetry(
            text_encode_s=round(text_sec, 3),
            dit_s=round(dit_sec, 3),
            vae_s=round(video_vae_sec, 3),
            total_s=round(total_sec, 3),
            peak_memory_gb=round(peak_gb, 3),
            computed_steps=steps,
            total_steps=steps,
            per_step_s=per_step_s,
            backend=self._policy.execution_mode or "Metal GPU + ANE (50L)",
            audio_vae_s=round(audio_vae_sec, 3),
            swapouts_delta=swap_delta,
            execution_policy=self._policy.to_dict(),
        )

        return GenerationResult(
            image=poster_img,
            seed=actual_seed,
            width=int(frames_rgb.shape[2]),
            height=int(frames_rgb.shape[1]),
            model_id=self.spec.id,
            preset_id=preset.id,
            prompt=prompt,
            telemetry=telemetry,
            mode="txt2vid",
            media_type="video",
            video_path=out_mp4,
            num_frames=actual_frames,
            fps=eff_fps,
            duration_s=duration_s,
            has_audio=has_audio,
            audio_sample_rate=audio_sr if has_audio else 0,
        )

    def unload(self) -> None:
        if self._runner is not None:
            self._runner.close()
            self._runner = None
        self._loaded_lora_path = None
        self._ane_active = False
        self._tokenizer = None
        gc.collect()
        release_memory()
