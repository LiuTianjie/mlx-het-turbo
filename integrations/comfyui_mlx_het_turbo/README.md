# ComfyUI Custom Nodes for `mlx-het-turbo`

Run Apple Silicon **Metal GPU + Apple Neural Engine (ANE)** heterogeneous image generation directly inside [ComfyUI](https://github.com/comfyanonymous/ComfyUI) with zero extra Python dependencies in your ComfyUI environment.

## Included Nodes

| Node | Display Name | Outputs |
|---|---|---|
| `MLXHetTurboGenerate` | **MLX Het Turbo Generate (GPU+ANE)** | `image` (`IMAGE`, `[1, H, W, 3]` float32 `[0, 1]`), `telemetry_json` (`STRING`) |
| `MLXHetTurboStatus` | **MLX Het Turbo Status** | `state` (`STRING`), `active_model` (`STRING`), `ane_active` (`BOOLEAN`), `status_json` (`STRING`) |

## Installation

### Option 1: Symlink from your local `mlx-het-turbo` clone (Recommended)

```bash
ln -s /path/to/mlx-het-turbo/integrations/comfyui_mlx_het_turbo \
  /path/to/ComfyUI/custom_nodes/comfyui_mlx_het_turbo
```

### Option 2: Copy into `ComfyUI/custom_nodes/`

```bash
cp -R /path/to/mlx-het-turbo/integrations/comfyui_mlx_het_turbo \
  /path/to/ComfyUI/custom_nodes/comfyui_mlx_het_turbo
```

No extra `pip install` is required inside ComfyUI — the nodes use Python's standard library (`urllib`), Pillow, NumPy, and PyTorch (already shipped with ComfyUI).

## Quick Start

1. **Start the resident `mlx-het-turbo` server** on your Mac:

   ```bash
   mlx-het-turbo serve --host 127.0.0.1 --port 8088 --model z-image-turbo
   ```

2. **Restart ComfyUI** so it discovers the custom nodes under the `mlx-het-turbo` category.

3. **Add `MLX Het Turbo Generate (GPU+ANE)`** to your graph:
   - Set `prompt`, `model_id` (`z-image-turbo`, `qwen-image-2.1-turbo`, or `flux1-schnell-turbo`), `preset_id` (`fast`, `balanced`, `exact`, `turbo`), `width`, `height`, and `seed` (`-1` for random).
   - Keep `server_url` as `http://127.0.0.1:8088` (or point to another Mac on your LAN).
   - Connect `image` to `SaveImage` / `PreviewImage` (or any ComfyUI upscaler / post-processing node).
   - Optionally connect `telemetry_json` to a text display node to inspect per-stage latency (`text_encode_s`, `dit_s`, `vae_s`, `peak_memory_gb`, and active GPU+ANE backend).

4. **Optionally add `MLX Het Turbo Status`** to check server readiness (`state`, `active_model`, `ane_active`, and hardware telemetry) before queuing a batch.

## Troubleshooting

- **`Cannot reach mlx-het-turbo server`**: Ensure `mlx-het-turbo serve` is running and listening on `server_url` (default `http://127.0.0.1:8088`).
- **Model switching delay on first request**: When switching `model_id`, the resident server cleanly unloads the previous model, loads the new weights, and runs Metal/ANE warmup automatically; increase `timeout_s` if switching into a cold 12B model.
