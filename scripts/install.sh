#!/usr/bin/env bash
# One-line macOS installer for mlx-het-turbo (Apple Silicon MLX + ANE heterogeneous engine).
# Usage:
#   curl -fsSL https://raw.githubusercontent.com/LiuTianjie/mlx-het-turbo/main/scripts/install.sh | bash
# Or from an existing checkout:
#   ./scripts/install.sh
set -euo pipefail

REPO_URL="${MLX_HET_TURBO_REPO:-https://github.com/LiuTianjie/mlx-het-turbo.git}"
INSTALL_DIR="${MLX_HET_TURBO_DIR:-$HOME/mlx-het-turbo}"
PYTHON_VERSION="3.13"

log()  { printf "\033[1;34m[mlx-het-turbo]\033[0m %s\n" "$*"; }
ok()   { printf "\033[1;32m[mlx-het-turbo]\033[0m %s\n" "$*"; }
warn() { printf "\033[1;33m[mlx-het-turbo]\033[0m %s\n" "$*" >&2; }
die()  { printf "\033[1;31m[mlx-het-turbo] ERROR:\033[0m %s\n" "$*" >&2; exit 1; }

# 1. Verify macOS + Apple Silicon (arm64)
OS_NAME="$(uname -s)"
ARCH_NAME="$(uname -m)"
if [ "$OS_NAME" != "Darwin" ]; then
  die "mlx-het-turbo requires macOS on Apple Silicon (detected OS: $OS_NAME)."
fi
if [ "$ARCH_NAME" != "arm64" ]; then
  die "mlx-het-turbo requires Apple Silicon arm64 (detected arch: $ARCH_NAME). Intel Macs are not supported."
fi

CHIP_BRAND="$(sysctl -n machdep.cpu.brand_string 2>/dev/null || echo 'Apple Silicon')"
MEM_BYTES="$(sysctl -n hw.memsize 2>/dev/null || echo 0)"
MEM_GB="$(( MEM_BYTES / 1073741824 ))"
log "Detected $CHIP_BRAND ($ARCH_NAME, ${MEM_GB} GB unified memory)."

# Ensure common user/Homebrew binary paths are discoverable
export PATH="/opt/homebrew/bin:/usr/local/bin:$HOME/.local/bin:$HOME/.cargo/bin:$PATH"

# 2. Check Xcode Command Line Tools (`swiftc`) for the native IOSurface ANE bridge
HAS_SWIFTC=0
if command -v swiftc >/dev/null 2>&1; then
  HAS_SWIFTC=1
else
  warn "swiftc (Xcode Command Line Tools) not found — installing MLX GPU engine now; run 'xcode-select --install' to unlock zero-copy ANE acceleration."
fi

# 3. Resolve project root (use current repo if inside checkout, otherwise clone)
PROJECT_ROOT=""
SCRIPT_PATH="${BASH_SOURCE[0]:-}"
if [ -n "$SCRIPT_PATH" ] && [ -f "$SCRIPT_PATH" ]; then
  CANDIDATE="$(cd "$(dirname "$SCRIPT_PATH")/.." && pwd)"
  if [ -f "$CANDIDATE/pyproject.toml" ] && grep -q 'name = "mlx-het-turbo"' "$CANDIDATE/pyproject.toml" 2>/dev/null; then
    PROJECT_ROOT="$CANDIDATE"
  fi
fi
if [ -z "$PROJECT_ROOT" ] && [ -f "$PWD/pyproject.toml" ] && grep -q 'name = "mlx-het-turbo"' "$PWD/pyproject.toml" 2>/dev/null; then
  PROJECT_ROOT="$PWD"
fi
if [ -z "$PROJECT_ROOT" ]; then
  if ! command -v git >/dev/null 2>&1; then
    die "git is required to clone mlx-het-turbo."
  fi
  if [ -d "$INSTALL_DIR/.git" ]; then
    log "Updating existing checkout in $INSTALL_DIR..."
    git -C "$INSTALL_DIR" pull --ff-only
  else
    log "Cloning mlx-het-turbo into $INSTALL_DIR..."
    git clone "$REPO_URL" "$INSTALL_DIR"
  fi
  PROJECT_ROOT="$INSTALL_DIR"
fi

cd "$PROJECT_ROOT"
log "Using project root: $PROJECT_ROOT"

# 4. Ensure `uv` is installed
if ! command -v uv >/dev/null 2>&1; then
  if command -v brew >/dev/null 2>&1; then
    log "Installing uv via Homebrew..."
    brew install uv
  else
    log "Installing uv via official Astral installer..."
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
  fi
fi
command -v uv >/dev/null 2>&1 || die "Failed to locate uv after installation."

# 5. Resolve or install Python 3.13 (required for CoreML 9 MIL on M4/M5/M6)
PY313_BIN=""
for cand in "$(command -v python3.13 2>/dev/null || true)" "/opt/homebrew/opt/python@3.13/bin/python3.13" "/opt/homebrew/bin/python3.13"; do
  if [ -n "$cand" ] && [ -x "$cand" ]; then
    PY313_BIN="$cand"
    break
  fi
done

if [ -n "$PY313_BIN" ]; then
  log "Using Python 3.13: $PY313_BIN"
  uv venv --python "$PY313_BIN" --allow-existing .venv
else
  log "Provisioning Python $PYTHON_VERSION via uv..."
  uv python install "$PYTHON_VERSION"
  uv venv --python "$PYTHON_VERSION" --allow-existing .venv
fi

# 6. Install editable package with CoreML 9 ANE extras
log "Installing mlx-het-turbo[ane] into .venv..."
uv pip install --python .venv/bin/python -e ".[ane]"

# 7. Compile native Swift IOSurface CoreML ANE bridge (when swiftc is available)
SWIFT_SRC="$PROJECT_ROOT/src/mlx_het_turbo/native/ane_ffn_bridge.swift"
DYLIB_OUT="$PROJECT_ROOT/src/mlx_het_turbo/native/libhet_ane.dylib"
if [ "$HAS_SWIFTC" = "1" ] && [ -f "$SWIFT_SRC" ]; then
  log "Compiling native Swift IOSurface ANE bridge (libhet_ane.dylib)..."
  swiftc -O -emit-library \
    -module-name het_ane \
    -framework Foundation \
    -framework CoreML \
    -framework CoreVideo \
    "$SWIFT_SRC" \
    -o "$DYLIB_OUT"
  .venv/bin/python -c "from mlx_het_turbo.optimizations.qwen21_ane_ffn import ensure_ane_bridge; ensure_ane_bridge()"
  ok "Compiled and verified Swift ANE bridge: $DYLIB_OUT"
else
  warn "Skipping Swift ANE bridge pre-compilation (will run on Metal GPU until Xcode CLT is installed)."
fi

# 8. One-time automatic Auto-Nash silicon calibration (~4s) so this Mac runs at peak performance immediately
if [ ! -f "$HOME/.cache/mlx-het-turbo/chip_profile.json" ]; then
  log "Running 4-second Auto-Nash hardware calibration for $CHIP_BRAND..."
  .venv/bin/mlx-het-turbo calibrate || warn "Auto-Nash calibration deferred to first model load."
fi

# 9. Run diagnostics (`mlx-het-turbo doctor`)
log "Running hardware & runtime diagnostics..."
if .venv/bin/mlx-het-turbo doctor --help >/dev/null 2>&1; then
  .venv/bin/mlx-het-turbo doctor
else
  .venv/bin/python -c "from mlx_het_turbo.core.chip import detect_chip_profile; print('Detected host:', detect_chip_profile().label)"
fi

echo ""
ok "Installation complete — your Apple Silicon Mac is calibrated and ready!"
echo "  Activate environment : source \"$PROJECT_ROOT/.venv/bin/activate\""
echo "  Start local studio   : mlx-het-turbo serve --no-preload"
