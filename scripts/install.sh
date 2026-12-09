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

if [ -t 1 ]; then
  log()  { printf "\033[1;34m[mlx-het-turbo]\033[0m %s\n" "$*"; }
  ok()   { printf "\033[1;32m[mlx-het-turbo]\033[0m %s\n" "$*"; }
  warn() { printf "\033[1;33m[mlx-het-turbo]\033[0m %s\n" "$*" >&2; }
  die()  { printf "\033[1;31m[mlx-het-turbo] ERROR:\033[0m %s\n" "$*" >&2; exit 1; }
else
  log()  { printf "[mlx-het-turbo] %s\n" "$*"; }
  ok()   { printf "[mlx-het-turbo] %s\n" "$*"; }
  warn() { printf "[mlx-het-turbo] WARN: %s\n" "$*" >&2; }
  die()  { printf "[mlx-het-turbo] ERROR: %s\n" "$*" >&2; exit 1; }
fi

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

# 2. Detect Xcode Command Line Tools safely WITHOUT triggering macOS GUI install prompts
HAS_CLT=0
if xcode-select -p >/dev/null 2>&1; then
  HAS_CLT=1
fi

HAS_SWIFTC=0
SWIFTC_BIN="$(command -v swiftc 2>/dev/null || true)"
if [ -n "$SWIFTC_BIN" ] && { [ "$HAS_CLT" = "1" ] || [ "$SWIFTC_BIN" != "/usr/bin/swiftc" ]; }; then
  HAS_SWIFTC=1
fi

HAS_REAL_GIT=0
GIT_BIN="$(command -v git 2>/dev/null || true)"
if [ -n "$GIT_BIN" ] && { [ "$HAS_CLT" = "1" ] || [ "$GIT_BIN" != "/usr/bin/git" ]; }; then
  HAS_REAL_GIT=1
fi

# 3. Resolve project root (use current repo if inside checkout, otherwise clone or tarball-fetch without git!)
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
  BUNDLED_SRC="${MLX_HET_BUNDLED_SRC:-}"
  if [ -z "$BUNDLED_SRC" ] && [ -d "/Applications/Picavinci.app/Contents/Resources/runtime_src" ]; then
    BUNDLED_SRC="/Applications/Picavinci.app/Contents/Resources/runtime_src"
  fi
  if [ -n "$BUNDLED_SRC" ] && [ -f "$BUNDLED_SRC/pyproject.toml" ]; then
    log "Installing bundled mlx-het-turbo runtime source into $INSTALL_DIR..."
    mkdir -p "$INSTALL_DIR" "$INSTALL_DIR/models" "$INSTALL_DIR/outputs"
    cp -f "$BUNDLED_SRC/pyproject.toml" "$INSTALL_DIR/pyproject.toml"
    [ -f "$BUNDLED_SRC/README.md" ] && cp -f "$BUNDLED_SRC/README.md" "$INSTALL_DIR/README.md"
    rm -rf "$INSTALL_DIR/src"
    mkdir -p "$INSTALL_DIR/src"
    cp -R "$BUNDLED_SRC/src/mlx_het_turbo" "$INSTALL_DIR/src/"
  elif [ "$HAS_REAL_GIT" = "1" ] && [ -d "$INSTALL_DIR/.git" ]; then
    log "Updating existing checkout in $INSTALL_DIR..."
    git -C "$INSTALL_DIR" pull --ff-only || true
  elif [ "$HAS_REAL_GIT" = "1" ] && [ ! -d "$INSTALL_DIR" ]; then
    log "Cloning mlx-het-turbo into $INSTALL_DIR..."
    git clone --depth 1 "$REPO_URL" "$INSTALL_DIR"
  else
    # Pure macOS curl + tar bootstrap — ZERO git & ZERO Xcode Command Line Tools required!
    TARBALL_URL="${MLX_HET_TURBO_TARBALL:-https://github.com/LiuTianjie/mlx-het-turbo/archive/refs/heads/main.tar.gz}"
    log "Fetching mlx-het-turbo source archive (no git/Xcode required)..."
    TMP_EXTRACT="$(mktemp -d "${TMPDIR:-/tmp}/mlx-het-turbo-src.XXXXXX")"
    curl -fsSL --connect-timeout 20 --retry 2 "$TARBALL_URL" | tar -xz -C "$TMP_EXTRACT"
    EXTRACTED_SUB="$(find "$TMP_EXTRACT" -mindepth 1 -maxdepth 1 -type d | head -n 1)"
    [ -n "$EXTRACTED_SUB" ] || die "Failed to extract mlx-het-turbo source archive."
    mkdir -p "$INSTALL_DIR"
    # Overlay source files while preserving any existing user models/ and outputs/
    for item in "$EXTRACTED_SUB"/*; do
      base="$(basename "$item")"
      if [ "$base" = "models" ] || [ "$base" = "outputs" ]; then
        mkdir -p "$INSTALL_DIR/$base"
      else
        rm -rf "$INSTALL_DIR/$base"
        mv "$item" "$INSTALL_DIR/$base"
      fi
    done
    rm -rf "$TMP_EXTRACT"
  fi
  PROJECT_ROOT="$INSTALL_DIR"
fi

cd "$PROJECT_ROOT"
log "Using project root: $PROJECT_ROOT"

# 4. Ensure `uv` is installed (zero Homebrew required!)
if ! command -v uv >/dev/null 2>&1; then
  if command -v brew >/dev/null 2>&1; then
    log "Installing uv via Homebrew..."
    brew install uv || true
  fi
fi
if ! command -v uv >/dev/null 2>&1; then
  log "Installing uv via official Astral installer..."
  curl -LsSf --connect-timeout 20 --retry 2 https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
fi
command -v uv >/dev/null 2>&1 || die "Failed to install uv (check network access to astral.sh)."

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

# 6. Install editable package with CoreML 9 ANE extras (auto-select fastest PyPI mirror + fallback!)
export UV_HTTP_TIMEOUT="${UV_HTTP_TIMEOUT:-120}"
if [ -z "${UV_DEFAULT_INDEX:-}" ] && [ -z "${UV_INDEX_URL:-}" ]; then
  PYPI_SEC="$(curl -o /dev/null -sS -w '%{time_total}' --connect-timeout 2 --max-time 3 https://pypi.org/simple/ 2>/dev/null || echo 9.9)"
  TUNA_SEC="$(curl -o /dev/null -sS -w '%{time_total}' --connect-timeout 2 --max-time 3 https://pypi.tuna.tsinghua.edu.cn/simple/ 2>/dev/null || echo 9.9)"
  ALI_SEC="$(curl -o /dev/null -sS -w '%{time_total}' --connect-timeout 2 --max-time 3 https://mirrors.aliyun.com/pypi/simple/ 2>/dev/null || echo 9.9)"
  BEST_IDX="https://pypi.org/simple"
  BEST_SEC="$PYPI_SEC"
  if awk "BEGIN { exit !($TUNA_SEC + 0.25 < $BEST_SEC) }" 2>/dev/null; then
    BEST_IDX="https://pypi.tuna.tsinghua.edu.cn/simple"
    BEST_SEC="$TUNA_SEC"
  fi
  if awk "BEGIN { exit !($ALI_SEC + 0.10 < $BEST_SEC) }" 2>/dev/null; then
    BEST_IDX="https://mirrors.aliyun.com/pypi/simple"
    BEST_SEC="$ALI_SEC"
  fi
  if [ "$BEST_IDX" != "https://pypi.org/simple" ]; then
    export UV_DEFAULT_INDEX="$BEST_IDX"
    log "Selected fast PyPI mirror: $UV_DEFAULT_INDEX (${BEST_SEC}s vs pypi ${PYPI_SEC}s)"
  fi
fi
log "Installing mlx-het-turbo[ane] into .venv..."
if ! uv pip install --python .venv/bin/python --color never -e ".[ane]"; then
  warn "Primary PyPI index failed — retrying via Aliyun mirror..."
  UV_DEFAULT_INDEX="https://mirrors.aliyun.com/pypi/simple" \
    uv pip install --python .venv/bin/python --color never -e ".[ane]"
fi
# Verify core runtime modules import cleanly before declaring installation complete
.venv/bin/python -c "import mlx.core, fastapi, uvicorn, mflux, mlx_het_turbo.cli" || die "Core runtime import verification failed."

# 7. Install bundled pre-compiled ANE bridge OR compile native Swift IOSurface CoreML ANE bridge
SWIFT_SRC="$PROJECT_ROOT/src/mlx_het_turbo/native/ane_ffn_bridge.swift"
DYLIB_OUT="$PROJECT_ROOT/src/mlx_het_turbo/native/libhet_ane.dylib"
PREBUILT_DYLIB="${MLX_HET_PREBUILT_ANE_DYLIB:-}"
if [ -z "$PREBUILT_DYLIB" ] && [ -f "/Applications/Picavinci.app/Contents/Frameworks/libhet_ane.dylib" ]; then
  PREBUILT_DYLIB="/Applications/Picavinci.app/Contents/Frameworks/libhet_ane.dylib"
fi
if [ -n "$PREBUILT_DYLIB" ] && [ -f "$PREBUILT_DYLIB" ]; then
  log "Installing pre-compiled signed Swift IOSurface ANE bridge (zero Xcode required)..."
  cp -f "$PREBUILT_DYLIB" "$DYLIB_OUT"
  touch "$DYLIB_OUT"
  .venv/bin/python -c "from mlx_het_turbo.optimizations.qwen21_ane_ffn import ensure_ane_bridge; ensure_ane_bridge()"
  ok "Verified pre-compiled Swift ANE bridge: $DYLIB_OUT"
elif [ "$HAS_SWIFTC" = "1" ] && [ -f "$SWIFT_SRC" ]; then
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
  warn "Skipping Swift ANE bridge pre-compilation (will run on Metal GPU until Xcode CLT or Picavinci.app is installed)."
fi

# 8. One-time automatic Auto-Nash silicon calibration (~4s) so this Mac runs at peak performance immediately
if [ ! -f "$HOME/.cache/mlx-het-turbo/chip_profile.json" ]; then
  log "Running 4-second Auto-Nash hardware calibration for $CHIP_BRAND..."
  .venv/bin/python -m mlx_het_turbo.cli calibrate || warn "Auto-Nash calibration deferred to first model load."
fi

# 9. Run diagnostics (`mlx-het-turbo doctor`)
log "Running hardware & runtime diagnostics..."
if .venv/bin/python -m mlx_het_turbo.cli doctor --help >/dev/null 2>&1; then
  .venv/bin/python -m mlx_het_turbo.cli doctor
else
  .venv/bin/python -c "from mlx_het_turbo.core.chip import detect_chip_profile; print('Detected host:', detect_chip_profile().label)"
fi

echo ""
ok "Installation complete — your Apple Silicon Mac is calibrated and ready!"
echo "  Activate environment : source \"$PROJECT_ROOT/.venv/bin/activate\""
echo "  Start local studio   : mlx-het-turbo serve --no-preload"
