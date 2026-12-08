class MlxHetTurbo < Formula
  desc "Apple Silicon MLX + ANE heterogeneous image generation & LLM runtime"
  homepage "https://github.com/LiuTianjie/mlx-het-turbo"
  url "https://github.com/LiuTianjie/mlx-het-turbo/archive/refs/tags/v0.3.0.tar.gz"
  # Replace with `shasum -a 256` of the v0.3.0 release tarball when tagged.
  # Until tagged, install directly from main via: `brew install --HEAD ./packaging/homebrew/mlx-het-turbo.rb`
  head "https://github.com/LiuTianjie/mlx-het-turbo.git", branch: "main"
  license "Apache-2.0"

  depends_on :macos
  depends_on arch: :arm64
  # Pin Python 3.13 so CoreMLTools 9 native MIL (`MLProgram`) works on M4/M5/M6 ANE.
  depends_on "python@3.13"

  def install
    python3 = Formula["python@3.13"].opt_bin/"python3.13"
    system python3, "-m", "venv", libexec

    venv_pip = libexec/"bin/pip"
    venv_python = libexec/"bin/python"

    system venv_pip, "install", "--upgrade", "pip"
    system venv_pip, "install", "--no-cache-dir", ".[ane]"

    # Pre-compile the zero-copy IOSurface CoreML ANE Swift bridge when swiftc is available.
    if which("swiftc")
      native_dir = Utils.safe_popen_read(
        venv_python,
        "-c",
        "import pathlib, mlx_het_turbo; print(pathlib.Path(mlx_het_turbo.__file__).resolve().parent / 'native')",
      ).strip
      swift_src = Pathname.new(native_dir)/"ane_ffn_bridge.swift"
      dylib_out = Pathname.new(native_dir)/"libhet_ane.dylib"
      if swift_src.exist?
        system "swiftc",
               "-O",
               "-emit-library",
               "-module-name", "het_ane",
               "-framework", "Foundation",
               "-framework", "CoreML",
               "-framework", "CoreVideo",
               swift_src.to_s,
               "-o", dylib_out.to_s
      end
    end

    bin.install_symlink libexec/"bin/mlx-het-turbo"
  end

  def caveats
    <<~EOS
      mlx-het-turbo has been installed into an isolated Python 3.13 virtual environment
      with CoreML 9 ANE extras (`mlx-het-turbo[ane]`) for M1–M6+ Apple Silicon Macs.

      Recommended first-time setup:
        1. Verify Metal GPU, CoreML 9 MIL, and ANE bridge readiness:
             mlx-het-turbo doctor

        2. Run the 5-second on-device Auto-Nash calibrator for your Mac:
             mlx-het-turbo calibrate

        3. Start the resident Web Studio & OpenAI-compatible API server:
             mlx-het-turbo serve --host 127.0.0.1 --port 8088 --model z-image-turbo

      Note: Compiling the native Swift IOSurface ANE bridge requires Xcode Command Line Tools:
        xcode-select --install
    EOS
  end

  test do
    assert_match "mlx-het-turbo", shell_output("#{bin}/mlx-het-turbo --help")
    system libexec/"bin/python", "-c", "import mlx_het_turbo; from mlx_het_turbo.core.chip import detect_chip_profile"
  end
end
