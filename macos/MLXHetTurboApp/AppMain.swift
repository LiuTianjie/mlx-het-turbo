import AppKit
import Foundation
import ImageIO
import SwiftUI
import UniformTypeIdentifiers

// MARK: - Process Entry Point (Desktop App, --self-test, --export-previews)

@main
enum MLXHetTurboAppEntry {
    @MainActor
    static func main() {
        let args = CommandLine.arguments

        if args.contains("--self-test") {
            let passed = SelfTestRunner.run()
            Darwin.exit(passed ? 0 : 1)
        }

        if let idx = args.firstIndex(of: "--export-previews") {
            let outputDir: String
            if idx + 1 < args.count {
                outputDir = args[idx + 1]
            } else {
                outputDir = "/tmp/mlx_app_previews"
            }
            let ok = PreviewExporter.exportAll(toDirectory: outputDir)
            Darwin.exit(ok ? 0 : 1)
        }

        MLXHetTurboDesktopApp.main()
    }
}

// MARK: - Native Full-Window macOS Application

final class DesktopAppDelegate: NSObject, NSApplicationDelegate {
    func applicationDidFinishLaunching(_ notification: Notification) {
        NSApp.setActivationPolicy(.regular)
        NSApp.activate(ignoringOtherApps: true)
    }

    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool {
        false
    }
}

struct MLXHetTurboDesktopApp: App {
    @NSApplicationDelegateAdaptor(DesktopAppDelegate.self) private var appDelegate
    @StateObject private var store = EngineStore(autoStartPolling: true)

    var body: some Scene {
        WindowGroup("MLX Het Turbo") {
            MainWindowView(store: store)
                .frame(minWidth: 980, minHeight: 660)
        }
        .defaultSize(width: 1240, height: 800)
        .windowToolbarStyle(.unified)
        .commands {
            CommandMenu(store.L("工作区", "Workspace")) {
                ForEach(WorkspaceSection.allCases) { section in
                    Button(section.title(in: store.language)) {
                        store.selectedWorkspace = section
                    }
                    .keyboardShortcut(KeyEquivalent(Character(section.shortcutDigit)), modifiers: .command)
                }

                Divider()

                Menu(store.L("外观", "Appearance")) {
                    ForEach(AppearancePreference.allCases) { pref in
                        Button {
                            store.appearance = pref
                        } label: {
                            if store.appearance == pref {
                                Label(pref.title(in: store.language), systemImage: "checkmark")
                            } else {
                                Text(pref.title(in: store.language))
                            }
                        }
                    }
                }

                Menu(store.L("语言 / Language", "Language / 语言")) {
                    ForEach(AppLanguage.allCases) { lang in
                        Button {
                            store.language = lang
                        } label: {
                            if store.language == lang {
                                Label(lang.displayName, systemImage: "checkmark")
                            } else {
                                Text(lang.displayName)
                            }
                        }
                    }
                }
            }

            CommandMenu(store.L("工作台", "Studio")) {
                Button(store.L("生成图像", "Generate Image")) {
                    store.selectedWorkspace = .studio
                    store.generateImage()
                }
                .keyboardShortcut(.return, modifiers: .command)
                .disabled(store.isBusyGenerating || store.promptText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)

                Button(store.showInspector ? store.L("隐藏检查器", "Hide Inspector") : store.L("显示检查器", "Show Inspector")) {
                    withAnimation(.easeInOut(duration: 0.16)) {
                        store.showInspector.toggle()
                    }
                }
                .keyboardShortcut("i", modifiers: .command)

                Button(store.L("随机种子", "Randomize Seed")) {
                    store.randomizeSeed()
                }
                .keyboardShortcut("r", modifiers: [.command, .shift])

                Divider()

                Button(store.L("刷新硬件遥测", "Refresh Telemetry")) {
                    store.refreshAllNow()
                }
                .keyboardShortcut("r", modifiers: .command)
            }
        }
    }
}

// MARK: - Headless Self-Test Harness (--self-test)

@MainActor
enum SelfTestRunner {
    static func run() -> Bool {
        print("[MLXHetTurboApp] Running native self-test...")

        // 1. Mach VM Telemetry
        guard let mem = SystemTelemetry.readMemorySnapshot(), mem.totalGB > 1.0 else {
            fputs("[FAIL] Failed to read Mach VM memory snapshot.\n", stderr)
            return false
        }
        print(
            String(
                format: "[PASS] Mach VM: %.2f / %.0f GB used (Active %.2f, Wired %.2f, Comp %.2f, Swap %.2f GB, Pressure %@, %llu KB pages)",
                mem.usedGB, mem.totalGB, mem.activeGB, mem.wiredGB, mem.compressedGB,
                mem.swapUsedGB, mem.pressure.rawValue, mem.pageSizeBytes / 1024
            )
        )

        // 2. Sysctl Chip Detection
        let chipName = SystemTelemetry.readLocalChipName()
        let hwModel = SystemTelemetry.readHardwareModel()
        let cpus = SystemTelemetry.readLogicalCPUCount()
        guard !chipName.isEmpty, cpus > 0 else {
            fputs("[FAIL] Failed to read sysctl chip metadata.\n", stderr)
            return false
        }
        print("[PASS] Sysctl Host: \(chipName) (\(hwModel), \(cpus) logical CPUs)")

        // 3. Repo & Offline Discovery
        let repoRoot = LocalRepoDiscovery.resolveRepoRoot()
        let calProfile = LocalRepoDiscovery.readCalibratedProfile()
        let models = LocalRepoDiscovery.scanLocalModels(repoRoot: repoRoot, activeModelID: nil)
        let gallery = LocalRepoDiscovery.scanLocalGallery(repoRoot: repoRoot, limit: 20)
        guard models.count == 3 else {
            fputs("[FAIL] Expected 3 registered local models, found \(models.count).\n", stderr)
            return false
        }
        print("[PASS] Local Discovery: repo=\(repoRoot?.path ?? "none"), calibratedProfile=\(calProfile != nil), models=\(models.count), galleryItems=\(gallery.count)")

        // 4. API JSON Schema Decoding Verification
        let sampleStatusJSON = """
        {
          "state": "ready",
          "detail": "Qwen-Image-2.1-Turbo ready (3.4s warm-up)",
          "active_model": "qwen-image-2.1-turbo",
          "warmup_s": 3.4,
          "elapsed_s": null,
          "progress": {"step": 8, "total": 8, "stage": "Ready", "percent": 100},
          "last_error": null,
          "mcp_command": "/tmp/mlx-het-turbo",
          "ane_cache_ready": true,
          "ane_active": true,
          "hardware": {
            "chip": "Apple M3 Max",
            "architecture": "applegpu_g15s",
            "memory_gb": 36.0,
            "recommended_working_set_gb": 27.0,
            "metal_available": true
          }
        }
        """

        let sampleHardwareJSON = """
        {
          "chip": {
            "device_name": "Apple M3 Max",
            "architecture": "applegpu_g15s",
            "gpu_family_num": 15,
            "generation": 3,
            "tier": "max",
            "memory_gb": 36.0,
            "recommended_working_set_gb": 27.0,
            "has_gpu_nax": false,
            "has_dual_ane": false,
            "prefers_mil": false,
            "prefer_bf16_for_nax": false
          },
          "chip_label": "M3 Max (applegpu_g15s, 36 GB, 16c-ANE)",
          "calibrated": {
            "schema_version": 1,
            "device_name": "Apple M3 Max",
            "architecture": "applegpu_g15s",
            "generation": 3,
            "tier": "max",
            "memory_gb": 36.0,
            "ane_format": "nnv7_sram_chunked",
            "gpu_bf16_tflops": 8.91,
            "gpu_q8_tflops": 7.09,
            "ane_qkv_tflops": 7.46,
            "ane_ffn_tflops": 8.73,
            "dual_ane_speedup": 1.0,
            "dual_ane_recommended": false,
            "bf16_qkv_ane_frac": 0.456,
            "bf16_ffn_ane_frac": 0.536,
            "q8_qkv_ane_frac": 0.513,
            "q8_ffn_ane_frac": 0.592,
            "enable_512": true,
            "calibrated_at": 1796745968,
            "calibration_s": 2.28
          }
        }
        """

        let sampleGalleryJSON = """
        {
          "items": [{
            "id": "test_1",
            "filename": "test_1.png",
            "url": "/outputs/test_1.png",
            "created_at": 1796546535935,
            "model_id": "qwen-image-2.1-turbo",
            "preset_id": "balanced",
            "prompt": "Minimalist concrete gallery",
            "width": 768,
            "height": 768,
            "seed": 42,
            "telemetry": {
              "text_encode_s": 3.38,
              "dit_s": 20.84,
              "vae_s": 2.00,
              "total_s": 26.22,
              "peak_memory_gb": 21.07,
              "computed_steps": 5,
              "total_steps": 8,
              "per_step_s": [5.17, 0.0, 4.22, 0.0, 0.0, 3.62, 3.52, 4.31],
              "backend": "Metal GPU + ANE (QKV+FFN, 32L)"
            }
          }]
        }
        """

        let decoder = JSONDecoder()
        do {
            let status = try decoder.decode(ServerStatusResponse.self, from: Data(sampleStatusJSON.utf8))
            let hw = try decoder.decode(HardwareAPIResponse.self, from: Data(sampleHardwareJSON.utf8))
            let gal = try decoder.decode(GalleryAPIResponse.self, from: Data(sampleGalleryJSON.utf8))
            guard status.state == "ready",
                  hw.calibrated?.gpuBF16TFLOPS == 8.91,
                  gal.items.count == 1,
                  gal.items[0].telemetry.perStepSeconds.count == 8 else {
                fputs("[FAIL] Decoded JSON contract assertions failed.\n", stderr)
                return false
            }
            print("[PASS] API JSON Schema Decode: /api/status, /api/hardware, /api/gallery verified")
        } catch {
            fputs("[FAIL] JSON decode error: \(error)\n", stderr)
            return false
        }

        print("[MLXHetTurboApp] All self-tests passed.")
        return true
    }
}

// MARK: - Authentic SwiftUI ImageRenderer Retina Exporter (--export-previews)

@MainActor
enum PreviewExporter {
    static func exportAll(toDirectory dirPath: String) -> Bool {
        let app = NSApplication.shared
        app.setActivationPolicy(.prohibited)

        let dirURL = URL(fileURLWithPath: dirPath, isDirectory: true)
        do {
            try FileManager.default.createDirectory(at: dirURL, withIntermediateDirectories: true)
        } catch {
            fputs("[MLXHetTurboApp] Failed to create preview dir: \(error)\n", stderr)
            return false
        }

        let windowSize = CGSize(width: 1240, height: 800)

        struct PreviewSpec {
            let filename: String
            let workspace: WorkspaceSection
            let scheme: ColorScheme
            let preferredItemID: String?
        }

        let specs: [PreviewSpec] = [
            PreviewSpec(
                filename: "studio_light.png",
                workspace: .studio,
                scheme: .light,
                preferredItemID: "1796546535935_qwen-image-2.1-turbo_2043788479"
            ),
            PreviewSpec(
                filename: "silicon_light.png",
                workspace: .silicon,
                scheme: .light,
                preferredItemID: "1796546535935_qwen-image-2.1-turbo_2043788479"
            ),
            PreviewSpec(
                filename: "studio_dark.png",
                workspace: .studio,
                scheme: .dark,
                preferredItemID: "1796535760917_qwen-image-2.1-turbo_2026"
            ),
            PreviewSpec(
                filename: "silicon_dark.png",
                workspace: .silicon,
                scheme: .dark,
                preferredItemID: "1796546535935_qwen-image-2.1-turbo_2043788479"
            ),
            PreviewSpec(
                filename: "gallery_light.png",
                workspace: .gallery,
                scheme: .light,
                preferredItemID: "1796546535935_qwen-image-2.1-turbo_2043788479"
            ),
            PreviewSpec(
                filename: "runtime_light.png",
                workspace: .runtime,
                scheme: .light,
                preferredItemID: "1796546535935_qwen-image-2.1-turbo_2043788479"
            )
        ]

        for spec in specs {
            let store = EngineStore(autoStartPolling: false)
            store.configureForSnapshotPreview(preferredItemID: spec.preferredItemID)
            store.selectedWorkspace = spec.workspace
            store.appearance = (spec.scheme == .dark) ? .dark : .light
            store.showInspector = true

            let view = SnapshotWindowFrame(
                store: store,
                colorScheme: spec.scheme,
                size: windowSize
            )

            let renderer = ImageRenderer(content: view)
            renderer.scale = 2.0
            renderer.proposedSize = ProposedViewSize(windowSize)

            guard let cgImage = renderer.cgImage else {
                fputs("[MLXHetTurboApp] ImageRenderer produced nil CGImage for \(spec.filename)\n", stderr)
                return false
            }

            let destURL = dirURL.appendingPathComponent(spec.filename)
            guard writePNG(cgImage: cgImage, to: destURL) else {
                fputs("[MLXHetTurboApp] Failed to write PNG to \(destURL.path)\n", stderr)
                return false
            }
            print("[MLXHetTurboApp] Exported \(destURL.path) (\(cgImage.width)x\(cgImage.height))")
        }

        return true
    }

    private static func writePNG(cgImage: CGImage, to url: URL) -> Bool {
        guard let dest = CGImageDestinationCreateWithURL(
            url as CFURL,
            UTType.png.identifier as CFString,
            1,
            nil
        ) else {
            return false
        }
        CGImageDestinationAddImage(dest, cgImage, nil)
        return CGImageDestinationFinalize(dest)
    }
}
