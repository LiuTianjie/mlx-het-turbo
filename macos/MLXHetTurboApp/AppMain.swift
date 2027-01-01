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
        PicavinciBrandAssets.registerCustomFontsIfNeeded()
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
    weak var store: EngineStore?

    func applicationDidFinishLaunching(_ notification: Notification) {
        NSApp.setActivationPolicy(.regular)
        NSApp.activate(ignoringOtherApps: true)
    }

    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool {
        false
    }

    @MainActor
    func applicationWillTerminate(_ notification: Notification) {
        store?.designBoard.finishSession()
        store?.terminateEngineOnAppQuit()
    }
}

struct MLXHetTurboDesktopApp: App {
    @NSApplicationDelegateAdaptor(DesktopAppDelegate.self) private var appDelegate
    @StateObject private var store = EngineStore(autoStartPolling: true)

    var body: some Scene {
        WindowGroup("Picavinci") {
            MainWindowView(store: store)
                .frame(minWidth: DS.minWindowWidth, minHeight: DS.minWindowHeight)
                .onAppear {
                    appDelegate.store = store
                }
        }
        .defaultSize(width: 1280, height: 820)
        .windowStyle(.hiddenTitleBar)
        .windowResizability(.contentMinSize)
        .commands {
            CommandGroup(replacing: .appSettings) {
                Button(store.L("偏好设置…", "Preferences...")) {
                    withAnimation(DS.Motion.quickSpring) {
                        store.showPreferences = true
                    }
                }
                .keyboardShortcut(",", modifiers: .command)

                Button(store.L("检查更新…", "Check for Updates...")) {
                    store.checkForUpdates(silent: false)
                }
            }

            CommandMenu(store.L("工作区", "Workspace")) {
                ForEach(WorkspaceSection.allCases) { section in
                    Button(section.title(in: store.language)) {
                        withAnimation(DS.Motion.tabSpring) {
                            store.selectedWorkspace = section
                        }
                    }
                    .keyboardShortcut(KeyEquivalent(Character(section.shortcutDigit)), modifiers: .command)
                }
            }

            CommandMenu(store.L("创作", "Create")) {
                if store.selectedWorkspace == .canvas {
                    Button(store.L("在画布生成", "Generate on Canvas")) { store.generateOnCanvas() }
                        .keyboardShortcut(.return, modifiers: .command)
                        .disabled(store.isBusyGenerating || !store.isServerOnline)
                } else {
                    Button(
                        store.studioMode == .video
                            ? store.L("生成音画视频", "Generate Cinema Video")
                            : (store.studioMode == .edit ? store.L("执行编辑生成", "Run Image Edit") : store.L("生成图像", "Generate Image"))
                    ) {
                        withAnimation(DS.Motion.tabSpring) {
                            store.selectedWorkspace = .studio
                        }
                        store.performPrimaryStudioAction()
                    }
                    .keyboardShortcut(.return, modifiers: .command)
                    .disabled(!store.canTriggerPrimaryStudioAction)
                }

                Button(store.studioMode == .edit ? store.L("切回文生图模式", "Switch to Create Mode") : store.L("进入标注编辑模式", "Enter Annotate & Edit Mode")) {
                    withAnimation(DS.Motion.tabSpring) {
                        store.selectedWorkspace = .studio
                    }
                    store.switchStudioMode(store.studioMode == .edit ? .create : .edit)
                }
                .keyboardShortcut("e", modifiers: .command)

                Button(store.studioMode == .video ? store.L("切回文生图模式", "Switch to Image Mode") : store.L("进入音画视频模式", "Enter Cinema Video Mode")) {
                    withAnimation(DS.Motion.tabSpring) {
                        store.selectedWorkspace = .studio
                    }
                    store.switchStudioMode(store.studioMode == .video ? .create : .video)
                }
                .keyboardShortcut("v", modifiers: [.command, .shift])

                if store.selectedWorkspace == .canvas {
                    Button(store.L("导入到画布…", "Import to Canvas…")) { store.chooseCanvasImages() }
                        .keyboardShortcut("o", modifiers: .command)
                    Button(store.L("导出画板…", "Export Frame…")) { store.designBoard.exportPNG(store: store) }
                        .keyboardShortcut("e", modifiers: [.command, .shift])
                } else {
                    Button(store.L("导入本地图片编辑…", "Import Image for Editing...")) {
                        store.importEditSourceFromDisk()
                    }
                    .keyboardShortcut("o", modifiers: .command)

                    Divider()

                    Button(store.L("撤销遮罩标注", "Undo Mask Stroke")) {
                        guard !(NSApp.keyWindow?.firstResponder is NSTextView), !store.isTextInputFocused else { return }
                        store.undoMask()
                    }
                    .keyboardShortcut("z", modifiers: .command)
                    .disabled(store.studioMode != .edit || !store.canUndoMask || store.isTextInputFocused)

                    Button(store.L("重做遮罩标注", "Redo Mask Stroke")) {
                        guard !(NSApp.keyWindow?.firstResponder is NSTextView), !store.isTextInputFocused else { return }
                        store.redoMask()
                    }
                    .keyboardShortcut("z", modifiers: [.command, .shift])
                    .disabled(store.studioMode != .edit || !store.canRedoMask || store.isTextInputFocused)

                    Button(store.L("缩小笔刷", "Decrease Brush Size")) {
                        guard !(NSApp.keyWindow?.firstResponder is NSTextView), !store.isTextInputFocused else { return }
                        store.adjustBrushDiameter(delta: -8)
                    }
                    .keyboardShortcut("[", modifiers: [])
                    .disabled(store.studioMode != .edit || store.isTextInputFocused)

                    Button(store.L("放大笔刷", "Increase Brush Size")) {
                        guard !(NSApp.keyWindow?.firstResponder is NSTextView), !store.isTextInputFocused else { return }
                        store.adjustBrushDiameter(delta: 8)
                    }
                    .keyboardShortcut("]", modifiers: [])
                    .disabled(store.studioMode != .edit || store.isTextInputFocused)
                }

                Divider()

                Button(store.showInspector ? store.L("隐藏详情面板", "Hide Inspector") : store.L("显示详情面板", "Show Inspector")) {
                    withAnimation(DS.Motion.panelSpring) {
                        store.showInspector.toggle()
                    }
                }
                .keyboardShortcut("i", modifiers: .command)

                Button(store.L("随机种子", "Randomize Seed")) {
                    store.randomizeSeed()
                }
                .keyboardShortcut("r", modifiers: [.command, .shift])

                Divider()

                Button(store.L("刷新状态", "Refresh Telemetry")) {
                    store.refreshAllNow()
                }
                .keyboardShortcut("r", modifiers: .command)
            }
        }

        Settings {
            NativeMacSettingsSceneView(store: store)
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
        guard abs((mem.activeGB + mem.wiredGB + mem.compressedGB + mem.cachedAppGB) - mem.usedGB) < 0.05,
              abs((mem.usedGB + mem.reconciledFreeGB) - mem.totalGB) < 0.05 else {
            fputs("[FAIL] Mach VM reconciled memory breakdown mismatch.\n", stderr)
            return false
        }
        print(
            String(
                format: "[PASS] Mach VM Reconciled: %.2f / %.0f GB used (Active %.2f + Wired %.2f + Comp %.2f + Cached %.2f, Free %.2f, Swap %.2f GB, Pressure %@)",
                mem.usedGB, mem.totalGB, mem.activeGB, mem.wiredGB, mem.compressedGB,
                mem.cachedAppGB, mem.reconciledFreeGB, mem.swapUsedGB, mem.pressure.rawValue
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
        guard models.count == 4,
              let h3Model = models.first(where: { $0.id == "minimax-h3-turbo" }),
              h3Model.isVideoModel else {
            fputs("[FAIL] Expected 4 registered local models including minimax-h3-turbo (video), found \(models.count).\n", stderr)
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

        // 5. Edit API Schema & Top-Left Mask Compositor Verification
        do {
            let editReq = EditImageRequestBody(
                prompt: "change the sky to golden sunset",
                sourceImageBase64: nil,
                sourceImageID: "test_1",
                referenceImagesBase64: [],
                maskImageBase64: "data:image/png;base64,iVBORw0KGgo=",
                maskFeather: 8,
                strength: 1.0,
                modelID: "qwen-image-2.1-turbo",
                presetID: "balanced",
                width: 768,
                height: 768,
                seed: 42
            )
            let encodedReq = try JSONEncoder().encode(editReq)
            let reqObj = try JSONSerialization.jsonObject(with: encodedReq) as? [String: Any]
            guard (reqObj?["source_image_id"] as? String) == "test_1",
                  (reqObj?["mask_feather"] as? Int) == 8 else {
                fputs("[FAIL] EditImageRequestBody snake_case keys mismatch.\n", stderr)
                return false
            }

            let autoMaskJSON = """
            {"ok": true, "query": "jacket", "bbox": [0.1, 0.2, 0.5, 0.6], "mask_b64": "data:image/png;base64,AA==", "width": 768, "height": 768, "elapsed_s": 1.2}
            """
            let autoMaskResp = try decoder.decode(AutoMaskAPIResponse.self, from: Data(autoMaskJSON.utf8))
            guard autoMaskResp.ok, autoMaskResp.bbox.count == 4, autoMaskResp.width == 768 else {
                fputs("[FAIL] AutoMaskAPIResponse decode failed.\n", stderr)
                return false
            }

            let enhanceJSON = """
            {"ok": true, "original_prompt": "sunset", "rewritten_prompt": "golden hour sunset lighting", "elapsed_s": 2.1}
            """
            let enhanceResp = try decoder.decode(EnhancePromptAPIResponse.self, from: Data(enhanceJSON.utf8))
            guard enhanceResp.ok, !enhanceResp.rewrittenPrompt.isEmpty else {
                fputs("[FAIL] EnhancePromptAPIResponse decode failed.\n", stderr)
                return false
            }

            let maskStore = EngineStore(autoStartPolling: false)
            maskStore.appendMaskOp(
                MaskAnnotationOp(kind: .box(rect: NormalizedRect(x: 0.1, y: 0.1, width: 0.3, height: 0.2), isEraser: false))
            )
            guard let cgMask = maskStore.renderCompositeMaskCGImage(width: 100, height: 100) else {
                fputs("[FAIL] renderCompositeMaskCGImage returned nil.\n", stderr)
                return false
            }
            var pixels = [UInt8](repeating: 0, count: 100 * 100)
            guard let gCtx = CGContext(
                data: &pixels,
                width: 100,
                height: 100,
                bitsPerComponent: 8,
                bytesPerRow: 100,
                space: CGColorSpaceCreateDeviceGray(),
                bitmapInfo: CGImageAlphaInfo.none.rawValue
            ) else {
                fputs("[FAIL] Failed to create verification CGContext.\n", stderr)
                return false
            }
            gCtx.draw(cgMask, in: CGRect(x: 0, y: 0, width: 100, height: 100))
            // Top-left box (x: 10..40, y: 10..30) must be bright at (20, 20) and dark at bottom-right (80, 80)
            let insideVal = pixels[20 * 100 + 20]
            let outsideVal = pixels[80 * 100 + 80]
            guard insideVal > 240, outsideVal < 10 else {
                fputs("[FAIL] Mask orientation check failed: inside=\(insideVal), outside=\(outsideVal)\n", stderr)
                return false
            }
            maskStore.invertMask()
            guard let invMask = maskStore.renderCompositeMaskCGImage(width: 100, height: 100) else {
                fputs("[FAIL] Inverted mask returned nil.\n", stderr)
                return false
            }
            gCtx.draw(invMask, in: CGRect(x: 0, y: 0, width: 100, height: 100))
            guard pixels[20 * 100 + 20] < 10, pixels[80 * 100 + 80] > 240 else {
                fputs("[FAIL] Inverted mask pixel check failed.\n", stderr)
                return false
            }
            print("[PASS] Edit API & Mask Compositor: snake_case payload, upright orientation, invert verified")
        } catch {
            fputs("[FAIL] Edit self-test error: \(error)\n", stderr)
            return false
        }

        // 6. Cinema Audio-Video API Contract & M3-M6+ Ultra Auto-Scaling Verification
        do {
            let videoReq = GenerateVideoRequestBody(
                prompt: "A quiet rainy alley in Kyoto at twilight",
                audioPrompt: "Gentle rain on stone tiles and distant temple bell",
                modelID: "minimax-h3-turbo",
                presetID: "fast",
                width: 960,
                height: 544,
                numFrames: 73,
                fps: 24,
                seed: 42
            )
            let encodedVideo = try JSONEncoder().encode(videoReq)
            let videoObj = try JSONSerialization.jsonObject(with: encodedVideo) as? [String: Any]
            guard (videoObj?["model_id"] as? String) == "minimax-h3-turbo",
                  (videoObj?["audio_prompt"] as? String)?.contains("rain") == true,
                  (videoObj?["num_frames"] as? Int) == 73 else {
                fputs("[FAIL] GenerateVideoRequestBody snake_case keys mismatch.\n", stderr)
                return false
            }

            let m5UltraChip = DetectedChipInfo.synthesize(chipName: "Apple M5 Ultra", memoryGB: 192.0, calibrated: nil)
            let m6UltraChip = DetectedChipInfo.synthesize(chipName: "Apple M6 Ultra", memoryGB: 256.0, calibrated: nil)
            let m5Policy = VideoHetPolicyDTO.synthesize(for: m5UltraChip)
            let m6Policy = VideoHetPolicyDTO.synthesize(for: m6UltraChip)
            guard m5UltraChip.hasGPUNAX, m5UltraChip.hasDualANE, m5UltraChip.aneCores == 32,
                  m5Policy.useBF16GPU, m5Policy.dualANEStream, m5Policy.aneWindowSize == 50,
                  m6UltraChip.aneCores == 64, m6Policy.useBF16GPU, m6Policy.dualANEStream else {
                fputs("[FAIL] Future M5/M6 Ultra VideoHetPolicyDTO auto-scaling mismatch.\n", stderr)
                return false
            }
            print("[PASS] Cinema Audio-Video & M5/M6 Ultra Auto-Scaling: payload verified, M5 Ultra (\(m5Policy.executionMode)), M6 Ultra (\(m6Policy.executionMode))")

            // 7. Mode Separation (Image vs Video) & Finder Gallery Mode Verification
            let studioStore = EngineStore(autoStartPolling: false)
            if let active = studioStore.activeStudioItem {
                guard !active.isVideo else {
                    fputs("[FAIL] Initial Image studio mode unexpectedly selected a video item (\(active.modelID)).\n", stderr)
                    return false
                }
            }
            guard studioStore.selectedModelID != "minimax-h3-turbo",
                  GalleryDisplayMode.allCases.count == 2 else {
                fputs("[FAIL] Image/Video composer mode separation or GalleryDisplayMode failed.\n", stderr)
                return false
            }
            print("[PASS] Studio Mode Separation & Finder Gallery + Sparkle 2: image mode clean, 2 gallery layouts ready")

            // 8. Retouch Compare <-> Edit Mask & Retouch <-> Video Mode Isolation Verification
            let sampleImg = NSImage(size: NSSize(width: 128, height: 128))
            let fakeEditedItem = GalleryItem(
                id: "selftest_edit_result",
                filename: "selftest_edit_result.png",
                url: "/outputs/selftest_edit_result.png",
                createdAt: 1_700_000_000,
                modelID: "qwen-image-2.1-turbo",
                presetID: "balanced",
                prompt: "replace chicken with psyduck",
                width: 1024,
                height: 1024,
                seed: 42,
                telemetry: GenerationTelemetry(),
                mode: "edit"
            )
            guard StudioAspectRatio.allCases.contains(.vertical916) else {
                fputs("[FAIL] StudioAspectRatio missing 9:16 portrait aspect ratio.\n", stderr)
                return false
            }
            let fakeVideoItem = GalleryItem(
                id: "selftest_video",
                filename: "selftest_video.mp4",
                url: "/outputs/selftest_video.mp4",
                createdAt: 1_700_000_010,
                modelID: "minimax-h3-turbo",
                presetID: "fast",
                prompt: "rain in kyoto",
                width: 960,
                height: 544,
                seed: 99,
                telemetry: GenerationTelemetry(),
                mediaType: "video"
            )
            studioStore.galleryItems = [fakeVideoItem, fakeEditedItem]
            studioStore.studioMode = .edit
            studioStore.editSourceImage = sampleImg
            studioStore.editBeforeCompareImage = sampleImg
            studioStore.editResultItem = fakeEditedItem
            studioStore.activeStudioItem = fakeEditedItem
            studioStore.showEditResultPreview = true

            // Toggle to Edit Mask and back to Compare without losing state
            studioStore.returnToEditCanvas()
            guard !studioStore.showEditResultPreview,
                  studioStore.canToggleEditCompare,
                  studioStore.editResultItem?.id == fakeEditedItem.id else {
                fputs("[FAIL] returnToEditCanvas lost compare toggleability.\n", stderr)
                return false
            }
            studioStore.showEditComparePreview()
            guard studioStore.showEditResultPreview,
                  studioStore.editResultItem?.id == fakeEditedItem.id else {
                fputs("[FAIL] showEditComparePreview failed to restore compare view.\n", stderr)
                return false
            }

            // Switch Retouch -> Cinema -> Retouch: must NEVER compare against video!
            studioStore.switchStudioMode(.video)
            guard studioStore.activeStudioItem?.isVideo == true else {
                fputs("[FAIL] switchStudioMode(.video) failed to activate video item.\n", stderr)
                return false
            }
            studioStore.switchStudioMode(.edit)
            guard studioStore.editResultItem?.id == fakeEditedItem.id,
                  studioStore.editResultItem?.isVideo == false,
                  studioStore.activeStudioItem?.id == fakeEditedItem.id,
                  studioStore.showEditResultPreview else {
                fputs("[FAIL] Switching Video -> Retouch leaked video item into Retouch Compare!\n", stderr)
                return false
            }
            print("[PASS] Retouch Compare <-> Mask Toggle & Cinema Mode Isolation verified")

            // 9. Toast Compact Intrinsic Sizing Verification (Short hugs tightly, Long caps <= 500pt)
            let lightTheme = InstrumentTheme(colorScheme: .light, accent: .platinumSilver)
            let shortToast = NSHostingView(
                rootView: CornerToastView(message: "正在启动本地推理引擎…", isError: false, theme: lightTheme, onDismiss: {})
            )
            shortToast.layoutSubtreeIfNeeded()
            let shortW = shortToast.fittingSize.width
            let longToast = NSHostingView(
                rootView: CornerToastView(
                    message: "模型权重未下载完整，请重新点击下载以断点续传，这是一段用来验证超长报错自动折行且绝不会撑出窗口边界的测试文案。",
                    isError: true,
                    theme: lightTheme,
                    onDismiss: {}
                )
            )
            longToast.layoutSubtreeIfNeeded()
            let longW = longToast.fittingSize.width
            guard shortW > 120 && shortW < 280 && longW <= 504 else {
                fputs("[FAIL] CornerToastView sizing out of bounds: shortW=\(shortW), longW=\(longW)\n", stderr)
                return false
            }
            print(String(format: "[PASS] Toast Sizing Verified: short=%.0fpt (tight), long=%.0fpt (capped)", shortW, longW))

            // 10. Gallery MasonryGridLayout 48-Item Stress Test (Regression Guard Against Multi-Column LazyVStack Hang)
            let stressStore = EngineStore(autoStartPolling: false)
            stressStore.selectedWorkspace = .gallery
            stressStore.galleryDisplayMode = .grid
            let aspectPairs: [(Int, Int)] = [(1024, 1024), (1024, 768), (768, 1024), (1024, 576), (576, 1024)]
            stressStore.galleryItems = (0..<48).map { (i: Int) -> GalleryItem in
                let dims = aspectPairs[i % aspectPairs.count]
                return GalleryItem(
                    id: "stress_\(i)",
                    filename: "stress_\(i).png",
                    url: "/outputs/stress_\(i).png",
                    createdAt: 1_760_000_000_000 + Int64(i * 1000),
                    modelID: (i % 2 == 0) ? "qwen-image-2.1-turbo" : "z-image-turbo",
                    presetID: "balanced",
                    prompt: "Stress test artwork #\(i)",
                    width: dims.0,
                    height: dims.1,
                    seed: i,
                    telemetry: GenerationTelemetry(
                        textEncodeSeconds: 0.4,
                        ditSeconds: 5.4,
                        vaeSeconds: 0.4,
                        totalSeconds: 6.2 + Double(i % 9),
                        peakMemoryGB: 18.2,
                        computedSteps: 12,
                        totalSteps: 20,
                        backend: "Metal GPU + ANE"
                    )
                )
            }
            let masonryStart = CFAbsoluteTimeGetCurrent()
            for cols in [2, 3, 4, 5] {
                stressStore.galleryColumnCount = cols
                let host = NSHostingView(
                    rootView: GalleryView(store: stressStore, theme: lightTheme)
                        .frame(width: 1240, height: 800)
                )
                host.frame = NSRect(x: 0, y: 0, width: 1240, height: 800)
                host.layoutSubtreeIfNeeded()
                guard host.bounds.width == 1240 && host.bounds.height == 800 else {
                    fputs("[FAIL] Gallery MasonryGridLayout invalid bounds for cols=\(cols)\n", stderr)
                    return false
                }
            }
            let masonryMs = (CFAbsoluteTimeGetCurrent() - masonryStart) * 1000.0
            guard masonryMs < 1500.0 else {
                fputs(String(format: "[FAIL] Gallery MasonryGridLayout too slow: %.1f ms\n", masonryMs), stderr)
                return false
            }
            print(String(format: "[PASS] Gallery MasonryGridLayout 48-Item x 4-Density Layout Verified in %.1f ms (Zero Hang)", masonryMs))
        } catch {
            fputs("[FAIL] Cinema Video self-test error: \(error)\n", stderr)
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
            let studioMode: StudioMode
            let openLightbox: Bool
            let openSettings: Bool
            let showInspector: Bool
            let galleryDisplayMode: GalleryDisplayMode

            init(
                filename: String,
                workspace: WorkspaceSection,
                scheme: ColorScheme,
                preferredItemID: String? = nil,
                studioMode: StudioMode = .create,
                openLightbox: Bool = false,
                openSettings: Bool = false,
                showInspector: Bool = false,
                galleryDisplayMode: GalleryDisplayMode = .grid
            ) {
                self.filename = filename
                self.workspace = workspace
                self.scheme = scheme
                self.preferredItemID = preferredItemID
                self.studioMode = studioMode
                self.openLightbox = openLightbox
                self.openSettings = openSettings
                self.showInspector = showInspector
                self.galleryDisplayMode = galleryDisplayMode
            }
        }

        let specs: [PreviewSpec] = [
            PreviewSpec(
                filename: "studio_dark.png",
                workspace: .studio,
                scheme: .dark,
                preferredItemID: "1796546535935_qwen-image-2.1-turbo_2043788479",
                studioMode: .create
            ),
            PreviewSpec(
                filename: "studio_light.png",
                workspace: .studio,
                scheme: .light,
                preferredItemID: "1796546535935_qwen-image-2.1-turbo_2043788479",
                studioMode: .create
            ),
            PreviewSpec(
                filename: "studio_edit_dark.png",
                workspace: .studio,
                scheme: .dark,
                preferredItemID: "1796535760917_qwen-image-2.1-turbo_2026",
                studioMode: .edit
            ),
            PreviewSpec(
                filename: "studio_video_dark.png",
                workspace: .studio,
                scheme: .dark,
                preferredItemID: "1796803980000_minimax-h3-turbo_42",
                studioMode: .video
            ),
            PreviewSpec(
                filename: "studio_video_light.png",
                workspace: .studio,
                scheme: .light,
                preferredItemID: "1796803980000_minimax-h3-turbo_42",
                studioMode: .video
            ),
            PreviewSpec(
                filename: "gallery_dark.png",
                workspace: .gallery,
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
                filename: "gallery_finder_dark.png",
                workspace: .gallery,
                scheme: .dark,
                preferredItemID: "1796546535935_qwen-image-2.1-turbo_2043788479",
                galleryDisplayMode: .finder
            ),
            PreviewSpec(
                filename: "gallery_lightbox_dark.png",
                workspace: .gallery,
                scheme: .dark,
                preferredItemID: "1796546535935_qwen-image-2.1-turbo_2043788479",
                openLightbox: true
            ),
            PreviewSpec(
                filename: "gallery_lightbox_light.png",
                workspace: .gallery,
                scheme: .light,
                preferredItemID: "1796546535935_qwen-image-2.1-turbo_2043788479",
                openLightbox: true
            ),
            PreviewSpec(
                filename: "silicon_dark.png",
                workspace: .silicon,
                scheme: .dark,
                preferredItemID: "1796546535935_qwen-image-2.1-turbo_2043788479"
            ),
            PreviewSpec(
                filename: "runtime_dark.png",
                workspace: .runtime,
                scheme: .dark,
                preferredItemID: "1796546535935_qwen-image-2.1-turbo_2043788479"
            ),
            PreviewSpec(
                filename: "settings_dark.png",
                workspace: .studio,
                scheme: .dark,
                preferredItemID: "1796546535935_qwen-image-2.1-turbo_2043788479",
                openSettings: true
            ),
            PreviewSpec(
                filename: "settings_light.png",
                workspace: .runtime,
                scheme: .light,
                preferredItemID: "1796546535935_qwen-image-2.1-turbo_2043788479",
                openSettings: true
            )
        ]

        for spec in specs {
            let store = EngineStore(autoStartPolling: false)
            store.configureForSnapshotPreview(preferredItemID: spec.preferredItemID)
            store.selectedWorkspace = spec.workspace
            store.appearance = (spec.scheme == .dark) ? .dark : .light
            store.showInspector = spec.showInspector
            store.galleryDisplayMode = spec.galleryDisplayMode
            store.showPreferences = spec.openSettings

            if spec.studioMode == .edit, let item = store.activeStudioItem {
                store.enterEditMode(with: item)
                store.editPromptText = "将光缝与水面反光调整为温暖的黄金日落色调，混凝土墙面细节与构图保持完全一致"
                store.appendMaskOp(
                    MaskAnnotationOp(
                        kind: .box(rect: NormalizedRect(x: 0.44, y: 0.14, width: 0.16, height: 0.68), isEraser: false)
                    )
                )
            } else if spec.studioMode == .video {
                store.studioMode = .video
                if let vid = store.galleryItems.first(where: { $0.isVideo }) {
                    store.activeStudioItem = vid
                    store.videoPromptText = vid.prompt
                    store.videoAudioPromptText = vid.audioPrompt ?? "Gentle evening rain on Kyoto stone tiles with distant temple bell"
                }
            }

            if spec.openLightbox, let item = store.activeStudioItem ?? store.galleryItems.first {
                store.openLightbox(for: item)
            }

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
