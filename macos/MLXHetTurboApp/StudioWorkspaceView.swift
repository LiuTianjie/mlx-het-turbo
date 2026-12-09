import AppKit
import SwiftUI
import UniformTypeIdentifiers

// MARK: - 1. STUDIO WORKSPACE (Full-Bleed Apple Pro Darkroom + Floating Command Capsule)

struct StudioView: View {
    @ObservedObject var store: EngineStore
    let theme: InstrumentTheme

    @Environment(\.isSnapshotRendering) private var isSnapshotRendering
    @FocusState private var promptFieldFocused: Bool
    @State private var isComposerExpanded: Bool = false
    @State private var stagePanOffset: CGSize = .zero
    @State private var gesturePanOffset: CGSize = .zero
    @State private var gestureZoomFactor: CGFloat = 1.0
    @State private var isStageDropTargeted: Bool = false
    @State private var seedSpinTurns: Int = 0

    private var stageForceDark: Bool {
        theme.isDark
    }

    private var effectiveZoom: CGFloat {
        min(max(store.canvasZoomScale * gestureZoomFactor, 0.55), 2.8)
    }

    private var effectivePan: CGSize {
        CGSize(
            width: stagePanOffset.width + gesturePanOffset.width,
            height: stagePanOffset.height + gesturePanOffset.height
        )
    }

    private var hasRetouchRightPanel: Bool {
        store.studioMode == .edit && (
            store.editSourceImage != nil
            || (store.showEditResultPreview && store.canToggleEditCompare)
        )
    }

    private var currentAuraImage: NSImage? {
        if store.studioMode == .edit {
            if store.showEditResultPreview, let item = store.editResultItem, !item.isVideo {
                return store.loadImage(for: item)
            }
            return store.editSourceImage
        }
        if let item = store.activeStudioItem {
            return store.loadImage(for: item)
        }
        return nil
    }

    private var currentAuraKey: String {
        if store.studioMode == .edit {
            if store.showEditResultPreview, let item = store.editResultItem, !item.isVideo {
                return item.id
            }
            return store.editSourceItemID ?? "edit_source_\(store.editSourceLabel)"
        }
        return store.activeStudioItem?.id ?? "studio_default"
    }

    var body: some View {
        ZStack {
            // Consistent Unified Appearance Backdrop (Light Stays Light, Dark Stays Dark!)
            theme.canvas
                .ignoresSafeArea()

            // Whisper-Soft Ambient Artwork Optical Halo
            ambientArtworkAura
                .allowsHitTesting(false)

            // Main Stage Layer (Full-Bleed Direct Manipulation Canvas)
            GeometryReader { geo in
                ZStack {
                    // Center Hero Stage (Reserves Clean Right Track for Retouch HUD — Zero Overlap!)
                    stageCanvas(in: geo.size)
                        .frame(maxWidth: .infinity, maxHeight: .infinity)
                        .padding(.top, 46)
                        .padding(.bottom, composerReservedHeight)
                        .padding(.leading, hasRetouchRightPanel ? 24 : 56)
                        .padding(.trailing, hasRetouchRightPanel ? 272 : 56)

                    // Top Floating Mode & Spec Controls
                    VStack {
                        studioTopControls
                            .padding(.horizontal, 20)
                            .padding(.top, 4)
                        Spacer()
                    }

                    // Right Floating Controls: Unified Retouch HUD (Compare ↔ Mask) OR Circular Glass Tool Orbs
                    HStack {
                        Spacer()
                        if hasRetouchRightPanel {
                            HStack(spacing: 12) {
                                if store.showInspector,
                                   store.showEditResultPreview,
                                   let item = store.editResultItem, !item.isVideo {
                                    StudioInspectorHUD(store: store, item: item, theme: theme, forceDark: stageForceDark)
                                        .transition(.move(edge: .trailing).combined(with: .opacity))
                                }
                                if store.showEditResultPreview,
                                   store.canToggleEditCompare,
                                   let item = store.editResultItem {
                                    FloatingRetouchCompareHUD(store: store, item: item, theme: theme)
                                        .transition(.opacity.combined(with: .scale(scale: 0.98, anchor: .trailing)))
                                } else if store.editSourceImage != nil {
                                    FloatingRetouchHUD(store: store, theme: theme)
                                        .transition(.opacity.combined(with: .scale(scale: 0.98, anchor: .trailing)))
                                }
                            }
                            .padding(.trailing, 18)
                            .padding(.bottom, 64)
                        } else {
                            HStack(spacing: 12) {
                                if store.showInspector, let item = store.activeStudioItem {
                                    StudioInspectorHUD(store: store, item: item, theme: theme, forceDark: stageForceDark)
                                        .transition(.move(edge: .trailing).combined(with: .opacity))
                                }
                                floatingRightToolOrbs
                            }
                            .padding(.trailing, 18)
                            .padding(.bottom, 58)
                        }
                    }

                    // Bottom Sculptural Floating Liquid Glass Command Capsule (Single Unified Dock!)
                    VStack {
                        Spacer()
                        floatingCommandCapsule
                            .frame(maxWidth: 860)
                            .padding(.horizontal, 24)
                            .padding(.bottom, 18)
                    }
                }
            }
        }
        .onChange(of: promptFieldFocused) { _, focused in
            store.isTextInputFocused = focused
            if focused {
                withAnimation(DS.Motion.panelSpring) {
                    isComposerExpanded = true
                }
            }
        }
        .onChange(of: store.canvasZoomActual) { _, isActual in
            withAnimation(DS.Motion.quickSpring) {
                store.canvasZoomScale = isActual ? 1.65 : 1.0
                stagePanOffset = .zero
            }
        }
        .onChange(of: store.studioMode) { _, _ in
            withAnimation(DS.Motion.quickSpring) {
                store.canvasZoomScale = 1.0
                stagePanOffset = .zero
            }
        }
    }

    private var composerReservedHeight: CGFloat {
        if store.studioMode == .video { return 156 }
        if store.studioMode == .edit { return 148 }
        return (isComposerExpanded || isSnapshotRendering) ? 136 : 96
    }

    // MARK: - Ambient Artwork Optical Aura

    private var ambientArtworkAura: some View {
        let sampled = ArtworkAuraColorCache.auraColor(
            forKey: currentAuraKey,
            image: currentAuraImage,
            fallback: theme.accent
        )
        return RadialGradient(
            colors: [
                sampled.opacity(stageForceDark ? 0.24 : 0.14),
                sampled.opacity(stageForceDark ? 0.08 : 0.04),
                .clear
            ],
            center: UnitPoint(x: 0.5, y: 0.44),
            startRadius: 20,
            endRadius: 520
        )
        .blur(radius: 48)
        .animation(.easeInOut(duration: 0.65), value: currentAuraKey)
    }

    // MARK: - Top Whisper-Thin Mode Switcher & Zoom Pill

    private var studioTopControls: some View {
        HStack(spacing: 12) {
            SlidingSegmentedControl(
                items: [
                    .init(value: StudioMode.create, title: store.L("文生图", "Create")),
                    .init(value: StudioMode.edit, title: store.L("局部精修", "Retouch")),
                    .init(value: StudioMode.video, title: store.L("音画影院", "Cinema"), dotColor: theme.sage)
                ],
                selection: Binding(
                    get: { store.studioMode },
                    set: { store.switchStudioMode($0) }
                ),
                theme: theme,
                itemPaddingH: 11,
                height: 26,
                forceDark: stageForceDark,
                glassContainer: true
            )

            Spacer()

            // Right Compact Zoom & Active Artwork Spec Pill
            Button {
                PicavinciHaptics.alignment()
                withAnimation(DS.Motion.quickSpring) {
                    store.canvasZoomScale = 1.0
                    store.canvasZoomActual = false
                    stagePanOffset = .zero
                }
            } label: {
                HStack(spacing: 6) {
                    Text("\(Int((effectiveZoom * 100).rounded()))%")
                        .font(.system(size: 11, weight: .semibold, design: .monospaced))
                        .monospacedDigit()
                        .contentTransition(.numericText())
                    Text("·").opacity(0.4)
                    Text(stageSpecSummary)
                        .font(.system(size: 11, weight: .medium, design: .monospaced))
                        .lineLimit(1)
                }
                .foregroundStyle(stageForceDark ? Color(hex: 0xCBD5E1) : theme.inkSecondary)
                .padding(.horizontal, 11)
                .frame(height: 28)
                .picavinciGlass(in: Capsule(), theme: theme, elevated: false, interactive: true, forceDark: stageForceDark)
            }
            .buttonStyle(TactilePressButtonStyle())
            .pointingHandCursor()
            .help(store.L("点击重置 100% 画布缩放（支持双指捏合缩放与放大后拖拽）", "Reset 100% zoom (pinch to zoom, drag to pan)"))
        }
    }

    private var stageSpecSummary: String {
        if store.studioMode == .video {
            if let item = store.activeStudioItem, item.isVideo {
                let dur = String(format: "%.1fs", item.durationSeconds ?? 3.0)
                return "MiniMax-H3 · \(item.width)×\(item.height) · \(dur)"
            }
            return "MiniMax-H3 · \(store.selectedVideoSize.width)×\(store.selectedVideoSize.height)"
        }
        if store.studioMode == .edit {
            if store.showEditResultPreview, let item = store.editResultItem, !item.isVideo {
                let sec = item.telemetry.totalSeconds > 0 ? String(format: " · %.1fs", item.telemetry.totalSeconds) : ""
                return "\(item.modelDisplayName) · \(item.width)×\(item.height)\(sec)"
            }
            let px = store.editSourcePixelSize
            return "Qwen-Image-2.1 · \(px.width)×\(px.height)"
        }
        if let item = store.activeStudioItem {
            let sec = item.telemetry.totalSeconds > 0 ? String(format: " · %.1fs", item.telemetry.totalSeconds) : ""
            return "\(item.modelDisplayName) · \(item.width)×\(item.height)\(sec)"
        }
        let dims = store.selectedAspectRatio.dimensions(baseSize: store.selectedSize)
        return "\(store.selectedModelRecord?.shortName ?? "Qwen 2.1") · \(dims.width)×\(dims.height)"
    }

    // MARK: - Center Stage Dispatcher (Create / Retouch / Cinema)

    @ViewBuilder
    private func stageCanvas(in bounds: CGSize) -> some View {
        let availW = max(bounds.width - (hasRetouchRightPanel ? 316 : 132), 280)
        let availH = max(bounds.height - composerReservedHeight - 64, 220)

        ZStack {
            switch store.studioMode {
            case .create:
                createStage(availW: availW, availH: availH)
            case .edit:
                retouchStage(availW: availW, availH: availH)
            case .video:
                cinemaStage(availW: availW, availH: availH)
            }
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
    }

    // MARK: - 1A. Create Stage (Zoom/Pan + Drag-Out + Live Latent Diffusion Halo)

    @ViewBuilder
    private func createStage(availW: CGFloat, availH: CGFloat) -> some View {
        if let item = store.activeStudioItem, !item.isVideo, let img = store.loadImage(for: item) {
            let aspect = max(0.45, min(2.2, img.size.width / max(img.size.height, 1)))
            let fitted = fitRect(aspect: aspect, maxW: availW, maxH: availH)

            ZStack {
                Image(nsImage: img)
                    .resizable()
                    .interpolation(.high)
                    .aspectRatio(contentMode: .fit)
                    .frame(width: fitted.width, height: fitted.height)
                    .blur(radius: store.isBusyGenerating ? 14 : 0)
                    .animation(.easeInOut(duration: 0.35), value: store.isBusyGenerating)

                if store.isBusyGenerating {
                    LiveLatentDiffusionOverlay(store: store, theme: theme)
                        .frame(width: fitted.width, height: fitted.height)
                        .transition(.opacity)
                }
            }
            .frame(width: fitted.width, height: fitted.height)
            .clipShape(RoundedRectangle(cornerRadius: 18, style: .continuous))
            .overlay(
                RoundedRectangle(cornerRadius: 18, style: .continuous)
                    .strokeBorder(
                        LinearGradient(
                            colors: [.white.opacity(theme.isDark ? 0.14 : 0.65), .white.opacity(0.03)],
                            startPoint: .top,
                            endPoint: .bottom
                        ),
                        lineWidth: 0.85
                    )
            )
            .shadow(
                color: .black.opacity(theme.isDark ? 0.58 : 0.14),
                radius: 36,
                y: 14
            )
            .scaleEffect(effectiveZoom)
            .offset(effectivePan)
            .id(item.id)
            .transition(.opacity.combined(with: .scale(scale: 0.965)))
            .modifier(DirectManipulationCanvasModifier(
                zoomScale: $store.canvasZoomScale,
                gestureZoomFactor: $gestureZoomFactor,
                panOffset: $stagePanOffset,
                gesturePanOffset: $gesturePanOffset,
                isSnapshot: isSnapshotRendering
            ))
            .modifier(SnapshotSafeDraggableFileModifier(url: item.localMediaURL(repoRoot: store.repoRoot)))
        } else if store.isBusyGenerating {
            let side = min(availW, availH, 540)
            LiveLatentDiffusionOverlay(store: store, theme: theme)
                .frame(width: side, height: side)
                .clipShape(RoundedRectangle(cornerRadius: 18, style: .continuous))
                .overlay(RoundedRectangle(cornerRadius: 18, style: .continuous).strokeBorder(theme.hairlineStrong, lineWidth: 0.85))
                .shadow(color: .black.opacity(theme.isDark ? 0.45 : 0.10), radius: 28, y: 10)
        } else {
            emptyCreateStage
        }
    }

    private var emptyCreateStage: some View {
        VStack(spacing: 14) {
            PicavinciPrismMarkView(theme: theme, size: 46)
                .shadow(color: theme.accent.opacity(0.35), radius: 18, y: 6)

            Text(store.L("创作画布已就绪", "Studio Stage Ready"))
                .font(.system(size: 16.5, weight: .semibold))
                .foregroundStyle(theme.inkPrimary)

            Text(store.L("在下方指令舱输入画面描述，或按 ⌘2 浏览图库作品。", "Describe a scene below, or press ⌘2 to browse Gallery artworks."))
                .font(.system(size: 12.5))
                .foregroundStyle(theme.inkSecondary)
        }
        .padding(32)
    }

    // MARK: - 1B. Retouch Stage (Split-Curtain Wiper OR Cached Feathered Mask Canvas)

    @ViewBuilder
    private func retouchStage(availW: CGFloat, availH: CGFloat) -> some View {
        if store.showEditResultPreview,
           let item = store.editResultItem, !item.isVideo,
           let afterImg = store.loadImage(for: item) {
            let aspect = max(0.45, min(2.2, afterImg.size.width / max(afterImg.size.height, 1)))
            let fitted = fitRect(aspect: aspect, maxW: availW, maxH: availH)

            if let beforeImg = store.editBeforeCompareImage {
                SplitCurtainCompareView(
                    beforeImage: beforeImg,
                    afterImage: afterImg,
                    displayWidth: fitted.width,
                    displayHeight: fitted.height,
                    splitFraction: $store.splitCompareFraction,
                    language: store.language,
                    theme: theme
                )
                .transition(.opacity.combined(with: .scale(scale: 0.985)))
            } else {
                Image(nsImage: afterImg)
                    .resizable()
                    .interpolation(.high)
                    .aspectRatio(contentMode: .fit)
                    .frame(width: fitted.width, height: fitted.height)
                    .clipShape(RoundedRectangle(cornerRadius: 16, style: .continuous))
                    .shadow(color: .black.opacity(theme.isDark ? 0.56 : 0.14), radius: 34, y: 14)
            }
        } else if let sourceImg = store.editSourceImage {
            let aspect = max(0.45, min(2.2, sourceImg.size.width / max(sourceImg.size.height, 1)))
            let fitted = fitRect(aspect: aspect, maxW: availW, maxH: availH)

            ZStack {
                AtelierAnnotationCanvasView(
                    store: store,
                    sourceImage: sourceImg,
                    displayWidth: fitted.width,
                    displayHeight: fitted.height,
                    theme: theme
                )
                if store.isBusyGenerating && !store.isRunningAutoMask {
                    LiveLatentDiffusionOverlay(store: store, theme: theme)
                        .frame(width: fitted.width, height: fitted.height)
                        .clipShape(RoundedRectangle(cornerRadius: 16, style: .continuous))
                }
            }
        } else {
            emptyRetouchDropStage
        }
    }

    private var emptyRetouchDropStage: some View {
        VStack(spacing: 14) {
            ZStack {
                Circle()
                    .fill(theme.accent.opacity(0.14))
                    .frame(width: 58, height: 58)
                PicavinciIcon(symbol: .upload, size: 26, strokeWidth: 1.55)
                    .foregroundStyle(theme.inkPrimary)
            }
            Text(store.L("拖入本地照片进入局部精修", "Drop a Photo to Retouch"))
                .font(.system(size: 16, weight: .semibold))
                .foregroundStyle(theme.inkPrimary)
            Text(store.L("支持涂抹光感羽化遮罩、Qwen3-VL 智能选区与分屏卷帘实时对比。", "Paint feathered masks, run AI auto-select, and compare with a live split curtain."))
                .font(.system(size: 12.5))
                .foregroundStyle(theme.inkSecondary)
                .multilineTextAlignment(.center)
                .frame(maxWidth: 360)

            AtelierPrimaryButton(
                title: store.L("选择本地图片…", "Choose Image..."),
                symbol: "folder",
                theme: theme,
                height: 34
            ) {
                store.importEditSourceFromDisk()
            }
            .padding(.top, 4)
        }
        .padding(36)
        .frame(width: 440, height: 270)
        .picavinciGlass(in: RoundedRectangle(cornerRadius: 22, style: .continuous), theme: theme)
        .overlay(
            RoundedRectangle(cornerRadius: 22, style: .continuous)
                .strokeBorder(isStageDropTargeted ? theme.accent : .clear, style: StrokeStyle(lineWidth: 2, dash: [7, 5]))
        )
        .modifier(SnapshotSafeFileDropModifier(isTargeted: $isStageDropTargeted) { providers in
            guard let p = providers.first(where: { $0.hasItemConformingToTypeIdentifier(UTType.fileURL.identifier) }) else { return false }
            p.loadItem(forTypeIdentifier: UTType.fileURL.identifier, options: nil) { item, _ in
                guard let data = item as? Data, let url = URL(dataRepresentation: data, relativeTo: nil) else { return }
                Task { @MainActor in store.importEditSource(from: url) }
            }
            return true
        })
    }

    // MARK: - 1C. Cinema Audio-Video Stage (MiniMax-H3 Auto-Darkroom)

    @ViewBuilder
    private func cinemaStage(availW: CGFloat, availH: CGFloat) -> some View {
        if let item = store.activeStudioItem, item.isVideo {
            let aspect = max(1.0, min(2.2, Double(item.width) / Double(max(item.height, 1))))
            let fitted = fitRect(aspect: CGFloat(aspect), maxW: availW + 40, maxH: availH)

            ZStack {
                AtelierVideoPlayerView(
                    videoURL: store.videoFileURL(for: item),
                    posterImage: store.loadImage(for: item),
                    durationSeconds: item.durationSeconds ?? 3.0,
                    hasAudio: item.hasAudio ?? true,
                    width: fitted.width,
                    height: fitted.height,
                    theme: theme,
                    onExpand: { store.openLightbox(for: item) }
                )

                if store.isBusyGenerating {
                    LiveLatentDiffusionOverlay(store: store, theme: theme)
                        .frame(width: fitted.width, height: fitted.height)
                        .clipShape(RoundedRectangle(cornerRadius: 18, style: .continuous))
                }
            }
            .id(item.id)
            .transition(.opacity.combined(with: .scale(scale: 0.97)))
            .modifier(SnapshotSafeDraggableFileModifier(url: store.videoFileURL(for: item)))
        } else if store.isBusyGenerating {
            let fitted = fitRect(aspect: 16.0 / 9.0, maxW: availW, maxH: availH)
            LiveLatentDiffusionOverlay(store: store, theme: theme)
                .frame(width: fitted.width, height: fitted.height)
                .clipShape(RoundedRectangle(cornerRadius: 18, style: .continuous))
                .overlay(RoundedRectangle(cornerRadius: 18, style: .continuous).strokeBorder(.white.opacity(0.12), lineWidth: 0.85))
        } else {
            VStack(spacing: 14) {
                ZStack {
                    Circle()
                        .fill(theme.sage.opacity(0.14))
                        .frame(width: 58, height: 58)
                    PicavinciIcon(symbol: .cinema, size: 26, strokeWidth: 1.55)
                        .foregroundStyle(theme.sage)
                }
                Text(store.L("MiniMax-H3 音画影院", "MiniMax-H3 Cinema Studio"))
                    .font(.system(size: 16.5, weight: .semibold))
                    .foregroundStyle(theme.inkPrimary)
                Text(store.L("33.1B 原生音画一体生成 · 24fps 电影级画面与 32 kHz 立体声同步合成。", "33.1B native 24fps cinema & 32 kHz stereo soundscape synthesis."))
                    .font(.system(size: 12.5))
                    .foregroundStyle(theme.inkSecondary)
            }
            .padding(32)
        }
    }

    // MARK: - Floating Right Circular Glass Tool Orbs

    private var floatingRightToolOrbs: some View {
        let active = store.activeStudioItem
        return VStack(spacing: 10) {
            if store.studioMode == .create, let item = active, !item.isVideo {
                PicavinciGlassOrbButton(
                    symbol: "paintbrush.pointed",
                    tooltip: store.L("局部精修 (⌘E)", "Retouch (⌘E)"),
                    theme: theme,
                    forceDark: stageForceDark,
                    tooltipEdge: .leading
                ) {
                    store.enterEditMode(with: item)
                }

                PicavinciGlassOrbButton(
                    symbol: store.canvasZoomScale > 1.05 ? "arrow.down.right.and.arrow.up.left" : "plus.magnifyingglass",
                    tooltip: store.canvasZoomScale > 1.05 ? store.L("还原画布比例", "Fit Canvas") : store.L("放大查看细节", "Zoom In"),
                    theme: theme,
                    isActive: store.canvasZoomScale > 1.05,
                    forceDark: stageForceDark,
                    tooltipEdge: .leading
                ) {
                    PicavinciHaptics.alignment()
                    withAnimation(DS.Motion.quickSpring) {
                        store.canvasZoomScale = store.canvasZoomScale > 1.05 ? 1.0 : 1.75
                        stagePanOffset = .zero
                    }
                }
            }

            if let item = active {
                if !item.isVideo {
                    PicavinciGlassOrbButton(
                        symbol: "doc.on.doc",
                        tooltip: store.L("复制图像", "Copy Image"),
                        theme: theme,
                        forceDark: stageForceDark,
                        tooltipEdge: .leading
                    ) {
                        store.copyArtwork(item)
                    }
                }

                PicavinciGlassOrbButton(
                    symbol: "square.and.arrow.down",
                    tooltip: item.isVideo ? store.L("导出 MP4…", "Export MP4...") : store.L("导出 PNG…", "Export PNG..."),
                    theme: theme,
                    forceDark: stageForceDark,
                    tooltipEdge: .leading
                ) {
                    store.saveArtwork(item)
                }

                PicavinciGlassOrbButton(
                    symbol: "folder",
                    tooltip: store.L("在访达中显示", "Reveal in Finder"),
                    theme: theme,
                    forceDark: stageForceDark,
                    tooltipEdge: .leading
                ) {
                    store.revealInFinder(item)
                }

                PicavinciGlassOrbButton(
                    symbol: "sidebar.right",
                    tooltip: store.L("作品规格与耗时 (⌘I)", "Inspector (⌘I)"),
                    theme: theme,
                    isActive: store.showInspector,
                    forceDark: stageForceDark,
                    tooltipEdge: .leading
                ) {
                    withAnimation(DS.Motion.panelSpring) {
                        store.showInspector.toggle()
                    }
                }
            }
        }
    }

    // MARK: - Single Unified Floating Liquid Glass Command Capsule (NEVER Double Stacked Boxes!)

    private var floatingCommandCapsule: some View {
        VStack(spacing: 0) {
            // 1. Optional Integrated Top Status Lip (Engine Offline / Download / Bootstrap — INSIDE the Same Glass Shell!)
            if let lip = integratedStatusLip {
                lip
                    .transition(.move(edge: .top).combined(with: .opacity))
                Rectangle()
                    .fill(stageForceDark ? Color.white.opacity(0.08) : theme.hairline)
                    .frame(height: 0.75)
            }

            // 2. Smooth Expandable Parameter Tray (Dynamic Island Spring Unfold!)
            if isComposerExpanded || isSnapshotRendering || store.studioMode != .create {
                composerDrawerStrip
                    .padding(.horizontal, 14)
                    .padding(.top, 10)
                    .padding(.bottom, 8)
                    .transition(.opacity.combined(with: .move(edge: .bottom)))

                Rectangle()
                    .fill(stageForceDark ? Color.white.opacity(0.07) : theme.hairline)
                    .frame(height: 0.75)
                    .padding(.horizontal, 14)
            }

            // 3. Dedicated Cinema Soundscape Audio Track (Video Mode Only)
            if store.studioMode == .video {
                cinemaSoundscapeRow
                    .padding(.horizontal, 14)
                    .padding(.vertical, 7)

                Rectangle()
                    .fill(Color.white.opacity(0.07))
                    .frame(height: 0.75)
                    .padding(.horizontal, 14)
            }

            // 4. Core Single-Line Sculptural Prompt Bar + Primary Shutter CTA
            HStack(spacing: 10) {
                // Optical Aperture Drawer Toggle Orb
                Button {
                    withAnimation(DS.Motion.panelSpring) {
                        isComposerExpanded.toggle()
                    }
                    PicavinciHaptics.generic()
                } label: {
                    PicavinciIcon(symbol: .aperture, size: 16, strokeWidth: 1.6)
                        .foregroundStyle(
                            isComposerExpanded
                                ? (stageForceDark ? .white : theme.inkPrimary)
                                : (stageForceDark ? Color(hex: 0x94A3B8) : theme.inkSecondary)
                        )
                        .frame(width: 32, height: 32)
                        .background(
                            Circle()
                                .fill(
                                    isComposerExpanded
                                        ? (stageForceDark ? Color.white.opacity(0.14) : Color.black.opacity(0.08))
                                        : (stageForceDark ? Color.white.opacity(0.06) : theme.well)
                                )
                        )
                }
                .buttonStyle(TactilePressButtonStyle(pressedScale: 0.92))
                .pointingHandCursor()
                .picavinciTooltip(
                    isComposerExpanded
                        ? store.L("收起模型与画幅参数", "Hide Model & Ratio Tray")
                        : store.L("展开模型与画幅参数", "Show Model & Ratio Tray"),
                    edge: .top
                )

                // Prompt Editor (Snapshot-Safe Static Text Fallback! Zero redundant model pill beside CTA!)
                promptFieldView
                    .frame(maxWidth: .infinity, alignment: .leading)

                // Primary Tactile Shutter CTA
                AtelierPrimaryButton(
                    title: primaryCTATitle,
                    symbol: primaryCTASymbol,
                    shortcutHint: "⌘↩",
                    theme: theme,
                    isBusy: store.isBusyGenerating,
                    disabled: !store.canTriggerPrimaryStudioAction,
                    forceDark: stageForceDark,
                    height: 34
                ) {
                    promptFieldFocused = false
                    store.performPrimaryStudioAction()
                }
            }
            .padding(.horizontal, 12)
            .padding(.vertical, 10)
        }
        .picavinciGlass(
            in: RoundedRectangle(cornerRadius: 24, style: .continuous),
            theme: theme,
            elevated: true,
            forceDark: stageForceDark
        )
        .animation(DS.Motion.panelSpring, value: isComposerExpanded)
    }

    @ViewBuilder
    private var promptFieldView: some View {
        let placeholder: String = {
            switch store.studioMode {
            case .create: return store.L("描述你的光影与画面…", "Describe lighting, lens, and scene...")
            case .edit: return store.L("描述想要修改的局部细节…", "Describe the local retouch...")
            case .video: return store.L("描述 24fps 电影镜头与动态运镜…", "Describe 24fps cinema shot & camera motion...")
            }
        }()
        let textBinding: Binding<String> = {
            switch store.studioMode {
            case .create: return $store.promptText
            case .edit: return $store.editPromptText
            case .video: return $store.videoPromptText
            }
        }()

        if isSnapshotRendering {
            Text(textBinding.wrappedValue.isEmpty ? placeholder : textBinding.wrappedValue)
                .font(.system(size: 13.5, weight: .regular))
                .foregroundStyle(textBinding.wrappedValue.isEmpty ? Color(hex: 0x64748B) : (stageForceDark ? Color(hex: 0xF1F5F9) : theme.inkPrimary))
                .lineLimit(2)
        } else {
            TextField(placeholder, text: textBinding, axis: .vertical)
                .textFieldStyle(.plain)
                .focusEffectDisabled()
                .font(.system(size: 13.5, weight: .regular))
                .foregroundStyle(stageForceDark ? Color(hex: 0xF1F5F9) : theme.inkPrimary)
                .lineLimit(1...3)
                .focused($promptFieldFocused)
                .onSubmit {
                    if store.canTriggerPrimaryStudioAction {
                        store.performPrimaryStudioAction()
                    }
                }
        }
    }

    private var cinemaSoundscapeRow: some View {
        HStack(spacing: 9) {
            ZStack {
                Circle()
                    .fill(theme.sage.opacity(0.18))
                    .frame(width: 22, height: 22)
                PicavinciIcon(symbol: .waveform, size: 12.5, strokeWidth: 1.75)
                    .foregroundStyle(theme.sage)
            }

            if isSnapshotRendering {
                Text(store.videoAudioPromptText.isEmpty ? store.L("环境音景提示词（32 kHz 立体声）…", "32 kHz ambient soundscape prompt...") : store.videoAudioPromptText)
                    .font(.system(size: 12))
                    .foregroundStyle(theme.sage.opacity(0.92))
                    .lineLimit(1)
            } else {
                TextField(
                    store.L("环境音景提示词（如：细雨敲打青石板、远处寺庙钟声 · 32kHz）…", "Soundscape prompt (rain on stone, distant bell · 32kHz)..."),
                    text: $store.videoAudioPromptText
                )
                .textFieldStyle(.plain)
                .focusEffectDisabled()
                .font(.system(size: 12))
                .foregroundStyle(theme.sage.opacity(0.95))
                .focused($promptFieldFocused)
            }

            Spacer(minLength: 4)

            Text("Sol-H3 · 32kHz")
                .font(.system(size: 10, weight: .medium, design: .monospaced))
                .foregroundStyle(Color(hex: 0x64748B))
        }
    }

    // MARK: - Expandable Parameter Strip (Create / Edit / Video)

    @ViewBuilder
    private var composerDrawerStrip: some View {
        switch store.studioMode {
        case .create:
            HStack(spacing: 8) {
                // 1. Model Dropdown Pill
                let imageModels = store.models.filter { !$0.isVideoModel }
                if !imageModels.isEmpty {
                    let activeModelLabel: String = {
                        switch store.selectedModelID {
                        case "z-image-turbo": return "Z-Image"
                        case "qwen-image-2.1-turbo": return "Qwen-2.1"
                        case "flux1-schnell-turbo": return "FLUX.1"
                        default: return store.selectedModelRecord?.shortName ?? "Qwen-2.1"
                        }
                    }()
                    PicavinciMenuPill(
                        value: activeModelLabel,
                        theme: theme,
                        forceDark: stageForceDark
                    ) {
                        ForEach(imageModels) { model in
                            Button {
                                store.selectedModelID = model.id
                                PicavinciHaptics.generic()
                            } label: {
                                let statusSuffix = model.downloaded ? "" : store.L("（未下载）", " (Not Downloaded)")
                                if store.selectedModelID == model.id {
                                    Label("\(model.name)\(statusSuffix)", systemImage: "checkmark")
                                } else {
                                    Text("\(model.name)\(statusSuffix)")
                                }
                            }
                        }
                    }
                }

                // 2. Aspect Ratio Dropdown Pill (1:1 / 4:3 / 3:4 / 16:9 / 9:16)
                PicavinciMenuPill(
                    value: store.selectedAspectRatio.rawValue,
                    theme: theme,
                    monospaced: true,
                    forceDark: stageForceDark
                ) {
                    ForEach(StudioAspectRatio.allCases) { ratio in
                        let dims = ratio.dimensions(baseSize: store.selectedSize)
                        Button {
                            store.selectedAspectRatio = ratio
                            PicavinciHaptics.generic()
                        } label: {
                            let label = "\(ratio.label(in: store.language))  ·  \(dims.width)×\(dims.height)"
                            if store.selectedAspectRatio == ratio {
                                Label(label, systemImage: "checkmark")
                            } else {
                                Text(label)
                            }
                        }
                    }
                }

                // 3. Resolution Dropdown Pill (512 / 768 / 1024)
                PicavinciMenuPill(
                    value: "\(store.selectedSize)px",
                    theme: theme,
                    monospaced: true,
                    forceDark: stageForceDark
                ) {
                    ForEach([512, 768, 1024], id: \.self) { size in
                        let dims = store.selectedAspectRatio.dimensions(baseSize: size)
                        Button {
                            store.selectedSize = size
                            PicavinciHaptics.generic()
                        } label: {
                            let label = "\(size)px  (\(dims.width)×\(dims.height))"
                            if store.selectedSize == size {
                                Label(label, systemImage: "checkmark")
                            } else {
                                Text(label)
                            }
                        }
                    }
                }

                // 4. Quality / Speed Preset Dropdown Pill
                let activePresetLabel: String = {
                    switch store.selectedPresetID {
                    case "fast": return store.L("极速", "Fast")
                    case "exact": return store.L("无损", "Exact")
                    default: return store.L("均衡", "Balanced")
                    }
                }()
                PicavinciMenuPill(
                    value: activePresetLabel,
                    theme: theme,
                    forceDark: stageForceDark
                ) {
                    let presets: [(id: String, zh: String, en: String)] = [
                        ("fast", "极速 · 更快出图", "Fast · Quick Draft"),
                        ("balanced", "均衡 · 推荐画质", "Balanced · Recommended"),
                        ("exact", "无损 · 全步精绘", "Exact · Full Steps")
                    ]
                    ForEach(presets, id: \.id) { preset in
                        Button {
                            store.selectedPresetID = preset.id
                            PicavinciHaptics.generic()
                        } label: {
                            let label = store.L(preset.zh, preset.en)
                            if store.selectedPresetID == preset.id {
                                Label(label, systemImage: "checkmark")
                            } else {
                                Text(label)
                            }
                        }
                    }
                }

                Spacer(minLength: 4)

                seedCompactPill
                    .fixedSize(horizontal: true, vertical: false)
            }

        case .edit:
            HStack(spacing: 8) {
                if let thumb = store.editSourceImage {
                    Image(nsImage: thumb)
                        .resizable()
                        .aspectRatio(contentMode: .fill)
                        .frame(width: 24, height: 24)
                        .clipShape(RoundedRectangle(cornerRadius: 6, style: .continuous))
                        .allowsHitTesting(false)
                        .overlay(RoundedRectangle(cornerRadius: 6, style: .continuous).strokeBorder(.white.opacity(0.18), lineWidth: 0.7).allowsHitTesting(false))
                }

                HStack(spacing: 5) {
                    Circle()
                        .fill(store.hasActiveMask ? theme.accent : theme.sage)
                        .frame(width: 6, height: 6)
                    Text(store.hasActiveMask ? store.L("局部遮罩 · 框外零漂移", "Masked · Zero-Drift") : store.L("整图指令精修", "Full-Image Edit"))
                        .font(.system(size: 11, weight: .medium))
                        .foregroundStyle(store.hasActiveMask ? theme.accent : theme.inkSecondary)
                }
                .padding(.horizontal, 9)
                .frame(height: 24)
                .background((store.hasActiveMask ? theme.accent.opacity(0.14) : theme.well), in: Capsule())

                // Reference Attachments
                ForEach(store.editReferenceAttachments) { att in
                    if let refImg = store.referenceThumbnail(for: att) {
                        ZStack(alignment: .topTrailing) {
                            Image(nsImage: refImg)
                                .resizable()
                                .aspectRatio(contentMode: .fill)
                                .frame(width: 24, height: 24)
                                .clipShape(RoundedRectangle(cornerRadius: 6, style: .continuous))
                                .allowsHitTesting(false)
                            Button {
                                store.removeReferenceAttachment(att.id)
                            } label: {
                                PicavinciIcon(symbol: .close, size: 7.5, strokeWidth: 2.2)
                                    .foregroundStyle(.white)
                                    .frame(width: 13, height: 13)
                                    .background(Color.black.opacity(0.75), in: Circle())
                            }
                            .buttonStyle(.plain)
                            .offset(x: 3, y: -3)
                        }
                    }
                }

                if store.editReferenceAttachments.count < 4 {
                    AtelierSecondaryButton(
                        title: store.L("+ 参考图", "+ Ref"),
                        theme: theme,
                        disabled: store.isBusyGenerating,
                        compact: true,
                        forceDark: stageForceDark
                    ) {
                        store.addReferenceImageFromDisk()
                    }
                }

                Spacer(minLength: 4)

                AtelierSecondaryButton(
                    title: store.L("AI 润色", "Refine"),
                    symbol: "wand.and.stars",
                    theme: theme,
                    isActive: store.isEnhancingPrompt,
                    disabled: store.editPromptText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty || store.editSourceImage == nil || store.isBusyGenerating,
                    compact: true,
                    forceDark: stageForceDark
                ) {
                    store.runEnhanceEditPrompt()
                }

                seedCompactPill
            }

        case .video:
            HStack(spacing: 8) {
                let videoSizeLabel = "\(store.selectedVideoSize.height)p"
                PicavinciMenuPill(
                    value: videoSizeLabel,
                    theme: theme,
                    monospaced: true,
                    forceDark: stageForceDark
                ) {
                    let specs: [(spec: ModelSizeSpec, title: String)] = [
                        (ModelSizeSpec(width: 832, height: 480), "480p  (832×480)"),
                        (ModelSizeSpec(width: 960, height: 544), "544p  (960×544)"),
                        (ModelSizeSpec(width: 1216, height: 704), "704p  (1216×704)")
                    ]
                    ForEach(specs, id: \.title) { entry in
                        Button {
                            store.selectedVideoSize = entry.spec
                            PicavinciHaptics.generic()
                        } label: {
                            if store.selectedVideoSize == entry.spec {
                                Label(entry.title, systemImage: "checkmark")
                            } else {
                                Text(entry.title)
                            }
                        }
                    }
                }

                let durationLabel: String = {
                    switch store.selectedVideoFrames {
                    case 56: return "2.3s"
                    case 124: return "5.2s"
                    default: return "3.0s"
                    }
                }()
                PicavinciMenuPill(
                    value: durationLabel,
                    theme: theme,
                    monospaced: true,
                    forceDark: stageForceDark
                ) {
                    let durations: [(frames: Int, label: String)] = [
                        (56, store.L("2.3s · 56 帧", "2.3s · 56 frames")),
                        (73, store.L("3.0s · 73 帧", "3.0s · 73 frames")),
                        (124, store.L("5.2s · 124 帧", "5.2s · 124 frames"))
                    ]
                    ForEach(durations, id: \.frames) { d in
                        Button {
                            store.selectedVideoFrames = d.frames
                            PicavinciHaptics.generic()
                        } label: {
                            if store.selectedVideoFrames == d.frames {
                                Label(d.label, systemImage: "checkmark")
                            } else {
                                Text(d.label)
                            }
                        }
                    }
                }

                let videoPresetLabel = (store.selectedVideoPresetID == "exact")
                    ? store.L("8步原味", "8-Step")
                    : store.L("4步极速", "4-Step")
                PicavinciMenuPill(
                    value: videoPresetLabel,
                    theme: theme,
                    forceDark: stageForceDark
                ) {
                    let presets: [(id: String, zh: String, en: String)] = [
                        ("fast", "4步极速 · 更快生成", "4-Step · Faster"),
                        ("exact", "8步原味 · 更高细节", "8-Step · Full Detail")
                    ]
                    ForEach(presets, id: \.id) { p in
                        Button {
                            store.selectedVideoPresetID = p.id
                            PicavinciHaptics.generic()
                        } label: {
                            let label = store.L(p.zh, p.en)
                            if store.selectedVideoPresetID == p.id {
                                Label(label, systemImage: "checkmark")
                            } else {
                                Text(label)
                            }
                        }
                    }
                }

                Spacer(minLength: 4)

                seedCompactPill
            }
        }
    }

    private var seedCompactPill: some View {
        HStack(spacing: 5) {
            Text("#")
                .font(.system(size: 10.5, weight: .semibold, design: .monospaced))
                .foregroundStyle(stageForceDark ? Color(hex: 0x64748B) : theme.inkTertiary)
            if isSnapshotRendering {
                Text(store.seedText.isEmpty ? "Auto" : store.seedText)
                    .font(.system(size: 10.5, weight: .medium, design: .monospaced))
                    .foregroundStyle(stageForceDark ? Color(hex: 0xCBD5E1) : theme.inkSecondary)
                    .frame(width: 68, alignment: .leading)
            } else {
                TextField("Auto", text: $store.seedText)
                    .textFieldStyle(.plain)
                    .focusEffectDisabled()
                    .font(.system(size: 10.5, weight: .medium, design: .monospaced))
                    .foregroundStyle(stageForceDark ? Color(hex: 0xE2E8F0) : theme.inkPrimary)
                    .frame(width: 68)
                    .focused($promptFieldFocused)
            }
            Button {
                seedSpinTurns += 1
                store.randomizeSeed()
                PicavinciHaptics.generic()
            } label: {
                PicavinciIcon(symbol: .seedDice, size: 12.5, strokeWidth: 1.6)
                    .foregroundStyle(stageForceDark ? Color(hex: 0x94A3B8) : theme.inkSecondary)
                    .rotationEffect(.degrees(Double(seedSpinTurns) * 180))
                    .animation(DS.Motion.quickSpring, value: seedSpinTurns)
            }
            .buttonStyle(.plain)
            .pointingHandCursor()
            .picavinciTooltip(store.L("随机种子 (⇧⌘R)", "Randomize Seed (⇧⌘R)"), edge: .top)
        }
        .padding(.horizontal, 9)
        .frame(height: 24)
        .background((stageForceDark ? Color.white.opacity(0.06) : theme.well), in: Capsule())
    }

    // MARK: - Integrated Slim Top Status Lip (ONLY Active Download / Missing Weights — Zero Idle Engine Nag!)

    private var integratedStatusLip: AnyView? {
        // 1. Active download for the effective composer model
        let targetID = store.effectiveComposerModelID
        if let dl = store.modelDownloads[targetID] {
            let modelName = store.effectiveComposerModelRecord?.shortName ?? targetID
            return AnyView(
                HStack(spacing: 10) {
                    PicavinciSpinner(size: 12, lineWidth: 1.7, color: stageForceDark ? .white : theme.inkPrimary)
                    Text(store.L("正在拉取 \(modelName)", "Downloading \(modelName)"))
                        .font(.system(size: 11.5, weight: .medium))
                        .foregroundStyle(stageForceDark ? .white : theme.inkPrimary)
                    ProgressTrackBar(
                        fraction: dl.fraction,
                        tint: theme.effectiveAccent(forceDark: stageForceDark),
                        trackColor: stageForceDark ? Color.white.opacity(0.14) : theme.well,
                        height: 4
                    )
                    .frame(maxWidth: 160)
                    Text("\(Int(dl.percent.rounded()))% \(dl.formattedSpeed)")
                        .font(.system(size: 10.5, weight: .medium, design: .monospaced))
                        .foregroundStyle(stageForceDark ? Color(hex: 0x94A3B8) : theme.inkSecondary)
                    Spacer()
                    Button(store.L("取消", "Cancel")) {
                        store.cancelModelDownload(targetID)
                    }
                    .buttonStyle(.plain)
                    .font(.system(size: 11, weight: .medium))
                    .foregroundStyle(theme.crimson)
                    .pointingHandCursor()
                }
                .padding(.horizontal, 14)
                .frame(height: 34)
            )
        }

        // 2. Selected model explicitly missing weights locally
        if let record = store.effectiveComposerModelRecord, !record.downloaded {
            return AnyView(
                HStack(spacing: 10) {
                    Circle().fill(theme.ochre).frame(width: 6.5, height: 6.5)
                    Text(store.L("\(record.shortName) 权重尚未下载到本地", "\(record.shortName) weights not downloaded"))
                        .font(.system(size: 11.5, weight: .medium))
                        .foregroundStyle(stageForceDark ? Color(hex: 0xE2E8F0) : theme.inkPrimary)
                    Spacer()
                    AtelierSecondaryButton(
                        title: store.L("立即下载", "Download"),
                        symbol: "arrow.down.circle",
                        theme: theme,
                        compact: true,
                        forceDark: stageForceDark
                    ) {
                        store.downloadModel(record.id)
                    }
                }
                .padding(.horizontal, 14)
                .frame(height: 34)
            )
        }

        return nil
    }

    private var primaryCTATitle: String {
        switch store.studioMode {
        case .create: return store.isBusyGenerating ? store.L("生成中", "Creating") : store.L("生成", "Generate")
        case .edit: return store.isBusyGenerating ? store.L("重绘中", "Editing") : store.L("局部重绘", "Retouch")
        case .video: return store.isBusyGenerating ? store.L("渲染中", "Rendering") : store.L("生成视频", "Render")
        }
    }

    private var primaryCTASymbol: String {
        switch store.studioMode {
        case .create: return "sparkles"
        case .edit: return "paintbrush.pointed.fill"
        case .video: return "film.fill"
        }
    }

    private func fitRect(aspect: CGFloat, maxW: CGFloat, maxH: CGFloat) -> CGSize {
        let safeW = max(maxW, 120)
        let safeH = max(maxH, 120)
        if safeW / safeH > aspect {
            let h = safeH
            return CGSize(width: h * aspect, height: h)
        } else {
            let w = safeW
            return CGSize(width: w, height: w / aspect)
        }
    }
}

// MARK: - Live Latent-Diffusion Breathing Stage Overlay (Zero Frozen Waiting!)

struct LiveLatentDiffusionOverlay: View {
    @ObservedObject var store: EngineStore
    let theme: InstrumentTheme
    @Environment(\.isSnapshotRendering) private var isSnapshotRendering

    var body: some View {
        ZStack {
            // Respect Light vs Dark Mode Consistently (Zero Jarring Black Veil in Light Mode!)
            (theme.isDark ? Color(hex: 0x090C12, alpha: 0.72) : Color(hex: 0xEEF2F7, alpha: 0.80))

            if isSnapshotRendering {
                staticBreathingField
            } else {
                TimelineView(.animation(minimumInterval: 1.0 / 30.0)) { timeline in
                    let t = timeline.date.timeIntervalSinceReferenceDate
                    let elapsed = store.generationStartedAt.map { max(0, timeline.date.timeIntervalSince($0)) } ?? 0
                    ZStack {
                        animatedMeshField(phase: t)
                        statusCapsule(elapsed: elapsed)
                    }
                }
            }
        }
    }

    @ViewBuilder
    private func animatedMeshField(phase t: Double) -> some View {
        let dx = Float(0.5 + 0.18 * sin(t * 0.9))
        let dy = Float(0.5 + 0.16 * cos(t * 0.7))
        let glowPrimary = theme.isDark ? Color(hex: 0xCBD5E1, alpha: 0.24) : Color(hex: 0x64748B, alpha: 0.16)
        let glowSecondary = theme.isDark ? Color(hex: 0x94A3B8, alpha: 0.18) : Color(hex: 0x94A3B8, alpha: 0.12)
        let baseA = theme.isDark ? Color(hex: 0x0B0F1A) : Color(hex: 0xF1F4F8)
        let baseB = theme.isDark ? Color(hex: 0x111622) : Color(hex: 0xE5EBF2)

        if #available(macOS 15.0, *) {
            MeshGradient(
                width: 3,
                height: 3,
                points: [
                    [0, 0], [0.5, 0], [1, 0],
                    [0, 0.5], [dx, dy], [1, 0.5],
                    [0, 1], [0.5, 1], [1, 1]
                ],
                colors: [
                    baseA, glowPrimary, baseA,
                    glowSecondary, glowPrimary.opacity(1.2), baseB,
                    baseA, glowSecondary, baseA
                ]
            )
            .opacity(theme.isDark ? 0.78 : 0.65)
        } else {
            RadialGradient(
                colors: [glowPrimary, glowSecondary, .clear],
                center: UnitPoint(x: Double(dx), y: Double(dy)),
                startRadius: 12,
                endRadius: 280
            )
        }
    }

    private var staticBreathingField: some View {
        ZStack {
            RadialGradient(
                colors: [theme.inkSecondary.opacity(0.22), .clear],
                center: .center,
                startRadius: 12,
                endRadius: 280
            )
            statusCapsule(elapsed: 12.4)
        }
    }

    private func statusCapsule(elapsed: Double) -> some View {
        let prog = store.serverStatus.progress
        let stageText = prog.stage.isEmpty ? store.L("异构去噪采样 · GPU + ANE", "Heterogeneous Denoising · GPU + ANE") : prog.stage
        let stepText: String = prog.total > 0
            ? "Step \(prog.step) / \(prog.total)"
            : store.L("准备管线", "Preparing")
        let pct = prog.total > 0 ? Double(prog.step) / Double(prog.total) : min(0.92, elapsed / 24.0)

        return VStack(spacing: 12) {
            // Crisp Theme-Matched Spinner (100% High Contrast in Both Light & Dark Mode!)
            PicavinciSpinner(
                size: 22,
                lineWidth: 2.2,
                color: theme.inkPrimary
            )

            Text(stageText)
                .font(.system(size: 13.5, weight: .semibold))
                .foregroundStyle(theme.inkPrimary)

            HStack(spacing: 8) {
                Text(stepText)
                Text("·").opacity(0.45)
                Text(String(format: "%.1fs", elapsed))
                    .contentTransition(.numericText())
            }
            .font(.system(size: 11.5, weight: .medium, design: .monospaced))
            .monospacedDigit()
            .foregroundStyle(theme.inkSecondary)

            ProgressTrackBar(
                fraction: max(0.08, pct),
                tint: theme.accent,
                trackColor: theme.isDark ? Color.white.opacity(0.16) : Color.black.opacity(0.10),
                height: 4.0
            )
            .frame(width: 210)
        }
        .padding(.horizontal, 26)
        .padding(.vertical, 20)
        .picavinciGlass(in: RoundedRectangle(cornerRadius: 20, style: .continuous), theme: theme, elevated: true)
    }
}

// MARK: - Direct Manipulation Canvas Gesture Modifier (Pinch Zoom + Pan + Double-Click Snap)

struct DirectManipulationCanvasModifier: ViewModifier {
    @Binding var zoomScale: CGFloat
    @Binding var gestureZoomFactor: CGFloat
    @Binding var panOffset: CGSize
    @Binding var gesturePanOffset: CGSize
    let isSnapshot: Bool

    @State private var snappedOne: Bool = false

    func body(content: Content) -> some View {
        if isSnapshot {
            content
        } else {
            content
                .gesture(
                    MagnificationGesture()
                        .onChanged { value in
                            let candidate = zoomScale * value
                            if abs(candidate - 1.0) < 0.04 {
                                if !snappedOne {
                                    PicavinciHaptics.alignment()
                                    snappedOne = true
                                }
                            } else {
                                snappedOne = false
                            }
                            gestureZoomFactor = value
                        }
                        .onEnded { value in
                            let target = min(max(zoomScale * value, 0.60), 2.60)
                            withAnimation(DS.Motion.quickSpring) {
                                zoomScale = abs(target - 1.0) < 0.06 ? 1.0 : target
                                gestureZoomFactor = 1.0
                                if zoomScale <= 1.01 {
                                    panOffset = .zero
                                }
                            }
                        }
                )
                .simultaneousGesture(
                    DragGesture(minimumDistance: 6)
                        .onChanged { val in
                            guard zoomScale > 1.03 else { return }
                            gesturePanOffset = val.translation
                        }
                        .onEnded { val in
                            guard zoomScale > 1.03 else { return }
                            panOffset = CGSize(
                                width: panOffset.width + val.translation.width,
                                height: panOffset.height + val.translation.height
                            )
                            gesturePanOffset = .zero
                        }
                )
                .onTapGesture(count: 2) {
                    PicavinciHaptics.alignment()
                    withAnimation(DS.Motion.quickSpring) {
                        if zoomScale > 1.05 {
                            zoomScale = 1.0
                            panOffset = .zero
                        } else {
                            zoomScale = 1.75
                        }
                    }
                }
        }
    }
}

struct SnapshotSafeDraggableFileModifier: ViewModifier {
    @Environment(\.isSnapshotRendering) private var isSnapshotRendering
    let url: URL?

    func body(content: Content) -> some View {
        if isSnapshotRendering {
            content
        } else if let url {
            content.draggable(url)
        } else {
            content
        }
    }
}

// MARK: - Floating Studio Optical Telemetry Inspector HUD (⌘I)

struct StudioInspectorHUD: View {
    @ObservedObject var store: EngineStore
    let item: GalleryItem
    let theme: InstrumentTheme
    var forceDark: Bool = false

    private var darkLook: Bool { forceDark || theme.isDark }

    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            HStack {
                Text(store.L("光学遥测与规格", "Optical Telemetry"))
                    .font(.system(size: 12.5, weight: .semibold))
                    .foregroundStyle(darkLook ? Color(hex: 0xF1F5F9) : theme.inkPrimary)
                Spacer()
                Button {
                    withAnimation(DS.Motion.panelSpring) {
                        store.showInspector = false
                    }
                } label: {
                    PicavinciIcon(symbol: .close, size: 11, strokeWidth: 1.8)
                        .foregroundStyle(darkLook ? Color(hex: 0x94A3B8) : theme.inkTertiary)
                }
                .buttonStyle(.plain)
                .pointingHandCursor()
            }

            VStack(spacing: 7) {
                specRow(store.L("模型", "Model"), item.modelDisplayName)
                specRow(store.L("分辨率", "Resolution"), "\(item.width) × \(item.height)")
                specRow(store.L("随机种子", "Seed"), "#\(item.seed)")
                if item.telemetry.peakMemoryGB > 0 {
                    specRow(store.L("峰值内存", "Peak RAM"), String(format: "%.2f GB", item.telemetry.peakMemoryGB))
                }
                specRow(store.L("异构后端", "Backend"), item.telemetry.backendLabel)
            }

            if item.telemetry.totalSeconds > 0 {
                Rectangle().fill(darkLook ? Color.white.opacity(0.08) : theme.hairline).frame(height: 0.75)

                VStack(alignment: .leading, spacing: 8) {
                    HStack {
                        Text(store.L("阶段耗时", "Stages"))
                            .font(.system(size: 11.5, weight: .medium))
                            .foregroundStyle(darkLook ? Color(hex: 0x94A3B8) : theme.inkSecondary)
                        Spacer()
                        Text(String(format: "%.2fs", item.telemetry.totalSeconds))
                            .font(.system(size: 11.5, weight: .semibold, design: .monospaced))
                            .monospacedDigit()
                            .foregroundStyle(darkLook ? .white : theme.inkPrimary)
                    }

                    let total = max(item.telemetry.totalSeconds, 0.01)
                    let encFrac = item.telemetry.textEncodeSeconds / total
                    let ditFrac = item.telemetry.ditSeconds / total
                    let vaeFrac = item.telemetry.vaeSeconds / total
                    GeometryReader { geo in
                        HStack(spacing: 2) {
                            Capsule().fill(theme.sage).frame(width: max(4, geo.size.width * encFrac))
                            Capsule().fill(theme.accent).frame(width: max(4, geo.size.width * ditFrac))
                            Capsule().fill(theme.ochre).frame(width: max(4, geo.size.width * vaeFrac))
                        }
                    }
                    .frame(height: 6)

                    HStack(spacing: 10) {
                        stageDot(theme.sage, store.L("编码", "Enc"), item.telemetry.textEncodeSeconds)
                        stageDot(theme.accent, store.L("去噪", "DiT"), item.telemetry.ditSeconds)
                        stageDot(theme.ochre, store.L("解码", "VAE"), item.telemetry.vaeSeconds)
                    }
                }
            }

            // Rhythmic Step Cadence Sparkbars (Distinguishes Real Compute vs TaylorSeer Cached Skips!)
            if !item.telemetry.perStepSeconds.isEmpty {
                Rectangle().fill(darkLook ? Color.white.opacity(0.08) : theme.hairline).frame(height: 0.75)

                VStack(alignment: .leading, spacing: 8) {
                    HStack {
                        Text(store.L("去噪步序节律", "Step Cadence"))
                            .font(.system(size: 11.5, weight: .medium))
                            .foregroundStyle(darkLook ? Color(hex: 0x94A3B8) : theme.inkSecondary)
                        Spacer()
                        Text("\(item.telemetry.computedSteps)/\(item.telemetry.totalSteps) " + store.L("实算", "calc"))
                            .font(.system(size: 10.5, weight: .medium, design: .monospaced))
                            .foregroundStyle(theme.neuralCyan)
                    }

                    let steps = item.telemetry.perStepSeconds
                    let maxS = max(steps.max() ?? 1.0, 0.1)
                    HStack(alignment: .bottom, spacing: 5) {
                        ForEach(Array(steps.enumerated()), id: \.offset) { idx, sec in
                            let isCached = sec < 0.05
                            let hFrac = isCached ? 0.18 : max(0.28, sec / maxS)
                            RoundedRectangle(cornerRadius: 3, style: .continuous)
                                .fill(isCached ? theme.neuralCyan.opacity(0.45) : theme.accent)
                                .frame(maxWidth: .infinity)
                                .frame(height: max(6, 40 * CGFloat(hFrac)))
                                .help(isCached ? "Step \(idx + 1): TaylorSeer Cache" : String(format: "Step %d: %.2fs", idx + 1, sec))
                        }
                    }
                    .frame(height: 44, alignment: .bottom)
                }
            }

            if !item.prompt.isEmpty {
                Rectangle().fill(darkLook ? Color.white.opacity(0.08) : theme.hairline).frame(height: 0.75)
                VStack(alignment: .leading, spacing: 6) {
                    HStack {
                        Text(store.L("画面描述", "Prompt"))
                            .font(.system(size: 11, weight: .medium))
                            .foregroundStyle(darkLook ? Color(hex: 0x94A3B8) : theme.inkSecondary)
                        Spacer()
                        Button(store.L("复制", "Copy")) {
                            store.copyText(item.prompt, label: store.L("提示词", "Prompt"))
                        }
                        .buttonStyle(.plain)
                        .font(.system(size: 11, weight: .medium))
                        .foregroundStyle(theme.accent)
                        .pointingHandCursor()
                    }
                    Text(item.prompt)
                        .font(.system(size: 11.5))
                        .foregroundStyle(darkLook ? Color(hex: 0xCBD5E1) : theme.inkPrimary)
                        .lineLimit(5)
                        .textSelection(.enabled)
                }
            }
        }
        .padding(16)
        .frame(width: 262)
        .picavinciGlass(in: RoundedRectangle(cornerRadius: 20, style: .continuous), theme: theme, elevated: true, forceDark: forceDark)
    }

    private func specRow(_ label: String, _ value: String) -> some View {
        HStack {
            Text(label)
                .font(.system(size: 11.5))
                .foregroundStyle(darkLook ? Color(hex: 0x94A3B8) : theme.inkSecondary)
            Spacer()
            Text(value)
                .font(.system(size: 11.5, weight: .medium, design: .monospaced))
                .monospacedDigit()
                .foregroundStyle(darkLook ? Color(hex: 0xF1F5F9) : theme.inkPrimary)
                .lineLimit(1)
        }
    }

    private func stageDot(_ color: Color, _ label: String, _ sec: Double) -> some View {
        HStack(spacing: 4) {
            Circle().fill(color).frame(width: 5.5, height: 5.5)
            Text(label)
                .font(.system(size: 10))
                .foregroundStyle(darkLook ? Color(hex: 0x94A3B8) : theme.inkTertiary)
            Text(String(format: "%.1fs", sec))
                .font(.system(size: 10, weight: .medium, design: .monospaced))
                .monospacedDigit()
                .foregroundStyle(darkLook ? Color(hex: 0xE2E8F0) : theme.inkPrimary)
        }
    }
}
