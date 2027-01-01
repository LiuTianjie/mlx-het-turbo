import AppKit
import SwiftUI

// MARK: - Root Main Window (Full-Bleed Zero-Sidebar Shell + Floating Navigation Island + Root Lightbox)

struct MainWindowView: View {
    @ObservedObject var store: EngineStore
    @Environment(\.colorScheme) private var colorScheme

    private var theme: InstrumentTheme {
        InstrumentTheme(colorScheme: colorScheme, accent: store.accentTheme)
    }

    private var topBarForceDark: Bool {
        theme.isDark
    }

    var body: some View {
        ZStack {
            // Consistent Unified Appearance Backdrop (Light Stays Light, Dark Stays Dark!)
            (store.selectedWorkspace == .canvas ? theme.boardDesk : theme.canvas)
                .ignoresSafeArea()

            // Main Full-Bleed Plane (Allows Gallery Masonry to Scroll Under Floating Top Bar!)
            ZStack(alignment: .top) {
                WorkspaceHostView(store: store, theme: theme)
                    .frame(maxWidth: .infinity, maxHeight: .infinity)

                TopNavigationIslandBar(
                    store: store,
                    theme: theme,
                    forceDark: topBarForceDark,
                    trafficLightsInset: 88
                )
                .frame(height: DS.topBarHeight)
                .zIndex(20)
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity)
            .ignoresSafeArea(.container, edges: .top)

            // Floating Silicon & Engine Live Glance Popover (Top-Right Beneath Pulse Pill)
            if store.showGlancePopover {
                ZStack(alignment: .topTrailing) {
                    Color.clear
                        .contentShape(Rectangle())
                        .onTapGesture {
                            withAnimation(DS.Motion.quickSpring) {
                                store.showGlancePopover = false
                            }
                        }

                    SiliconEngineGlancePopover(store: store, theme: theme)
                        .padding(.top, 58)
                        .padding(.trailing, 18)
                        .transition(.opacity.combined(with: .scale(scale: 0.95, anchor: .topTrailing)))
                }
                .zIndex(45)
            }

            // Root-Level Full-Window Lightbox (Consistent Light/Dark Theme + Silky Spring Reveal!)
            if let lbItem = store.lightboxItem {
                RootGalleryLightboxOverlay(store: store, item: lbItem, theme: theme)
                    .zIndex(60)
                    .transition(.opacity)
            }

            // Centered Translucent Preferences Sheet (Zero Bottom Overflow!)
            if store.showPreferences {
                CenteredSettingsModalOverlay(store: store, theme: theme)
                    .zIndex(70)
            }

        }
        .overlay(alignment: .top) {
            // Non-Intrusive Top-Center Floating Glass Toast (Zero Overlap with Bottom Composer CTA)
            if let message = store.noticeMessage {
                CornerToastView(
                    message: message,
                    isError: store.noticeIsError,
                    theme: theme,
                    onDismiss: { store.dismissNotice() }
                )
                .padding(.top, DS.topBarHeight + 4)
            }
        }
        .animation(DS.Motion.quickSpring, value: store.noticeMessage)
        .frame(minWidth: DS.minWindowWidth, minHeight: DS.minWindowHeight)
        .background(
            WindowBoundsEnforcer(
                minContentSize: CGSize(width: DS.minWindowWidth, height: DS.minWindowHeight)
            )
        )
        .preferredColorScheme(store.preferredColorScheme)
    }
}

// MARK: - Snapshot Window Frame (--export-previews Retina Renderer, Zero Sidebar Wall!)

struct SnapshotWindowFrame: View {
    @ObservedObject var store: EngineStore
    let colorScheme: ColorScheme
    let size: CGSize

    private var theme: InstrumentTheme {
        InstrumentTheme(colorScheme: colorScheme, accent: store.accentTheme)
    }

    private var topBarForceDark: Bool {
        theme.isDark
    }

    var body: some View {
        ZStack {
            theme.canvas

            ZStack(alignment: .top) {
                WorkspaceHostView(store: store, theme: theme)
                    .frame(width: size.width, height: size.height, alignment: .topLeading)
                    .clipped()

                ZStack(alignment: .leading) {
                    // Authentic macOS Traffic Lights Aligned Optically with Unified Floating Navigation Island
                    HStack(spacing: 8) {
                        Circle().fill(Color(hex: 0xFF5F57)).frame(width: 12, height: 12)
                            .overlay(Circle().strokeBorder(.black.opacity(0.14), lineWidth: 0.5))
                        Circle().fill(Color(hex: 0xFEBC2E)).frame(width: 12, height: 12)
                            .overlay(Circle().strokeBorder(.black.opacity(0.14), lineWidth: 0.5))
                        Circle().fill(Color(hex: 0x28C840)).frame(width: 12, height: 12)
                            .overlay(Circle().strokeBorder(.black.opacity(0.14), lineWidth: 0.5))
                        Spacer()
                    }
                    .padding(.leading, 22)

                    TopNavigationIslandBar(
                        store: store,
                        theme: theme,
                        forceDark: topBarForceDark,
                        trafficLightsInset: 88
                    )
                }
                .frame(height: DS.topBarHeight)
            }

            if let lbItem = store.lightboxItem {
                RootGalleryLightboxOverlay(store: store, item: lbItem, theme: theme)
            }

            if store.showPreferences {
                CenteredSettingsModalOverlay(store: store, theme: theme)
            }
        }
        .frame(width: size.width, height: size.height)
        .clipShape(RoundedRectangle(cornerRadius: 18, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: 18, style: .continuous)
                .strokeBorder(theme.hairlineStrong, lineWidth: 1)
        )
        .environment(\.colorScheme, colorScheme)
        .environment(\.isSnapshotRendering, true)
    }
}

// MARK: - Top Unified Floating Navigation Island Bar (Zero Divider Line, Zero Sidebar Wall!)

struct TopNavigationIslandBar: View {
    @ObservedObject var store: EngineStore
    let theme: InstrumentTheme
    var forceDark: Bool = false
    var trafficLightsInset: CGFloat = 88

    @Environment(\.isSnapshotRendering) private var isSnapshotRendering
    private var darkLook: Bool { forceDark || theme.isDark }

    var body: some View {
        ZStack {
            // Dedicated Window Drag Region ONLY Behind Empty Topbar Space (Never Blocks Canvas Drag!)
            if !isSnapshotRendering {
                WindowTitlebarDragArea()
            }

            // Left: Official Picavinci Portrait Emblem + Ysabeau SC Small-Caps Wordmark
            HStack(spacing: 8) {
                Button {
                    withAnimation(DS.Motion.tabSpring) {
                        store.selectedWorkspace = .studio
                    }
                } label: {
                    HStack(spacing: 7) {
                        PicavinciPrismMarkView(theme: theme, size: 24, forceDarkPlate: darkLook)
                        PicavinciWordmarkView(theme: theme, size: 20, forceDark: darkLook)
                    }
                }
                .buttonStyle(.plain)
                .pointingHandCursor()

                Spacer()
            }
            .padding(.leading, trafficLightsInset)

            // Center: Floating Liquid Glass Navigation Island
            SlidingSegmentedControl(
                items: [
                    .init(value: WorkspaceSection.canvas, title: WorkspaceSection.canvas.title(in: store.language)),
                    .init(value: WorkspaceSection.studio, title: WorkspaceSection.studio.title(in: store.language)),
                    .init(
                        value: WorkspaceSection.gallery,
                        title: WorkspaceSection.gallery.title(in: store.language),
                        badgeCount: store.galleryItems.count
                    ),
                    .init(value: WorkspaceSection.silicon, title: WorkspaceSection.silicon.title(in: store.language)),
                    .init(
                        value: WorkspaceSection.runtime,
                        title: WorkspaceSection.runtime.title(in: store.language),
                        dotColor: store.modelDownloads.isEmpty ? nil : theme.accent
                    )
                ],
                selection: Binding(
                    get: { store.selectedWorkspace },
                    set: { newWS in
                        withAnimation(DS.Motion.tabSpring) {
                            store.selectedWorkspace = newWS
                            store.showGlancePopover = false
                        }
                    }
                ),
                theme: theme,
                itemPaddingH: 10,
                height: 28,
                forceDark: darkLook,
                glassContainer: store.selectedWorkspace != .canvas,
                trackColor: theme.boardInk.opacity(0.055)
            )

            // Right: Quiet Engine Start Pill (When Offline) + Live Memory Glance Pill + Theme + Settings
            HStack(spacing: 8) {
                Spacer()

                // Sparkle Update Ready Pill (only if available)
                if case .available(let ver, _, _) = store.updateStatus {
                    Button {
                        store.installUpdateInApp()
                    } label: {
                        HStack(spacing: 5) {
                            PicavinciIcon(symbol: .update, size: 12.5, strokeWidth: 1.7)
                            Text("v\(ver)")
                                .font(.system(size: 10.5, weight: .semibold, design: .monospaced))
                        }
                        .foregroundStyle(darkLook ? Color(hex: 0xF1F5F9) : theme.inkPrimary)
                        .padding(.horizontal, 10)
                        .frame(height: 30)
                        .picavinciGlass(in: Capsule(), theme: theme, interactive: true, forceDark: darkLook)
                    }
                    .buttonStyle(TactilePressButtonStyle())
                    .pointingHandCursor()
                }

                // On the canvas the prompt editor owns setup and engine launch.
                if store.selectedWorkspace != .canvas {
                    // Live Engine Start / Setup / Model Loading Pill Right Beside Memory Pill!
                    if store.needsRuntimeBootstrap {
                        Button {
                            PicavinciHaptics.generic()
                            store.bootstrapLocalRuntime()
                        } label: {
                            HStack(spacing: 6) {
                                if store.isBootstrappingRuntime {
                                    PicavinciSpinner(size: 11.5, lineWidth: 1.7, color: darkLook ? .white : theme.inkPrimary)
                                } else {
                                    PicavinciIcon(symbol: .sparkles, size: 11.5)
                                }
                                Text(store.isBootstrappingRuntime ? store.L("初始化中", "Setup...") : store.L("初始化环境", "Setup"))
                                    .font(.system(size: 11, weight: .medium))
                            }
                            .foregroundStyle(darkLook ? Color(hex: 0xF1F5F9) : theme.inkPrimary)
                            .padding(.horizontal, 10)
                            .frame(height: 30)
                            .picavinciGlass(in: Capsule(), theme: theme, interactive: true, forceDark: darkLook)
                        }
                        .buttonStyle(TactilePressButtonStyle())
                        .disabled(store.isBootstrappingRuntime)
                        .pointingHandCursor(!store.isBootstrappingRuntime)
                        .transition(.opacity.combined(with: .scale(scale: 0.92)))
                    } else if let loadingID = store.loadingModelID {
                        let loadingShort = store.models.first(where: { $0.id == loadingID })?.shortName ?? loadingID
                        HStack(spacing: 6) {
                            PicavinciSpinner(size: 11.5, lineWidth: 1.7, color: darkLook ? .white : theme.inkPrimary)
                            Text(store.L("加载 \(loadingShort)…", "Loading \(loadingShort)…"))
                                .font(.system(size: 11, weight: .medium))
                                .lineLimit(1)
                        }
                        .foregroundStyle(darkLook ? Color(hex: 0xF1F5F9) : theme.inkPrimary)
                        .padding(.horizontal, 10)
                        .frame(height: 30)
                        .picavinciGlass(in: Capsule(), theme: theme, forceDark: darkLook)
                        .transition(.opacity.combined(with: .scale(scale: 0.92)))
                    } else if !store.isServerOnline {
                        Button {
                            PicavinciHaptics.generic()
                            store.startServer()
                        } label: {
                            HStack(spacing: 6) {
                                if store.isStartingServer {
                                    PicavinciSpinner(size: 11.5, lineWidth: 1.7, color: darkLook ? .white : theme.inkPrimary)
                                } else {
                                    PicavinciIcon(symbol: .bolt, size: 11)
                                        .foregroundStyle(theme.ochre)
                                }
                                Text(store.isStartingServer ? store.L("启动中…", "Starting…") : store.L("启动引擎", "Start Engine"))
                                    .font(.system(size: 11, weight: .medium))
                            }
                            .foregroundStyle(darkLook ? Color(hex: 0xF1F5F9) : theme.inkPrimary)
                            .padding(.horizontal, 10)
                            .frame(height: 30)
                            .picavinciGlass(in: Capsule(), theme: theme, interactive: true, forceDark: darkLook)
                        }
                        .buttonStyle(TactilePressButtonStyle())
                        .disabled(store.isStartingServer)
                        .pointingHandCursor(!store.isStartingServer)
                        .help(store.L("启动本地 Apple Silicon 推理引擎", "Start local Apple Silicon inference engine"))
                        .transition(.opacity.combined(with: .scale(scale: 0.92)))
                    }
                }

                // Live Loaded Model + Memory Glance Pill (Always Shows Which Model Is Loaded!)
                Button {
                    PicavinciHaptics.generic()
                    withAnimation(DS.Motion.quickSpring) {
                        store.showGlancePopover.toggle()
                    }
                } label: {
                    HStack(spacing: 6.5) {
                        Circle()
                            .fill(store.isServerOnline ? (store.serverStatus.activeModel != nil ? theme.sage : theme.ochre) : Color(hex: 0x64748B))
                            .frame(width: 6.5, height: 6.5)
                            .shadow(color: (store.isServerOnline && store.serverStatus.activeModel != nil) ? theme.sage.opacity(0.65) : .clear, radius: 4)

                        if store.isServerOnline, let activeModelID = store.serverStatus.activeModel {
                            let activeShort: String = {
                                switch activeModelID {
                                case "qwen-image-2.1-turbo": return "Qwen-2.1"
                                case "z-image-turbo": return "Z-Image"
                                case "minimax-h3-turbo": return "MiniMax-H3"
                                case "flux1-schnell-turbo": return "FLUX.1"
                                default: return activeModelID
                                }
                            }()
                            Text(activeShort)
                                .font(.system(size: 11, weight: .semibold))
                                .foregroundStyle(darkLook ? Color(hex: 0xF1F5F9) : theme.inkPrimary)
                            Text("·")
                                .font(.system(size: 10))
                                .foregroundStyle(theme.inkTertiary)
                        }

                        Text(String(format: "%.1f GB", store.memory.usedGB))
                            .font(.system(size: 11, weight: .semibold, design: .monospaced))
                            .monospacedDigit()
                            .contentTransition(.numericText())
                            .foregroundStyle(darkLook ? Color(hex: 0xCBD5E1) : theme.inkSecondary)
                    }
                    .padding(.horizontal, 11)
                    .frame(height: 30)
                    .picavinciGlass(in: Capsule(), theme: theme, elevated: store.showGlancePopover, interactive: true, forceDark: darkLook)
                }
                .buttonStyle(TactilePressButtonStyle())
                .pointingHandCursor()
                .help(store.L("查看当前已加载模型、内存水位并一键切换/卸载", "Inspect loaded model, memory, and load/unload models"))

                // Quick Appearance Toggle Orb
                PicavinciGlassOrbButton(
                    symbol: theme.isDark ? "sun.max" : "moon",
                    tooltip: theme.isDark ? store.L("切换浅色外观", "Switch to Light") : store.L("切换深色外观", "Switch to Dark"),
                    theme: theme,
                    forceDark: darkLook,
                    size: 30,
                    tooltipEdge: .bottom
                ) {
                    PicavinciHaptics.generic()
                    withAnimation(DS.Motion.quickSpring) {
                        store.appearance = theme.isDark ? .light : .dark
                    }
                }

                // Preferences Trigger Orb (⌘,)
                PicavinciGlassOrbButton(
                    symbol: "slider.horizontal.3",
                    tooltip: store.L("偏好设置 (⌘,)", "Preferences (⌘,)"),
                    theme: theme,
                    isActive: store.showPreferences,
                    forceDark: darkLook,
                    size: 30,
                    tooltipEdge: .leading
                ) {
                    withAnimation(DS.Motion.quickSpring) {
                        store.showGlancePopover = false
                        store.showPreferences.toggle()
                    }
                }
            }
            .padding(.trailing, 20)
            .animation(DS.Motion.quickSpring, value: store.isServerOnline)
        }
    }
}

// MARK: - Live Silicon & Engine Quick Glance Popover (iStat / Photomator HUD Style)

struct SiliconEngineGlancePopover: View {
    @ObservedObject var store: EngineStore
    let theme: InstrumentTheme

    private var shortActiveModel: String {
        guard let active = store.serverStatus.activeModel else {
            return store.L("按需加载（未占用显存）", "On-Demand (Zero RAM)")
        }
        switch active {
        case "minimax-h3-turbo": return "MiniMax-H3"
        case "qwen-image-2.1-turbo": return "Qwen-Image-2.1"
        case "z-image-turbo": return "Z-Image-Turbo"
        case "flux1-schnell-turbo": return "FLUX.1-schnell"
        default: return active
        }
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            // Engine Status + Instant Power Toggle
            HStack {
                HStack(spacing: 7) {
                    Circle()
                        .fill(store.isServerOnline ? theme.sage : (store.isStartingServer ? theme.ochre : theme.inkTertiary))
                        .frame(width: 8, height: 8)
                    Text(store.engineStateLabel)
                        .font(.system(size: 13, weight: .semibold))
                        .foregroundStyle(theme.inkPrimary)
                }

                Spacer()

                if store.isServerOnline {
                    AtelierSecondaryButton(
                        title: store.L("停止", "Stop"),
                        theme: theme,
                        isDestructive: true,
                        disabled: store.isStoppingServer,
                        compact: true
                    ) {
                        store.stopServer()
                    }
                } else {
                    AtelierPrimaryButton(
                        title: store.isStartingServer ? store.L("启动中", "Starting") : store.L("启动", "Start"),
                        symbol: "bolt.fill",
                        theme: theme,
                        isBusy: store.isStartingServer,
                        height: 26
                    ) {
                        store.startServer()
                    }
                }
            }

            // Reconciled Memory Gauge
            VStack(alignment: .leading, spacing: 6) {
                HStack {
                    Text(store.effectiveChip.deviceName)
                        .font(.system(size: 11.5, weight: .medium))
                        .foregroundStyle(theme.inkSecondary)
                    Spacer()
                    Text(String(format: "%.2f / %.0f GB", store.memory.usedGB, max(store.memory.totalGB, store.effectiveChip.memoryGB)))
                        .font(.system(size: 11.5, weight: .semibold, design: .monospaced))
                        .monospacedDigit()
                        .foregroundStyle(theme.inkPrimary)
                }
                SegmentedMemoryTrack(memory: store.memory, theme: theme, height: 5.5)
            }

            Rectangle().fill(theme.hairline).frame(height: 0.75)

            // Downloaded Models Quick Load / Active Status Switcher (Crystal Clear Loaded State!)
            let readyModels = store.models.filter(\.downloaded)
            VStack(alignment: .leading, spacing: 8) {
                HStack {
                    Text(store.L("模型常驻状态", "Loaded Model"))
                        .font(.system(size: 11, weight: .semibold))
                        .foregroundStyle(theme.inkSecondary)
                    Spacer()
                    if store.serverStatus.activeModel != nil && store.loadingModelID == nil {
                        Button(store.L("释放显存", "Unload")) {
                            store.unloadModel()
                        }
                        .buttonStyle(.plain)
                        .font(.system(size: 11, weight: .medium))
                        .foregroundStyle(theme.inkSecondary)
                        .pointingHandCursor()
                    }
                }

                if readyModels.isEmpty {
                    Text(store.L("尚无本地模型，前往「引擎」下载", "No local weights yet — download in Engine"))
                        .font(.system(size: 11))
                        .foregroundStyle(theme.inkTertiary)
                } else {
                    VStack(spacing: 6) {
                        ForEach(readyModels) { model in
                            let isLoaded = (store.serverStatus.activeModel == model.id)
                            let isLoadingThis = (store.loadingModelID == model.id)
                            HStack(spacing: 8) {
                                Circle()
                                    .fill(isLoaded ? theme.sage : (isLoadingThis ? theme.ochre : theme.inkTertiary.opacity(0.45)))
                                    .frame(width: 6, height: 6)
                                Text(model.shortName)
                                    .font(.system(size: 12, weight: isLoaded ? .semibold : .medium))
                                    .foregroundStyle(theme.inkPrimary)
                                    .lineLimit(1)
                                Spacer()
                                if isLoadingThis {
                                    HStack(spacing: 5) {
                                        PicavinciSpinner(size: 10.5, lineWidth: 1.6, color: theme.inkPrimary)
                                        Text(store.L("加载中…", "Loading…"))
                                            .font(.system(size: 10.5, weight: .medium))
                                            .foregroundStyle(theme.inkSecondary)
                                    }
                                } else if isLoaded {
                                    HStack(spacing: 4) {
                                        PicavinciIcon(symbol: .check, size: 10.5, strokeWidth: 2.0)
                                        Text(store.L("已加载", "Loaded"))
                                            .font(.system(size: 10.5, weight: .semibold))
                                    }
                                    .foregroundStyle(theme.sage)
                                    .padding(.horizontal, 8)
                                    .padding(.vertical, 3)
                                    .background(theme.sage.opacity(0.14), in: Capsule())
                                } else {
                                    AtelierSecondaryButton(
                                        title: store.L("加载", "Load"),
                                        theme: theme,
                                        disabled: store.isMutatingModel,
                                        compact: true
                                    ) {
                                        store.loadModelAndAlignMode(model.id)
                                    }
                                }
                            }
                            .padding(.horizontal, 9)
                            .padding(.vertical, 6)
                            .background(
                                RoundedRectangle(cornerRadius: 10, style: .continuous)
                                    .fill(isLoaded ? theme.hoverFill : .clear)
                            )
                        }
                    }
                }
            }

            Rectangle().fill(theme.hairline).frame(height: 0.75)

            HStack {
                Text(shortActiveModel)
                    .font(.system(size: 10.5, design: .monospaced))
                    .foregroundStyle(theme.inkTertiary)
                    .lineLimit(1)
                Spacer()
                Button(store.L("算力详情 →", "Silicon →")) {
                    withAnimation(DS.Motion.tabSpring) {
                        store.showGlancePopover = false
                        store.selectedWorkspace = .silicon
                    }
                }
                .buttonStyle(.plain)
                .font(.system(size: 11.5, weight: .semibold))
                .foregroundStyle(theme.inkPrimary)
                .pointingHandCursor()
            }
        }
        .padding(16)
        .frame(width: 304)
        .picavinciGlass(in: RoundedRectangle(cornerRadius: 18, style: .continuous), theme: theme, elevated: true)
    }
}

// MARK: - Workspace Router with Silky Choreography

struct WorkspaceHostView: View {
    @ObservedObject var store: EngineStore
    let theme: InstrumentTheme

    var body: some View {
        ZStack {
            switch store.selectedWorkspace {
            case .canvas:
                DesignCanvasView(store: store, board: store.designBoard, theme: theme)
                    .padding(.top, DS.topBarHeight)
                    .transition(workspaceTransition)
            case .studio:
                StudioView(store: store, theme: theme)
                    .padding(.top, DS.topBarHeight)
                    .transition(workspaceTransition)
            case .gallery:
                // Full-bleed under top navigation bar for Apple Photos progressive frosted-glass scroll-under!
                GalleryView(store: store, theme: theme)
                    .transition(workspaceTransition)
            case .silicon:
                SiliconView(store: store, theme: theme)
                    .padding(.top, DS.topBarHeight)
                    .transition(workspaceTransition)
            case .runtime:
                RuntimeView(store: store, theme: theme)
                    .padding(.top, DS.topBarHeight)
                    .transition(workspaceTransition)
            }
        }
        .animation(DS.Motion.tabSpring, value: store.selectedWorkspace)
    }

    private var workspaceTransition: AnyTransition {
        .asymmetric(
            insertion: .opacity.combined(with: .offset(y: 6)),
            removal: .opacity
        )
    }
}

// MARK: - Non-Intrusive Top-Center Floating Glass Toast

struct CornerToastView: View {
    let message: String
    let isError: Bool
    let theme: InstrumentTheme
    let onDismiss: () -> Void

    var body: some View {
        HStack(spacing: 9) {
            Circle()
                .fill(isError ? theme.crimson : theme.sage)
                .frame(width: 7, height: 7)

            Text(message)
                .font(.system(size: 12, weight: .medium))
                .foregroundStyle(theme.inkPrimary)
                .lineLimit(2)
                .truncationMode(.tail)
                .fixedSize(horizontal: false, vertical: true)

            Button(action: onDismiss) {
                PicavinciIcon(symbol: .close, size: 10.5, strokeWidth: 1.9)
                    .foregroundStyle(theme.inkTertiary)
                    .frame(width: 18, height: 18)
                    .contentShape(Circle())
            }
            .buttonStyle(.plain)
            .pointingHandCursor()
        }
        .padding(.leading, 13)
        .padding(.trailing, 8)
        .padding(.vertical, 8)
        .picavinciGlass(in: RoundedRectangle(cornerRadius: 18, style: .continuous), theme: theme, elevated: true)
        .frame(maxWidth: 460)
        .padding(.horizontal, 20)
        .transition(
            .asymmetric(
                insertion: .move(edge: .top).combined(with: .opacity).combined(with: .scale(scale: 0.96)),
                removal: .opacity.combined(with: .scale(scale: 0.96))
            )
        )
    }
}
