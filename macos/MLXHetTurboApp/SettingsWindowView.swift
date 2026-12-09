import AppKit
import SwiftUI

// MARK: - Native macOS System Settings Tabs

enum SettingsTab: String, CaseIterable, Identifiable {
    case general
    case models
    case developer
    case updates

    var id: String { rawValue }

    var symbol: PicavinciSymbol {
        switch self {
        case .general: return .preferences
        case .models: return .finder
        case .developer: return .code
        case .updates: return .refresh
        }
    }

    func title(in lang: AppLanguage) -> String {
        switch self {
        case .general: return lang.tr("通用", "General")
        case .models: return lang.tr("模型路径", "Models")
        case .developer: return lang.tr("开发者", "Developer")
        case .updates: return lang.tr("软件更新", "Updates")
        }
    }
}

// MARK: - Authentic Native macOS Settings Scene (⌘,)

struct NativeMacSettingsSceneView: View {
    @ObservedObject var store: EngineStore
    @Environment(\.colorScheme) private var colorScheme

    private var theme: InstrumentTheme {
        InstrumentTheme(colorScheme: colorScheme, accent: store.accentTheme)
    }

    var body: some View {
        PicavinciSettingsContentView(store: store, theme: theme, onClose: nil)
            .frame(width: 560, height: 324)
            .preferredColorScheme(store.preferredColorScheme)
    }
}

// MARK: - Centered Native 2-Pane macOS Settings Sheet Overlay

struct CenteredSettingsModalOverlay: View {
    @ObservedObject var store: EngineStore
    let theme: InstrumentTheme

    @Environment(\.isSnapshotRendering) private var isSnapshotRendering
    @State private var isPresented: Bool = false

    private func dismissSmoothly() {
        if isSnapshotRendering {
            store.showPreferences = false
            return
        }
        withAnimation(.spring(response: 0.22, dampingFraction: 0.90)) {
            isPresented = false
        }
        Task { @MainActor in
            try? await Task.sleep(for: .milliseconds(180))
            store.showPreferences = false
        }
    }

    var body: some View {
        let show = isSnapshotRendering || isPresented

        ZStack {
            (theme.isDark ? Color.black.opacity(0.56) : Color(hex: 0x0F172A, alpha: 0.24))
                .ignoresSafeArea()
                .opacity(show ? 1.0 : 0.0)
                .onTapGesture {
                    dismissSmoothly()
                }

            PicavinciSettingsContentView(store: store, theme: theme) {
                dismissSmoothly()
            }
            .frame(width: 568, height: 328)
            .clipShape(RoundedRectangle(cornerRadius: 20, style: .continuous))
            .overlay(
                RoundedRectangle(cornerRadius: 20, style: .continuous)
                    .strokeBorder(
                        theme.isDark ? Color.white.opacity(0.14) : Color.black.opacity(0.09),
                        lineWidth: 0.85
                    )
            )
            .shadow(
                color: .black.opacity(theme.isDark ? 0.56 : 0.18),
                radius: 42,
                y: 18
            )
            .scaleEffect(show ? 1.0 : 0.94)
            .opacity(show ? 1.0 : 0.0)
        }
        .onAppear {
            if !isSnapshotRendering {
                withAnimation(.spring(response: 0.28, dampingFraction: 0.86)) {
                    isPresented = true
                }
            }
        }
        .onKeyPress(.escape) {
            dismissSmoothly()
            return .handled
        }
    }
}

// MARK: - 2-Pane Apple System Settings Content View (Zero Theme-Color Gimmicks, Zero Done Footer)

struct PicavinciSettingsContentView: View {
    @ObservedObject var store: EngineStore
    let theme: InstrumentTheme
    let onClose: (() -> Void)?

    @State private var activeTab: SettingsTab = .general
    @Namespace private var sidebarNamespace

    private var sidebarBackground: Color {
        theme.isDark ? Color(hex: 0x11141C) : Color(hex: 0xF3F5F8)
    }

    private var detailBackground: Color {
        theme.isDark ? Color(hex: 0x161A24) : Color(hex: 0xFFFFFF)
    }

    private var groupSurface: Color {
        theme.isDark ? Color.white.opacity(0.045) : Color(hex: 0xF5F7FA)
    }

    var body: some View {
        HStack(spacing: 0) {
            // Left Sidebar Navigation (Authentic macOS System Settings Rail)
            VStack(alignment: .leading, spacing: 0) {
                // Brand Identity Header
                HStack(spacing: 9) {
                    PicavinciPrismMarkView(theme: theme, size: 26)
                    VStack(alignment: .leading, spacing: 1) {
                        PicavinciWordmarkView(theme: theme, size: 17)
                        Text("v\(store.currentAppVersion)")
                            .font(.system(size: 10, design: .monospaced))
                            .foregroundStyle(theme.inkTertiary)
                    }
                }
                .padding(.horizontal, 14)
                .padding(.top, 18)
                .padding(.bottom, 16)

                // Sidebar Tabs
                VStack(spacing: 3) {
                    ForEach(SettingsTab.allCases) { tab in
                        let selected = (activeTab == tab)
                        Button {
                            withAnimation(DS.Motion.quickSpring) {
                                activeTab = tab
                            }
                            PicavinciHaptics.generic()
                        } label: {
                            HStack(spacing: 9) {
                                PicavinciIcon(
                                    symbol: tab.symbol,
                                    size: 14.5,
                                    strokeWidth: selected ? 1.8 : 1.55
                                )
                                .foregroundStyle(selected ? theme.inkPrimary : theme.inkSecondary)

                                Text(tab.title(in: store.language))
                                    .font(.system(size: 12.5, weight: selected ? .semibold : .medium))
                                    .foregroundStyle(selected ? theme.inkPrimary : theme.inkSecondary)
                                    .lineLimit(1)

                                Spacer()
                            }
                            .padding(.horizontal, 10)
                            .frame(height: 32)
                            .contentShape(RoundedRectangle(cornerRadius: 9, style: .continuous))
                            .background {
                                if selected {
                                    RoundedRectangle(cornerRadius: 9, style: .continuous)
                                        .fill(theme.isDark ? Color.white.opacity(0.11) : Color.black.opacity(0.075))
                                        .matchedGeometryEffect(id: "SettingsSidebarItem", in: sidebarNamespace)
                                }
                            }
                        }
                        .buttonStyle(.plain)
                        .pointingHandCursor()
                    }
                }
                .padding(.horizontal, 10)

                Spacer()

                Text("Apple Silicon Native")
                    .font(.system(size: 10, design: .monospaced))
                    .foregroundStyle(theme.inkTertiary.opacity(0.75))
                    .padding(.horizontal, 16)
                    .padding(.bottom, 16)
            }
            .frame(width: 164, height: 328)
            .background(sidebarBackground)

            // Subtle Whisper-Thin Tonal Edge (Zero Harsh Dark Line!)
            Rectangle()
                .fill(theme.isDark ? Color.white.opacity(0.04) : Color.black.opacity(0.035))
                .frame(width: 0.5, height: 328)

            // Right Clean Detail Pane (Strictly Locked Geometry — Never Shifts When Switching Tabs!)
            VStack(alignment: .leading, spacing: 0) {
                // Header: Section Title + Quiet Circular Close Orb
                HStack {
                    Text(activeTab.title(in: store.language))
                        .font(.system(size: 16, weight: .semibold))
                        .foregroundStyle(theme.inkPrimary)

                    Spacer()

                    if let onClose {
                        Button(action: onClose) {
                            PicavinciIcon(symbol: .close, size: 11, strokeWidth: 1.9)
                                .foregroundStyle(theme.inkSecondary)
                                .frame(width: 24, height: 24)
                                .background(theme.hoverFill, in: Circle())
                                .contentShape(Circle())
                        }
                        .buttonStyle(TactilePressButtonStyle(pressedScale: 0.92))
                        .pointingHandCursor()
                    }
                }
                .padding(.horizontal, 22)
                .padding(.top, 18)
                .padding(.bottom, 16)

                // Active Section Content
                Group {
                    switch activeTab {
                    case .general:
                        generalSettingsTab
                    case .models:
                        modelsSettingsTab
                    case .developer:
                        developerSettingsTab
                    case .updates:
                        updatesSettingsTab
                    }
                }
                .padding(.horizontal, 22)
                .padding(.bottom, 22)

                Spacer(minLength: 0)
            }
            .frame(width: 403.5, height: 328, alignment: .topLeading)
            .clipped()
            .background(detailBackground)
        }
        .frame(width: 568, height: 328)
        .fixedSize()
    }

    // MARK: - General Tab (Visual macOS Appearance Thumbnails + Language — Zero Theme Color Picker!)

    private var generalSettingsTab: some View {
        VStack(alignment: .leading, spacing: 18) {
            // Visual Appearance Cards (Authentic macOS System Settings Look)
            VStack(alignment: .leading, spacing: 10) {
                Text(store.L("外观模式", "Appearance"))
                    .font(.system(size: 12, weight: .medium))
                    .foregroundStyle(theme.inkSecondary)

                HStack(spacing: 12) {
                    appearancePreviewCard(
                        preference: .dark,
                        title: store.L("深色", "Dark")
                    )
                    appearancePreviewCard(
                        preference: .light,
                        title: store.L("浅色", "Light")
                    )
                    appearancePreviewCard(
                        preference: .system,
                        title: store.L("跟随系统", "Auto")
                    )
                }
            }

            // Grouped Inset Language Row
            HStack(spacing: 12) {
                VStack(alignment: .leading, spacing: 2) {
                    Text(store.L("界面语言", "Language"))
                        .font(.system(size: 13, weight: .medium))
                        .foregroundStyle(theme.inkPrimary)
                    Text(store.L("即时切换中英文文案", "Switch interface language immediately"))
                        .font(.system(size: 11))
                        .foregroundStyle(theme.inkTertiary)
                }

                Spacer()

                SlidingSegmentedControl(
                    items: AppLanguage.allCases.map { .init(value: $0, title: $0.displayName) },
                    selection: $store.language,
                    theme: theme,
                    itemPaddingH: 11,
                    height: 26
                )
            }
            .padding(.horizontal, 14)
            .padding(.vertical, 12)
            .background(groupSurface, in: RoundedRectangle(cornerRadius: 12, style: .continuous))
            .overlay(
                RoundedRectangle(cornerRadius: 12, style: .continuous)
                    .strokeBorder(theme.hairline, lineWidth: 0.75)
            )
        }
    }

    private func appearancePreviewCard(preference: AppearancePreference, title: String) -> some View {
        let selected = (store.appearance == preference)
        return Button {
            PicavinciHaptics.generic()
            withAnimation(DS.Motion.quickSpring) {
                store.appearance = preference
            }
        } label: {
            VStack(spacing: 7) {
                // Equal-Width Miniature Sculptural macOS Window Preview (True Half-Split for Auto!)
                Color.clear
                    .frame(minWidth: 0, maxWidth: .infinity)
                    .frame(height: 68)
                    .overlay {
                        if preference == .system {
                            ZStack {
                                miniWindowMock(isDarkMock: false)
                                miniWindowMock(isDarkMock: true)
                                    .mask(
                                        GeometryReader { g in
                                            Rectangle()
                                                .frame(width: g.size.width * 0.5)
                                                .offset(x: g.size.width * 0.5)
                                        }
                                    )
                            }
                        } else {
                            miniWindowMock(isDarkMock: preference == .dark)
                        }
                    }
                    .clipShape(RoundedRectangle(cornerRadius: 10, style: .continuous))
                    .overlay(
                        RoundedRectangle(cornerRadius: 10, style: .continuous)
                            .strokeBorder(
                                selected ? theme.inkPrimary : theme.hairlineStrong,
                                lineWidth: selected ? 1.8 : 0.75
                            )
                    )
                    .shadow(color: .black.opacity(selected ? 0.14 : 0.05), radius: selected ? 6 : 2, y: 2)

                Text(title)
                    .font(.system(size: 11.5, weight: selected ? .semibold : .medium))
                    .foregroundStyle(selected ? theme.inkPrimary : theme.inkSecondary)
            }
            .frame(maxWidth: .infinity)
            .contentShape(Rectangle())
        }
        .buttonStyle(TactilePressButtonStyle(pressedScale: 0.96))
        .pointingHandCursor()
    }

    private func miniWindowMock(isDarkMock: Bool) -> some View {
        let bg = isDarkMock ? Color(hex: 0x0D1016) : Color(hex: 0xF1F4F8)
        let card = isDarkMock ? Color(hex: 0x1D222E) : Color.white
        let bar = isDarkMock ? Color.white.opacity(0.14) : Color.black.opacity(0.08)
        let dot = isDarkMock ? Color.white.opacity(0.28) : Color.black.opacity(0.18)

        return ZStack(alignment: .topLeading) {
            bg
            VStack(spacing: 6) {
                // Mini traffic lights + top pill
                HStack(spacing: 3) {
                    Circle().fill(dot).frame(width: 4, height: 4)
                    Circle().fill(dot).frame(width: 4, height: 4)
                    Circle().fill(dot).frame(width: 4, height: 4)
                    Spacer()
                    Capsule().fill(bar).frame(width: 28, height: 5)
                    Spacer()
                }
                .padding(.horizontal, 7)
                .padding(.top, 7)

                // Mini artwork canvas
                RoundedRectangle(cornerRadius: 4, style: .continuous)
                    .fill(card)
                    .overlay(
                        RoundedRectangle(cornerRadius: 4, style: .continuous)
                            .strokeBorder(bar, lineWidth: 0.5)
                    )
                    .padding(.horizontal, 14)

                // Mini floating command capsule
                Capsule()
                    .fill(card)
                    .overlay(Capsule().strokeBorder(bar, lineWidth: 0.5))
                    .frame(height: 9)
                    .padding(.horizontal, 12)
                    .padding(.bottom, 7)
            }
        }
    }

    // MARK: - Models Folder Tab

    private var modelsSettingsTab: some View {
        VStack(alignment: .leading, spacing: 14) {
            VStack(alignment: .leading, spacing: 10) {
                VStack(alignment: .leading, spacing: 3) {
                    Text(store.L("模型权重存储目录", "Weights Storage Directory"))
                        .font(.system(size: 13, weight: .medium))
                        .foregroundStyle(theme.inkPrimary)
                    Text(store.L("自动复用本地 models/ 与 Hugging Face 缓存，支持外接高速 NVMe 固态硬盘。", "Automatically reuses local models/ & Hugging Face cache; supports external NVMe SSDs."))
                        .font(.system(size: 11))
                        .foregroundStyle(theme.inkTertiary)
                        .fixedSize(horizontal: false, vertical: true)
                }

                Text(store.customModelsDir ?? store.L("默认（仓库 models/ 与 HF 缓存）", "Default (repo models/ & HF cache)"))
                    .font(.system(size: 11.5, design: .monospaced))
                    .foregroundStyle(theme.inkPrimary)
                    .lineLimit(1)
                    .truncationMode(.middle)
                    .padding(.horizontal, 11)
                    .frame(maxWidth: .infinity, minHeight: 34, alignment: .leading)
                    .background(theme.isDark ? Color.black.opacity(0.28) : Color.white, in: RoundedRectangle(cornerRadius: 9, style: .continuous))
                    .overlay(
                        RoundedRectangle(cornerRadius: 9, style: .continuous)
                            .strokeBorder(theme.hairline, lineWidth: 0.75)
                    )

                HStack(spacing: 8) {
                    AtelierSecondaryButton(
                        title: store.L("选择目录…", "Choose Folder..."),
                        symbol: "folder",
                        theme: theme,
                        compact: true
                    ) {
                        store.chooseCustomModelsFolder()
                    }

                    if store.customModelsDir != nil {
                        AtelierSecondaryButton(
                            title: store.L("恢复默认", "Restore Default"),
                            theme: theme,
                            compact: true
                        ) {
                            store.clearCustomModelsFolder()
                        }
                    }
                    Spacer()
                }
            }
            .padding(14)
            .background(groupSurface, in: RoundedRectangle(cornerRadius: 12, style: .continuous))
            .overlay(
                RoundedRectangle(cornerRadius: 12, style: .continuous)
                    .strokeBorder(theme.hairline, lineWidth: 0.75)
            )
        }
    }

    // MARK: - Developer API Tab

    private var developerSettingsTab: some View {
        VStack(spacing: 0) {
            HStack(spacing: 12) {
                VStack(alignment: .leading, spacing: 2) {
                    Text(store.L("OpenAI 兼容本地接口", "Local OpenAI Endpoint"))
                        .font(.system(size: 13, weight: .medium))
                        .foregroundStyle(theme.inkPrimary)
                    Text(store.openAIBaseURLString)
                        .font(.system(size: 11, design: .monospaced))
                        .foregroundStyle(theme.inkSecondary)
                }
                Spacer()
                AtelierSecondaryButton(
                    title: store.L("复制", "Copy"),
                    symbol: "doc.on.doc",
                    theme: theme,
                    compact: true
                ) {
                    store.copyText(store.openAIBaseURLString, label: store.L("接口地址", "Endpoint"))
                }
            }
            .padding(14)

            Rectangle().fill(theme.hairline).frame(height: 0.75).padding(.horizontal, 14)

            HStack(spacing: 12) {
                VStack(alignment: .leading, spacing: 2) {
                    Text(store.L("MCP Agent 接入配置", "MCP Agent Config"))
                        .font(.system(size: 13, weight: .medium))
                        .foregroundStyle(theme.inkPrimary)
                    Text(store.L("适用于 Antigravity / Claude / Cursor", "For Antigravity, Claude & Cursor"))
                        .font(.system(size: 11))
                        .foregroundStyle(theme.inkTertiary)
                }
                Spacer()
                AtelierSecondaryButton(
                    title: store.L("复制 JSON", "Copy JSON"),
                    symbol: "doc.on.doc",
                    theme: theme,
                    compact: true
                ) {
                    store.copyText(store.mcpConfigJSON, label: store.L("MCP 配置", "MCP JSON"))
                }
            }
            .padding(14)

            Rectangle().fill(theme.hairline).frame(height: 0.75).padding(.horizontal, 14)

            HStack(spacing: 12) {
                VStack(alignment: .leading, spacing: 2) {
                    Text(store.L("运行与安装日志", "Engine & Setup Logs"))
                        .font(.system(size: 13, weight: .medium))
                        .foregroundStyle(theme.inkPrimary)
                    Text("~/Library/Logs/MLXHetTurboApp")
                        .font(.system(size: 11, design: .monospaced))
                        .foregroundStyle(theme.inkTertiary)
                        .lineLimit(1)
                        .truncationMode(.middle)
                }
                Spacer()
                AtelierSecondaryButton(
                    title: store.L("打开日志", "Open Logs"),
                    symbol: "folder",
                    theme: theme,
                    compact: true
                ) {
                    store.openLogsFolder()
                }
            }
            .padding(14)
        }
        .background(groupSurface, in: RoundedRectangle(cornerRadius: 12, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: 12, style: .continuous)
                .strokeBorder(theme.hairline, lineWidth: 0.75)
        )
    }

    // MARK: - Sparkle 2 Updates Tab

    private var updatesSettingsTab: some View {
        VStack(spacing: 0) {
            HStack(spacing: 12) {
                VStack(alignment: .leading, spacing: 2) {
                    Text(store.L("启动时自动检查更新", "Automatic Update Checks"))
                        .font(.system(size: 13, weight: .medium))
                        .foregroundStyle(theme.inkPrimary)
                    Text(store.L("Sparkle 2 EdDSA 安全签名校验", "Verified via Sparkle 2 EdDSA"))
                        .font(.system(size: 11))
                        .foregroundStyle(theme.inkTertiary)
                }
                Spacer()
                Toggle("", isOn: $store.autoCheckUpdates)
                    .toggleStyle(.switch)
                    .controlSize(.small)
                    .labelsHidden()
                    .tint(theme.inkPrimary)
            }
            .padding(14)

            Rectangle().fill(theme.hairline).frame(height: 0.75).padding(.horizontal, 14)

            HStack(spacing: 12) {
                VStack(alignment: .leading, spacing: 2) {
                    Text(updateSummaryText)
                        .font(.system(size: 12.5, weight: .medium))
                        .foregroundStyle(updateSummaryColor)
                    Text("Picavinci v\(store.currentAppVersion)")
                        .font(.system(size: 11, design: .monospaced))
                        .foregroundStyle(theme.inkTertiary)
                }
                Spacer()
                if case .available = store.updateStatus {
                    AtelierPrimaryButton(
                        title: store.L("立即升级", "Install"),
                        symbol: "arrow.down.circle.fill",
                        theme: theme,
                        height: 28
                    ) {
                        store.installUpdateInApp()
                    }
                } else {
                    AtelierSecondaryButton(
                        title: store.updateStatus == .checking ? store.L("检查中…", "Checking...") : store.L("检查更新", "Check Now"),
                        symbol: "arrow.clockwise",
                        theme: theme,
                        isBusy: store.updateStatus == .checking,
                        compact: true
                    ) {
                        store.checkForUpdates(silent: false)
                    }
                }
            }
            .padding(14)
        }
        .background(groupSurface, in: RoundedRectangle(cornerRadius: 12, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: 12, style: .continuous)
                .strokeBorder(theme.hairline, lineWidth: 0.75)
        )
    }

    private var updateSummaryText: String {
        switch store.updateStatus {
        case .idle:
            return store.L("当前已是最新版本", "Picavinci is up to date")
        case .checking:
            return store.L("正在检查新版本…", "Checking for updates...")
        case .upToDate(let v):
            return store.L("已是最新版本 (v\(v))", "Up to date (v\(v))")
        case .available(let v, _, _):
            return store.L("发现新版本 v\(v)", "Update v\(v) available")
        case .failed(let msg):
            return msg
        }
    }

    private var updateSummaryColor: Color {
        switch store.updateStatus {
        case .available: return theme.inkPrimary
        case .failed: return theme.crimson
        default: return theme.sage
        }
    }
}
