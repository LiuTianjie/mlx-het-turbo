import AppKit
import SwiftUI

// MARK: - Snapshot Rendering Environment Key (Pure SwiftUI Fallback for ImageRenderer)

private struct SnapshotRenderingKey: EnvironmentKey {
    static let defaultValue: Bool = false
}

extension EnvironmentValues {
    var isSnapshotRendering: Bool {
        get { self[SnapshotRenderingKey.self] }
        set { self[SnapshotRenderingKey.self] = newValue }
    }
}

// MARK: - Swiss Editorial × Cupertino Pro Color Palette

struct InstrumentTheme: Sendable {
    let isDark: Bool

    init(colorScheme: ColorScheme) {
        self.isDark = (colorScheme == .dark)
    }

    var canvas: Color {
        isDark ? Color(hex: 0x131312) : Color(hex: 0xF6F5F0)
    }

    var sidebar: Color {
        isDark ? Color(hex: 0x171715) : Color(hex: 0xEFECE5)
    }

    var surface: Color {
        isDark ? Color(hex: 0x1B1B19) : Color(hex: 0xFFFFFF)
    }

    var well: Color {
        isDark ? Color(hex: 0x242421) : Color(hex: 0xECEAE3)
    }

    var wellRaised: Color {
        isDark ? Color(hex: 0x2D2D29) : Color(hex: 0xE2DFD6)
    }

    var inkPrimary: Color {
        isDark ? Color(hex: 0xF2F0EA) : Color(hex: 0x161614)
    }

    var inkSecondary: Color {
        isDark ? Color(hex: 0x8E8C84) : Color(hex: 0x6B6962)
    }

    var inkTertiary: Color {
        isDark ? Color(hex: 0x63615A) : Color(hex: 0x918E85)
    }

    var hairline: Color {
        isDark
            ? Color(red: 242 / 255, green: 240 / 255, blue: 234 / 255, opacity: 0.09)
            : Color(red: 22 / 255, green: 22 / 255, blue: 20 / 255, opacity: 0.09)
    }

    var hairlineStrong: Color {
        isDark
            ? Color(red: 242 / 255, green: 240 / 255, blue: 234 / 255, opacity: 0.16)
            : Color(red: 22 / 255, green: 22 / 255, blue: 20 / 255, opacity: 0.16)
    }

    // Disciplined Hardware Accent: Braun / Dieter Rams Signal Terracotta
    var terracotta: Color {
        isDark ? Color(hex: 0xD2553B) : Color(hex: 0xC84B31)
    }

    // Muted Semantic Instrument Tones
    var sage: Color {
        isDark ? Color(hex: 0x4A9870) : Color(hex: 0x2E6F4E)
    }

    var slate: Color {
        isDark ? Color(hex: 0x5B8BB5) : Color(hex: 0x38638A)
    }

    var ochre: Color {
        isDark ? Color(hex: 0xD19029) : Color(hex: 0xB57614)
    }

    var crimson: Color {
        isDark ? Color(hex: 0xD45B4E) : Color(hex: 0xA9362A)
    }

    func pressureColor(_ level: MemoryPressureLevel) -> Color {
        switch level {
        case .normal: return sage
        case .warning: return ochre
        case .critical: return crimson
        }
    }
}

extension Color {
    init(hex: UInt32, alpha: Double = 1.0) {
        let r = Double((hex >> 16) & 0xFF) / 255.0
        let g = Double((hex >> 8) & 0xFF) / 255.0
        let b = Double(hex & 0xFF) / 255.0
        self.init(red: r, green: g, blue: b, opacity: alpha)
    }
}

// MARK: - Precision Geometric Hardware Mark (GPU + ANE Interlock)

struct BrandMarkView: View {
    let theme: InstrumentTheme
    var size: CGFloat = 18

    var body: some View {
        Canvas { context, canvasSize in
            let s = min(canvasSize.width, canvasSize.height)
            let unit = s / 18.0

            // Precision outer frame
            let outer = RoundedRectangle(cornerRadius: 4.0 * unit, style: .continuous)
                .path(in: CGRect(x: 0.5 * unit, y: 0.5 * unit, width: 17 * unit, height: 17 * unit))
            context.fill(outer, with: .color(theme.isDark ? Color(hex: 0x242421) : Color(hex: 0x1A1A18)))

            // Dual heterogeneous compute bars (GPU left, ANE right)
            let leftBar = RoundedRectangle(cornerRadius: 1.0 * unit)
                .path(in: CGRect(x: 4.0 * unit, y: 4.2 * unit, width: 3.4 * unit, height: 9.6 * unit))
            context.fill(leftBar, with: .color(Color(hex: 0xF2F0EA).opacity(0.92)))

            let topRightBar = RoundedRectangle(cornerRadius: 1.0 * unit)
                .path(in: CGRect(x: 9.2 * unit, y: 4.2 * unit, width: 4.8 * unit, height: 3.8 * unit))
            context.fill(topRightBar, with: .color(Color(hex: 0xF2F0EA).opacity(0.55)))

            // Braun Signal Terracotta calibration index square
            let accentDot = RoundedRectangle(cornerRadius: 1.0 * unit)
                .path(in: CGRect(x: 9.2 * unit, y: 9.8 * unit, width: 4.8 * unit, height: 4.0 * unit))
            context.fill(accentDot, with: .color(Color(hex: 0xC84B31)))
        }
        .frame(width: size, height: size)
    }
}

// MARK: - Snapshot-Safe Scroll Container (Pure SwiftUI in ImageRenderer, Native ScrollView Live)

struct SnapshotSafeScrollContainer<Content: View>: View {
    @Environment(\.isSnapshotRendering) private var isSnapshotRendering
    @ViewBuilder let content: Content

    var body: some View {
        if isSnapshotRendering {
            VStack(alignment: .leading, spacing: 0) {
                content
                Spacer(minLength: 0)
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
            .clipped()
        } else {
            ScrollView(.vertical, showsIndicators: false) {
                content
            }
        }
    }
}

// MARK: - Reusable Precision UI Primitives

struct SectionEyebrow: View {
    let text: String
    let theme: InstrumentTheme

    var body: some View {
        Text(text)
            .font(.system(size: 10, weight: .semibold))
            .tracking(0.9)
            .textCase(.uppercase)
            .foregroundStyle(theme.inkSecondary)
    }
}

struct HairlineCard<Content: View>: View {
    let theme: InstrumentTheme
    var padding: CGFloat = 18
    var cornerRadius: CGFloat = 8
    @ViewBuilder let content: Content

    var body: some View {
        content
            .padding(padding)
            .background(theme.surface)
            .clipShape(RoundedRectangle(cornerRadius: cornerRadius, style: .continuous))
            .overlay(
                RoundedRectangle(cornerRadius: cornerRadius, style: .continuous)
                    .strokeBorder(theme.hairline, lineWidth: 1)
            )
    }
}

struct MicroBadge: View {
    let label: String
    let tint: Color
    let theme: InstrumentTheme
    var dot: Bool = false

    var body: some View {
        HStack(spacing: 5) {
            if dot {
                Circle()
                    .fill(tint)
                    .frame(width: 5.5, height: 5.5)
            }
            Text(label)
                .font(.system(size: 10.5, weight: .medium, design: .monospaced))
                .monospacedDigit()
                .foregroundStyle(tint)
                .lineLimit(1)
        }
        .padding(.horizontal, 7.5)
        .padding(.vertical, 3)
        .background(tint.opacity(theme.isDark ? 0.14 : 0.09))
        .clipShape(Capsule())
        .overlay(
            Capsule()
                .strokeBorder(tint.opacity(0.22), lineWidth: 0.75)
        )
    }
}

struct PrecisionSegmentedControl<Option: Hashable>: View {
    struct Item: Identifiable {
        let value: Option
        let title: String
        var id: Option { value }
    }

    let items: [Item]
    @Binding var selection: Option
    let theme: InstrumentTheme
    var monospaced: Bool = false

    var body: some View {
        HStack(spacing: 2) {
            ForEach(items) { item in
                let active = (selection == item.value)
                Button {
                    selection = item.value
                } label: {
                    Text(item.title)
                        .font(
                            monospaced
                                ? .system(size: 11.5, weight: active ? .semibold : .medium, design: .monospaced)
                                : .system(size: 11.5, weight: active ? .semibold : .medium)
                        )
                        .monospacedDigit()
                        .foregroundStyle(active ? theme.inkPrimary : theme.inkSecondary)
                        .padding(.horizontal, 9)
                        .padding(.vertical, 5)
                        .background(
                            Group {
                                if active {
                                    RoundedRectangle(cornerRadius: 4.5, style: .continuous)
                                        .fill(theme.surface)
                                        .overlay(
                                            RoundedRectangle(cornerRadius: 4.5, style: .continuous)
                                                .strokeBorder(theme.hairlineStrong, lineWidth: 0.5)
                                        )
                                        .shadow(color: .black.opacity(theme.isDark ? 0.18 : 0.04), radius: 2, y: 1)
                                }
                            }
                        )
                }
                .buttonStyle(.plain)
            }
        }
        .padding(2.5)
        .background(theme.well)
        .clipShape(RoundedRectangle(cornerRadius: 6.5, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: 6.5, style: .continuous)
                .strokeBorder(theme.hairline, lineWidth: 0.75)
        )
    }
}

struct ToolbarIconButton: View {
    let symbol: String
    let tooltip: String
    let theme: InstrumentTheme
    var isActive: Bool = false
    var disabled: Bool = false
    let action: () -> Void

    var body: some View {
        Button(action: action) {
            Image(systemName: symbol)
                .font(.system(size: 12, weight: .medium))
                .foregroundStyle(
                    disabled
                        ? theme.inkTertiary
                        : (isActive ? theme.terracotta : theme.inkSecondary)
                )
                .frame(width: 28, height: 26)
                .background(isActive ? theme.terracotta.opacity(0.10) : Color.clear)
                .clipShape(RoundedRectangle(cornerRadius: 5, style: .continuous))
                .overlay(
                    RoundedRectangle(cornerRadius: 5, style: .continuous)
                        .strokeBorder(isActive ? theme.terracotta.opacity(0.28) : Color.clear, lineWidth: 0.75)
                )
        }
        .buttonStyle(.plain)
        .disabled(disabled)
        .help(tooltip)
    }
}

struct SecondaryInstrumentButton: View {
    let title: String
    var symbol: String? = nil
    let theme: InstrumentTheme
    var disabled: Bool = false
    var fullWidth: Bool = false
    let action: () -> Void

    var body: some View {
        Button(action: action) {
            HStack(spacing: 6) {
                if let symbol {
                    Image(systemName: symbol)
                        .font(.system(size: 11.5, weight: .medium))
                }
                Text(title)
                    .font(.system(size: 12, weight: .medium))
                    .lineLimit(1)
            }
            .foregroundStyle(disabled ? theme.inkTertiary : theme.inkPrimary)
            .frame(maxWidth: fullWidth ? .infinity : nil)
            .padding(.horizontal, 12)
            .padding(.vertical, 6.5)
            .background(theme.surface)
            .clipShape(RoundedRectangle(cornerRadius: 6, style: .continuous))
            .overlay(
                RoundedRectangle(cornerRadius: 6, style: .continuous)
                    .strokeBorder(theme.hairlineStrong, lineWidth: 0.85)
            )
        }
        .buttonStyle(.plain)
        .disabled(disabled)
    }
}

struct PrimaryTerracottaButton: View {
    let title: String
    var symbol: String? = nil
    var shortcutHint: String? = nil
    let theme: InstrumentTheme
    var isBusy: Bool = false
    var disabled: Bool = false
    var fullWidth: Bool = false
    var verticalPadding: CGFloat = 7.5
    let action: () -> Void

    var body: some View {
        Button(action: action) {
            HStack(spacing: 7) {
                if isBusy {
                    ProgressView()
                        .controlSize(.small)
                        .tint(.white)
                } else if let symbol {
                    Image(systemName: symbol)
                        .font(.system(size: 11, weight: .semibold))
                }
                Text(title)
                    .font(.system(size: 12.5, weight: .semibold))
                    .lineLimit(1)
                if let shortcutHint, !isBusy {
                    Text(shortcutHint)
                        .font(.system(size: 10, weight: .medium, design: .monospaced))
                        .foregroundStyle(.white.opacity(0.76))
                        .padding(.leading, 1)
                }
            }
            .foregroundStyle(.white)
            .frame(maxWidth: fullWidth ? .infinity : nil)
            .padding(.horizontal, 14)
            .padding(.vertical, verticalPadding)
            .background(disabled ? theme.terracotta.opacity(0.45) : theme.terracotta)
            .clipShape(RoundedRectangle(cornerRadius: 6.5, style: .continuous))
        }
        .buttonStyle(.plain)
        .disabled(disabled || isBusy)
    }
}

// MARK: - Root Main Window (NavigationSplitView + Unified Toolbar)

struct MainWindowView: View {
    @ObservedObject var store: EngineStore
    @Environment(\.colorScheme) private var colorScheme
    @State private var columnVisibility: NavigationSplitViewVisibility = .all

    private var theme: InstrumentTheme { InstrumentTheme(colorScheme: colorScheme) }

    var body: some View {
        NavigationSplitView(columnVisibility: $columnVisibility) {
            AppSidebarView(store: store, theme: theme)
                .navigationSplitViewColumnWidth(min: 204, ideal: 214, max: 232)
        } detail: {
            WorkspaceHostView(store: store, theme: theme)
        }
        .navigationSplitViewStyle(.balanced)
        .toolbar {
            ToolbarItem(placement: .navigation) {
                HStack(spacing: 8) {
                    Text(store.selectedWorkspace.title)
                        .font(.system(size: 13.5, weight: .semibold))
                        .tracking(-0.2)
                        .foregroundStyle(theme.inkPrimary)
                    Text("/")
                        .font(.system(size: 12))
                        .foregroundStyle(theme.inkTertiary)
                    Text(toolbarContextLabel)
                        .font(.system(size: 11.5, weight: .medium, design: .monospaced))
                        .monospacedDigit()
                        .foregroundStyle(theme.inkSecondary)
                }
            }

            ToolbarItemGroup(placement: .primaryAction) {
                HStack(spacing: 8) {
                    MicroBadge(
                        label: store.effectiveChip.shortBadge,
                        tint: theme.slate,
                        theme: theme
                    )

                    MicroBadge(
                        label: store.memory.isZeroSwap
                            ? "0.0 GB Swap"
                            : String(format: "%.2f GB Swap", store.memory.swapUsedGB),
                        tint: store.memory.isZeroSwap ? theme.sage : theme.ochre,
                        theme: theme,
                        dot: true
                    )

                    if store.selectedWorkspace == .studio {
                        ToolbarIconButton(
                            symbol: "sidebar.right",
                            tooltip: "Toggle Inspector (⌘I)",
                            theme: theme,
                            isActive: store.showInspector
                        ) {
                            withAnimation(.easeInOut(duration: 0.16)) {
                                store.showInspector.toggle()
                            }
                        }
                    }

                    ToolbarIconButton(
                        symbol: "arrow.clockwise",
                        tooltip: "Refresh Telemetry (⌘R)",
                        theme: theme
                    ) {
                        store.refreshAllNow()
                    }
                }
            }
        }
        .preferredColorScheme(store.preferredColorScheme)
    }

    private var toolbarContextLabel: String {
        switch store.selectedWorkspace {
        case .studio:
            if let active = store.activeModelRecord {
                return active.shortName
            }
            return store.selectedModelID
        case .gallery:
            return "\(store.galleryItems.count) captures"
        case .silicon:
            return store.effectiveChip.architecture
        case .runtime:
            return "127.0.0.1:8088"
        }
    }
}

// MARK: - Snapshot Window Frame (Used Exclusively by --export-previews ImageRenderer)

struct SnapshotWindowFrame: View {
    @ObservedObject var store: EngineStore
    let colorScheme: ColorScheme
    let size: CGSize

    private var theme: InstrumentTheme { InstrumentTheme(colorScheme: colorScheme) }

    var body: some View {
        HStack(spacing: 0) {
            // Left Sidebar with authentic macOS traffic-light top margin
            VStack(spacing: 0) {
                HStack(spacing: 7.5) {
                    Circle().fill(Color(hex: 0xFF5F57)).frame(width: 11.5, height: 11.5)
                        .overlay(Circle().strokeBorder(.black.opacity(0.12), lineWidth: 0.5))
                    Circle().fill(Color(hex: 0xFEBC2E)).frame(width: 11.5, height: 11.5)
                        .overlay(Circle().strokeBorder(.black.opacity(0.12), lineWidth: 0.5))
                    Circle().fill(Color(hex: 0x28C840)).frame(width: 11.5, height: 11.5)
                        .overlay(Circle().strokeBorder(.black.opacity(0.12), lineWidth: 0.5))
                    Spacer()
                }
                .padding(.horizontal, 16)
                .padding(.top, 15)
                .padding(.bottom, 10)

                AppSidebarView(store: store, theme: theme, includeTopSafeMargin: false)
            }
            .frame(width: 212)
            .background(theme.sidebar)

            Rectangle()
                .fill(theme.hairline)
                .frame(width: 1)

            // Right Unified Toolbar + Live Workspace View
            VStack(spacing: 0) {
                // Unified Toolbar Strip
                HStack(spacing: 10) {
                    HStack(spacing: 7) {
                        Text(store.selectedWorkspace.title)
                            .font(.system(size: 13.5, weight: .semibold))
                            .tracking(-0.2)
                            .foregroundStyle(theme.inkPrimary)
                        Text("/")
                            .font(.system(size: 12))
                            .foregroundStyle(theme.inkTertiary)
                        Text(snapshotContextLabel)
                            .font(.system(size: 11.5, weight: .medium, design: .monospaced))
                            .monospacedDigit()
                            .foregroundStyle(theme.inkSecondary)
                    }

                    Spacer()

                    MicroBadge(
                        label: store.effectiveChip.shortBadge,
                        tint: theme.slate,
                        theme: theme
                    )
                    MicroBadge(
                        label: store.memory.isZeroSwap
                            ? "0.0 GB Swap"
                            : String(format: "%.2f GB Swap", store.memory.swapUsedGB),
                        tint: store.memory.isZeroSwap ? theme.sage : theme.ochre,
                        theme: theme,
                        dot: true
                    )
                    if store.selectedWorkspace == .studio {
                        ToolbarIconButton(
                            symbol: "sidebar.right",
                            tooltip: "Toggle Inspector",
                            theme: theme,
                            isActive: store.showInspector
                        ) {}
                    }
                    ToolbarIconButton(
                        symbol: "arrow.clockwise",
                        tooltip: "Refresh",
                        theme: theme
                    ) {}
                }
                .padding(.horizontal, 18)
                .frame(height: 44)
                .background(theme.canvas)

                Rectangle()
                    .fill(theme.hairline)
                    .frame(height: 1)

                WorkspaceHostView(store: store, theme: theme)
                    .frame(width: size.width - 213, height: size.height - 45, alignment: .topLeading)
                    .clipped()
            }
            .frame(width: size.width - 213, height: size.height, alignment: .topLeading)
            .background(theme.canvas)
        }
        .frame(width: size.width, height: size.height)
        .background(theme.canvas)
        .clipShape(RoundedRectangle(cornerRadius: 12, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: 12, style: .continuous)
                .strokeBorder(theme.hairlineStrong, lineWidth: 1)
        )
        .environment(\.colorScheme, colorScheme)
        .environment(\.isSnapshotRendering, true)
    }

    private var snapshotContextLabel: String {
        switch store.selectedWorkspace {
        case .studio: return store.activeModelRecord?.shortName ?? "Qwen-Image-2.1"
        case .gallery: return "\(store.galleryItems.count) captures"
        case .silicon: return store.effectiveChip.architecture
        case .runtime: return "127.0.0.1:8088"
        }
    }
}

// MARK: - Sidebar Navigation & Hardware Dock

struct AppSidebarView: View {
    @ObservedObject var store: EngineStore
    let theme: InstrumentTheme
    var includeTopSafeMargin: Bool = true

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            // Brand Lockup
            HStack(spacing: 9) {
                BrandMarkView(theme: theme, size: 22)
                VStack(alignment: .leading, spacing: 1.5) {
                    HStack(alignment: .firstTextBaseline, spacing: 6) {
                        Text("MLX Het Turbo")
                            .font(.system(size: 13, weight: .semibold))
                            .tracking(-0.25)
                            .foregroundStyle(theme.inkPrimary)
                            .lineLimit(1)
                        Text("v0.4")
                            .font(.system(size: 9, weight: .medium, design: .monospaced))
                            .foregroundStyle(theme.inkSecondary)
                            .padding(.horizontal, 4.5)
                            .padding(.vertical, 1.5)
                            .background(theme.well)
                            .clipShape(RoundedRectangle(cornerRadius: 3.5, style: .continuous))
                    }
                    Text("APPLE SILICON STUDIO")
                        .font(.system(size: 8.5, weight: .semibold, design: .monospaced))
                        .tracking(0.7)
                        .foregroundStyle(theme.inkTertiary)
                        .lineLimit(1)
                }
                Spacer(minLength: 0)
            }
            .padding(.horizontal, 14)
            .padding(.top, includeTopSafeMargin ? 12 : 6)
            .padding(.bottom, 16)

            SectionEyebrow(text: "Workspace", theme: theme)
                .padding(.horizontal, 14)
                .padding(.bottom, 6)

            // Primary Navigation List
            VStack(spacing: 2.5) {
                ForEach(WorkspaceSection.allCases) { section in
                    let isSelected = (store.selectedWorkspace == section)
                    Button {
                        store.selectedWorkspace = section
                    } label: {
                        HStack(spacing: 9) {
                            RoundedRectangle(cornerRadius: 1.25)
                                .fill(isSelected ? theme.terracotta : Color.clear)
                                .frame(width: 2.5, height: 15)

                            Image(systemName: section.symbolName)
                                .font(.system(size: 12.5, weight: isSelected ? .semibold : .regular))
                                .foregroundStyle(isSelected ? theme.inkPrimary : theme.inkSecondary)
                                .frame(width: 16, alignment: .center)

                            Text(section.title)
                                .font(.system(size: 13, weight: isSelected ? .semibold : .regular))
                                .foregroundStyle(isSelected ? theme.inkPrimary : theme.inkSecondary)

                            Spacer()

                            if section == .gallery && !store.galleryItems.isEmpty {
                                Text("\(store.galleryItems.count)")
                                    .font(.system(size: 10.5, weight: .medium, design: .monospaced))
                                    .monospacedDigit()
                                    .foregroundStyle(theme.inkTertiary)
                            } else {
                                Text("⌘\(section.shortcutDigit)")
                                    .font(.system(size: 10, weight: .regular, design: .monospaced))
                                    .foregroundStyle(theme.inkTertiary.opacity(isSelected ? 0.85 : 0.55))
                            }
                        }
                        .padding(.horizontal, 8)
                        .padding(.vertical, 7)
                        .background(
                            RoundedRectangle(cornerRadius: 6, style: .continuous)
                                .fill(isSelected ? theme.surface : Color.clear)
                        )
                        .overlay(
                            RoundedRectangle(cornerRadius: 6, style: .continuous)
                                .strokeBorder(isSelected ? theme.hairline : Color.clear, lineWidth: 0.75)
                        )
                    }
                    .buttonStyle(.plain)
                }
            }
            .padding(.horizontal, 10)

            Spacer(minLength: 16)

            Rectangle()
                .fill(theme.hairline)
                .frame(height: 1)
                .padding(.horizontal, 12)

            // Live Silicon & Engine Footer Dock
            VStack(alignment: .leading, spacing: 11) {
                // Engine Status Row
                HStack(spacing: 7) {
                    Circle()
                        .fill(engineIndicatorColor)
                        .frame(width: 6.5, height: 6.5)
                    VStack(alignment: .leading, spacing: 1) {
                        Text(store.engineStateLabel)
                            .font(.system(size: 11.5, weight: .semibold))
                            .foregroundStyle(theme.inkPrimary)
                            .lineLimit(1)
                        Text(store.activeModelRecord?.shortName ?? "No resident model")
                            .font(.system(size: 10.5, weight: .regular, design: .monospaced))
                            .foregroundStyle(theme.inkSecondary)
                            .lineLimit(1)
                    }
                    Spacer()
                }

                // Compact Live Unified Memory Bar
                VStack(alignment: .leading, spacing: 5) {
                    HStack {
                        Text("UNIFIED RAM")
                            .font(.system(size: 9.5, weight: .semibold))
                            .tracking(0.7)
                            .foregroundStyle(theme.inkTertiary)
                        Spacer()
                        Text(String(format: "%.1f / %.0f GB", store.memory.usedGB, store.memory.totalGB))
                            .font(.system(size: 10.5, weight: .medium, design: .monospaced))
                            .monospacedDigit()
                            .foregroundStyle(theme.inkPrimary)
                    }

                    SegmentedMemoryTrack(memory: store.memory, theme: theme, height: 5)

                    HStack(spacing: 6) {
                        Text(
                            store.memory.isZeroSwap
                                ? "Zero Swap"
                                : String(format: "Swap %.2f GB", store.memory.swapUsedGB)
                        )
                        .font(.system(size: 10, weight: .medium, design: .monospaced))
                        .monospacedDigit()
                        .foregroundStyle(store.memory.isZeroSwap ? theme.sage : theme.ochre)

                        Spacer()

                        Text(store.memory.pressure.rawValue)
                            .font(.system(size: 10, weight: .medium, design: .monospaced))
                            .foregroundStyle(theme.pressureColor(store.memory.pressure))
                    }
                }

                // Appearance Switcher (Light / Dark / Auto)
                HStack(spacing: 2) {
                    ForEach(AppearancePreference.allCases) { pref in
                        let selected = (store.appearance == pref)
                        Button {
                            store.appearance = pref
                        } label: {
                            HStack(spacing: 4) {
                                Image(systemName: pref.symbolName)
                                    .font(.system(size: 10, weight: .medium))
                                Text(pref.title)
                                    .font(.system(size: 10.5, weight: selected ? .semibold : .regular))
                            }
                            .frame(maxWidth: .infinity)
                            .padding(.vertical, 4.5)
                            .foregroundStyle(selected ? theme.inkPrimary : theme.inkSecondary)
                            .background(selected ? theme.surface : Color.clear)
                            .clipShape(RoundedRectangle(cornerRadius: 4.5, style: .continuous))
                            .overlay(
                                RoundedRectangle(cornerRadius: 4.5, style: .continuous)
                                    .strokeBorder(selected ? theme.hairline : Color.clear, lineWidth: 0.5)
                            )
                        }
                        .buttonStyle(.plain)
                    }
                }
                .padding(2)
                .background(theme.well)
                .clipShape(RoundedRectangle(cornerRadius: 6, style: .continuous))
            }
            .padding(14)
        }
        .background(theme.sidebar)
    }

    private var engineIndicatorColor: Color {
        if !store.isServerOnline { return theme.inkTertiary }
        switch store.serverStatus.state.lowercased() {
        case "ready": return theme.sage
        case "generating", "loading", "warming": return theme.ochre
        case "error": return theme.crimson
        default: return theme.slate
        }
    }
}

// MARK: - Workspace Router + Transient Notice Banner

struct WorkspaceHostView: View {
    @ObservedObject var store: EngineStore
    let theme: InstrumentTheme

    var body: some View {
        ZStack(alignment: .top) {
            Group {
                switch store.selectedWorkspace {
                case .studio:
                    StudioView(store: store, theme: theme)
                case .gallery:
                    GalleryView(store: store, theme: theme)
                case .silicon:
                    SiliconView(store: store, theme: theme)
                case .runtime:
                    RuntimeView(store: store, theme: theme)
                }
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity)
            .background(theme.canvas)

            if let message = store.noticeMessage {
                HStack(spacing: 8) {
                    Circle()
                        .fill(store.noticeIsError ? theme.crimson : theme.sage)
                        .frame(width: 6, height: 6)
                    Text(message)
                        .font(.system(size: 11.5, weight: .medium))
                        .foregroundStyle(theme.inkPrimary)
                        .lineLimit(2)
                }
                .padding(.horizontal, 12)
                .padding(.vertical, 7)
                .background(theme.surface)
                .clipShape(RoundedRectangle(cornerRadius: 6, style: .continuous))
                .overlay(
                    RoundedRectangle(cornerRadius: 6, style: .continuous)
                        .strokeBorder(theme.hairlineStrong, lineWidth: 0.85)
                )
                .shadow(color: .black.opacity(0.06), radius: 8, y: 3)
                .padding(.top, 12)
                .transition(.opacity.combined(with: .move(edge: .top)))
            }
        }
    }
}

// MARK: - 1. STUDIO WORKSPACE

struct StudioView: View {
    @ObservedObject var store: EngineStore
    let theme: InstrumentTheme
    @Environment(\.isSnapshotRendering) private var isSnapshotRendering

    var body: some View {
        HStack(spacing: 0) {
            // Left/Center: Artwork Stage + Telemetry Footer + Docked Composer
            VStack(spacing: 0) {
                artworkStage
                    .frame(maxWidth: .infinity, maxHeight: .infinity)

                Rectangle()
                    .fill(theme.hairline)
                    .frame(height: 1)

                telemetryFooterBar

                Rectangle()
                    .fill(theme.hairline)
                    .frame(height: 1)

                composerBar
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity)

            if store.showInspector {
                Rectangle()
                    .fill(theme.hairline)
                    .frame(width: 1)

                StudioInspectorView(store: store, theme: theme)
                    .frame(width: 274)
            }
        }
        .background(theme.canvas)
    }

    // MARK: Artwork Canvas Stage

    private var artworkStage: some View {
        GeometryReader { geo in
            ZStack {
                theme.canvas

                if let item = store.activeStudioItem, let nsImage = store.loadImage(for: item) {
                    let maxW = max(160, geo.size.width - 56)
                    let maxH = max(160, geo.size.height - 44)
                    let aspect = CGFloat(max(item.width, 1)) / CGFloat(max(item.height, 1))
                    let fitted = fittedSize(maxWidth: maxW, maxHeight: maxH, aspect: aspect)

                    if store.canvasZoomActual && !isSnapshotRendering {
                        ScrollView([.horizontal, .vertical]) {
                            artworkPlate(nsImage: nsImage, width: CGFloat(item.width), height: CGFloat(item.height))
                                .padding(24)
                        }
                    } else {
                        artworkPlate(nsImage: nsImage, width: fitted.width, height: fitted.height)
                    }
                } else {
                    emptyStagePlaceholder
                }

                // Subtle live generation progress strip at top of canvas when active
                if store.isBusyGenerating {
                    VStack {
                        HStack(spacing: 10) {
                            ProgressView()
                                .controlSize(.small)
                            Text(store.serverStatus.progress.stage.isEmpty ? "Synthesizing on Metal GPU + ANE" : store.serverStatus.progress.stage)
                                .font(.system(size: 11.5, weight: .medium))
                                .foregroundStyle(theme.inkPrimary)
                            Spacer()
                            if let elapsed = store.serverStatus.elapsedSeconds {
                                Text(String(format: "%.1fs", elapsed))
                                    .font(.system(size: 11, weight: .medium, design: .monospaced))
                                    .monospacedDigit()
                                    .foregroundStyle(theme.inkSecondary)
                            }
                            Text("\(store.serverStatus.progress.percent)%")
                                .font(.system(size: 11, weight: .semibold, design: .monospaced))
                                .monospacedDigit()
                                .foregroundStyle(theme.terracotta)
                        }
                        .padding(.horizontal, 14)
                        .padding(.vertical, 8)
                        .background(theme.surface)
                        .clipShape(RoundedRectangle(cornerRadius: 6, style: .continuous))
                        .overlay(
                            RoundedRectangle(cornerRadius: 6, style: .continuous)
                                .strokeBorder(theme.hairlineStrong, lineWidth: 0.75)
                        )
                        .padding(.horizontal, 28)
                        .padding(.top, 14)
                        Spacer()
                    }
                }
            }
        }
    }

    private func artworkPlate(nsImage: NSImage, width: CGFloat, height: CGFloat) -> some View {
        Image(nsImage: nsImage)
            .resizable()
            .interpolation(.high)
            .aspectRatio(contentMode: .fit)
            .frame(width: width, height: height)
            .clipShape(RoundedRectangle(cornerRadius: 5, style: .continuous))
            .padding(7)
            .background(theme.surface)
            .clipShape(RoundedRectangle(cornerRadius: 8, style: .continuous))
            .overlay(
                RoundedRectangle(cornerRadius: 8, style: .continuous)
                    .strokeBorder(theme.hairlineStrong, lineWidth: 0.85)
            )
            .shadow(
                color: .black.opacity(theme.isDark ? 0.28 : 0.055),
                radius: 14,
                y: 5
            )
    }

    private var emptyStagePlaceholder: some View {
        VStack(spacing: 12) {
            Image(systemName: "photo")
                .font(.system(size: 26, weight: .light))
                .foregroundStyle(theme.inkTertiary)
            Text("Ready for Local Synthesis")
                .font(.system(size: 14, weight: .semibold))
                .foregroundStyle(theme.inkPrimary)
            Text("Compose a prompt below and press Generate (⌘↵) to run heterogeneous Metal GPU + ANE inference.")
                .font(.system(size: 12))
                .foregroundStyle(theme.inkSecondary)
                .multilineTextAlignment(.center)
                .frame(maxWidth: 340)
        }
        .padding(28)
        .background(theme.surface)
        .clipShape(RoundedRectangle(cornerRadius: 8, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: 8, style: .continuous)
                .strokeBorder(theme.hairline, lineWidth: 1)
        )
    }

    private func fittedSize(maxWidth: CGFloat, maxHeight: CGFloat, aspect: CGFloat) -> CGSize {
        let boxAspect = maxWidth / max(maxHeight, 1)
        if aspect > boxAspect {
            return CGSize(width: maxWidth, height: maxWidth / aspect)
        } else {
            return CGSize(width: maxHeight * aspect, height: maxHeight)
        }
    }

    // MARK: Telemetry Footer Strip

    private var telemetryFooterBar: some View {
        HStack(spacing: 8) {
            if let item = store.activeStudioItem {
                HStack(spacing: 6.5) {
                    telemetryCell(shortModelTag(item.modelID), weight: .semibold, color: theme.inkPrimary)
                    separatorDot
                    telemetryCell("\(String(item.width))×\(String(item.height))", color: theme.inkSecondary)
                    separatorDot
                    telemetryCell(String(format: "%.1fs", item.telemetry.totalSeconds), weight: .semibold, color: theme.inkPrimary)
                    separatorDot
                    telemetryCell(String(format: "DiT %.1fs", item.telemetry.ditSeconds), color: theme.inkSecondary)
                    separatorDot
                    telemetryCell(String(format: "VAE %.1fs", item.telemetry.vaeSeconds), color: theme.inkSecondary)
                    separatorDot
                    telemetryCell(String(format: "%.1f GB", item.telemetry.peakMemoryGB), color: theme.slate)
                    separatorDot
                    telemetryCell(compactBackendTag(item.telemetry.backendLabel), color: theme.ochre)
                    separatorDot
                    telemetryCell(
                        store.memory.isZeroSwap ? "0 Swap" : String(format: "Swap %.1fG", store.memory.swapUsedGB),
                        weight: .medium,
                        color: store.memory.isZeroSwap ? theme.sage : theme.ochre
                    )
                }
                .lineLimit(1)
                .fixedSize(horizontal: true, vertical: false)
            } else {
                Text("No capture selected")
                    .font(.system(size: 10.5, design: .monospaced))
                    .foregroundStyle(theme.inkTertiary)
            }

            Spacer(minLength: 6)

            HStack(spacing: 2) {
                ToolbarIconButton(
                    symbol: store.canvasZoomActual ? "arrow.down.right.and.arrow.up.left" : "arrow.up.left.and.arrow.down.right",
                    tooltip: store.canvasZoomActual ? "Fit to Stage" : "Actual Pixels (1:1)",
                    theme: theme,
                    isActive: store.canvasZoomActual,
                    disabled: store.activeStudioItem == nil
                ) {
                    store.canvasZoomActual.toggle()
                }

                ToolbarIconButton(
                    symbol: "folder",
                    tooltip: "Reveal in Finder",
                    theme: theme,
                    disabled: store.activeStudioItem == nil
                ) {
                    if let item = store.activeStudioItem {
                        store.revealInFinder(item)
                    }
                }

                ToolbarIconButton(
                    symbol: "square.and.arrow.down",
                    tooltip: "Save PNG",
                    theme: theme,
                    disabled: store.activeStudioItem == nil
                ) {
                    if let item = store.activeStudioItem {
                        store.saveArtwork(item)
                    }
                }

                ToolbarIconButton(
                    symbol: "doc.on.doc",
                    tooltip: "Copy Image",
                    theme: theme,
                    disabled: store.activeStudioItem == nil
                ) {
                    if let item = store.activeStudioItem {
                        store.copyArtwork(item)
                    }
                }
            }
        }
        .padding(.horizontal, 16)
        .frame(height: 38)
        .background(theme.surface)
    }

    private func shortModelTag(_ modelID: String) -> String {
        switch modelID {
        case "qwen-image-2.1-turbo": return "Qwen-2.1"
        case "z-image-turbo": return "Z-Image"
        case "flux1-schnell-turbo": return "FLUX.1"
        default: return modelID
        }
    }

    private func compactBackendTag(_ raw: String) -> String {
        let l = raw.lowercased()
        if l.contains("ane") && l.contains("32l") { return "GPU+ANE 32L" }
        if l.contains("ane") && l.contains("30l") { return "GPU+ANE 30L" }
        if l.contains("ane") { return "GPU+ANE" }
        return "Metal GPU"
    }

    private func telemetryCell(_ text: String, weight: Font.Weight = .regular, color: Color) -> some View {
        Text(text)
            .font(.system(size: 10.5, weight: weight, design: .monospaced))
            .monospacedDigit()
            .foregroundStyle(color)
    }

    private var separatorDot: some View {
        Circle()
            .fill(theme.inkTertiary.opacity(0.45))
            .frame(width: 2.5, height: 2.5)
    }

    // MARK: Docked Bottom Composer Bar

    private var composerBar: some View {
        VStack(spacing: 10) {
            // Controls Row
            HStack(spacing: 8) {
                PrecisionSegmentedControl(
                    items: [
                        .init(value: "z-image-turbo", title: "Z-Image"),
                        .init(value: "qwen-image-2.1-turbo", title: "Qwen-2.1"),
                        .init(value: "flux1-schnell-turbo", title: "FLUX.1")
                    ],
                    selection: $store.selectedModelID,
                    theme: theme
                )

                PrecisionSegmentedControl(
                    items: [
                        .init(value: 512, title: "512"),
                        .init(value: 768, title: "768"),
                        .init(value: 1024, title: "1024")
                    ],
                    selection: $store.selectedSize,
                    theme: theme,
                    monospaced: true
                )

                PrecisionSegmentedControl(
                    items: [
                        .init(value: "fast", title: "Fast"),
                        .init(value: "balanced", title: "Balanced"),
                        .init(value: "exact", title: "Exact")
                    ],
                    selection: $store.selectedPresetID,
                    theme: theme
                )

                Spacer(minLength: 4)

                // Deterministic Seed Control
                HStack(spacing: 5) {
                    Text("SEED")
                        .font(.system(size: 9.5, weight: .semibold, design: .monospaced))
                        .tracking(0.6)
                        .foregroundStyle(theme.inkTertiary)

                    Group {
                        if isSnapshotRendering {
                            Text(store.seedText.isEmpty ? "Auto" : store.seedText)
                                .font(.system(size: 11, weight: .medium, design: .monospaced))
                                .monospacedDigit()
                                .foregroundStyle(theme.inkPrimary)
                                .frame(width: 78, alignment: .leading)
                        } else {
                            TextField("Auto", text: $store.seedText)
                                .textFieldStyle(.plain)
                                .font(.system(size: 11, weight: .medium, design: .monospaced))
                                .monospacedDigit()
                                .foregroundStyle(theme.inkPrimary)
                                .frame(width: 78)
                        }
                    }
                    .padding(.horizontal, 7)
                    .padding(.vertical, 4.5)
                    .background(theme.well)
                    .clipShape(RoundedRectangle(cornerRadius: 5, style: .continuous))
                    .overlay(
                        RoundedRectangle(cornerRadius: 5, style: .continuous)
                            .strokeBorder(theme.hairline, lineWidth: 0.75)
                    )

                    Button {
                        store.randomizeSeed()
                    } label: {
                        Image(systemName: "arrow.triangle.2.circlepath")
                            .font(.system(size: 11, weight: .medium))
                            .foregroundStyle(theme.inkSecondary)
                            .frame(width: 24, height: 24)
                            .background(theme.well)
                            .clipShape(RoundedRectangle(cornerRadius: 5, style: .continuous))
                            .overlay(
                                RoundedRectangle(cornerRadius: 5, style: .continuous)
                                    .strokeBorder(theme.hairline, lineWidth: 0.75)
                            )
                    }
                    .buttonStyle(.plain)
                    .help("Randomize deterministic seed")
                }
            }

            // Prompt Box + Solid Signal Terracotta Generate CTA
            HStack(alignment: .bottom, spacing: 10) {
                Group {
                    if isSnapshotRendering {
                        Text(store.promptText.isEmpty ? "Describe subject, lighting, lens, materials, and typography..." : store.promptText)
                            .font(.system(size: 12.5))
                            .lineSpacing(3)
                            .foregroundStyle(store.promptText.isEmpty ? theme.inkTertiary : theme.inkPrimary)
                            .lineLimit(3)
                            .frame(maxWidth: .infinity, minHeight: 46, alignment: .topLeading)
                    } else {
                        TextField(
                            "Describe subject, lighting, lens, materials, and typography...",
                            text: $store.promptText,
                            axis: .vertical
                        )
                        .textFieldStyle(.plain)
                        .font(.system(size: 12.5))
                        .lineSpacing(3)
                        .lineLimit(2...4)
                        .foregroundStyle(theme.inkPrimary)
                        .frame(maxWidth: .infinity, minHeight: 46, alignment: .topLeading)
                    }
                }
                .padding(.horizontal, 11)
                .padding(.vertical, 8.5)
                .background(theme.well)
                .clipShape(RoundedRectangle(cornerRadius: 7, style: .continuous))
                .overlay(
                    RoundedRectangle(cornerRadius: 7, style: .continuous)
                        .strokeBorder(theme.hairlineStrong, lineWidth: 0.85)
                )

                PrimaryTerracottaButton(
                    title: store.isBusyGenerating ? "Running" : "Generate",
                    symbol: store.isBusyGenerating ? nil : "play.fill",
                    shortcutHint: "⌘↵",
                    theme: theme,
                    isBusy: store.isBusyGenerating,
                    disabled: store.promptText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty,
                    verticalPadding: 11
                ) {
                    store.generateImage()
                }
            }
        }
        .padding(.horizontal, 16)
        .padding(.vertical, 12)
        .background(theme.surface)
    }
}

// MARK: - Studio Right Inspector (Pipeline Timeline, Step Timings & Hardware Pill)

struct StudioInspectorView: View {
    @ObservedObject var store: EngineStore
    let theme: InstrumentTheme

    private var telemetry: GenerationTelemetry? {
        store.activeStudioItem?.telemetry
    }

    var body: some View {
        SnapshotSafeScrollContainer {
            VStack(alignment: .leading, spacing: 14) {
                // Live Progress Section (when running)
                if store.isBusyGenerating {
                    VStack(alignment: .leading, spacing: 8) {
                        SectionEyebrow(text: "Live Execution", theme: theme)
                        VStack(alignment: .leading, spacing: 7) {
                            HStack {
                                Text(store.serverStatus.progress.stage.isEmpty ? "Executing" : store.serverStatus.progress.stage)
                                    .font(.system(size: 11.5, weight: .semibold))
                                    .foregroundStyle(theme.inkPrimary)
                                    .lineLimit(1)
                                Spacer()
                                Text("\(store.serverStatus.progress.percent)%")
                                    .font(.system(size: 11, weight: .semibold, design: .monospaced))
                                    .monospacedDigit()
                                    .foregroundStyle(theme.terracotta)
                            }
                            GeometryReader { geo in
                                ZStack(alignment: .leading) {
                                    RoundedRectangle(cornerRadius: 2.5).fill(theme.well)
                                    RoundedRectangle(cornerRadius: 2.5)
                                        .fill(theme.terracotta)
                                        .frame(width: geo.size.width * CGFloat(min(max(store.serverStatus.progress.percent, 0), 100)) / 100.0)
                                }
                            }
                            .frame(height: 5)
                        }
                        .padding(11)
                        .background(theme.surface)
                        .clipShape(RoundedRectangle(cornerRadius: 7, style: .continuous))
                        .overlay(
                            RoundedRectangle(cornerRadius: 7, style: .continuous)
                                .strokeBorder(theme.hairline, lineWidth: 0.85)
                        )
                    }
                }

                // Section 1: Active Pipeline Stages
                VStack(alignment: .leading, spacing: 10) {
                    HStack {
                        SectionEyebrow(text: "Pipeline Stages", theme: theme)
                        Spacer()
                        if let t = telemetry {
                            Text(String(format: "%.2fs total", t.totalSeconds))
                                .font(.system(size: 10.5, weight: .medium, design: .monospaced))
                                .monospacedDigit()
                                .foregroundStyle(theme.inkSecondary)
                        }
                    }

                    let total = max(telemetry?.totalSeconds ?? 1.0, 0.001)
                    VStack(spacing: 8) {
                        pipelineStageRow(
                            index: "01",
                            title: "NVMe Text Stream",
                            subtitle: "Read-only offload · 0 SSD writes",
                            seconds: telemetry?.textEncodeSeconds ?? 0,
                            fraction: (telemetry?.textEncodeSeconds ?? 0) / total,
                            tint: theme.sage
                        )
                        pipelineStageRow(
                            index: "02",
                            title: "DiT GPU + ANE",
                            subtitle: telemetry?.backendLabel ?? "Zero-copy IOSurface",
                            seconds: telemetry?.ditSeconds ?? 0,
                            fraction: (telemetry?.ditSeconds ?? 0) / total,
                            tint: theme.slate
                        )
                        pipelineStageRow(
                            index: "03",
                            title: "FP16 NHWC VAE",
                            subtitle: "Fused RMSNorm decode",
                            seconds: telemetry?.vaeSeconds ?? 0,
                            fraction: (telemetry?.vaeSeconds ?? 0) / total,
                            tint: theme.ochre
                        )
                    }
                }

                Rectangle()
                    .fill(theme.hairline)
                    .frame(height: 1)

                // Section 2: Per-Step Timing List
                VStack(alignment: .leading, spacing: 9) {
                    HStack {
                        SectionEyebrow(text: "Per-Step Timing", theme: theme)
                        Spacer()
                        if let t = telemetry, t.totalSteps > 0 {
                            Text("\(t.computedSteps)/\(t.totalSteps) computed")
                                .font(.system(size: 10, weight: .medium, design: .monospaced))
                                .monospacedDigit()
                                .foregroundStyle(theme.inkSecondary)
                        }
                    }

                    if let steps = telemetry?.perStepSeconds, !steps.isEmpty {
                        let maxStep = max(steps.max() ?? 1.0, 0.1)
                        VStack(spacing: 5.5) {
                            ForEach(Array(steps.enumerated()), id: \.offset) { idx, sec in
                                let isCached = sec < 0.05
                                HStack(spacing: 7) {
                                    Text(String(format: "S%02d", idx + 1))
                                        .font(.system(size: 10, weight: .medium, design: .monospaced))
                                        .monospacedDigit()
                                        .foregroundStyle(theme.inkTertiary)
                                        .frame(width: 24, alignment: .leading)

                                    GeometryReader { geo in
                                        ZStack(alignment: .leading) {
                                            RoundedRectangle(cornerRadius: 2)
                                                .fill(theme.well)
                                            if isCached {
                                                RoundedRectangle(cornerRadius: 2)
                                                    .fill(theme.sage.opacity(0.45))
                                                    .frame(width: 6)
                                            } else {
                                                RoundedRectangle(cornerRadius: 2)
                                                    .fill(theme.slate.opacity(0.82))
                                                    .frame(width: max(4, geo.size.width * CGFloat(sec / maxStep)))
                                            }
                                        }
                                    }
                                    .frame(height: 6)

                                    Text(isCached ? "CACHE" : String(format: "%.2fs", sec))
                                        .font(.system(size: 10, weight: .medium, design: .monospaced))
                                        .monospacedDigit()
                                        .foregroundStyle(isCached ? theme.sage : theme.inkPrimary)
                                        .frame(width: 44, alignment: .trailing)
                                }
                            }
                        }
                    } else {
                        Text("Step telemetry populates after synthesis.")
                            .font(.system(size: 11))
                            .foregroundStyle(theme.inkTertiary)
                    }
                }

                Rectangle()
                    .fill(theme.hairline)
                    .frame(height: 1)

                // Section 3: Quick Silicon & Nash Equilibrium Pill
                VStack(alignment: .leading, spacing: 9) {
                    SectionEyebrow(text: "Silicon Snapshot", theme: theme)

                    VStack(alignment: .leading, spacing: 8) {
                        HStack {
                            Image(systemName: "cpu")
                                .font(.system(size: 11.5, weight: .medium))
                                .foregroundStyle(theme.inkSecondary)
                            Text(store.effectiveChip.deviceName)
                                .font(.system(size: 12, weight: .semibold))
                                .foregroundStyle(theme.inkPrimary)
                                .lineLimit(1)
                            Spacer()
                            Text(store.effectiveChip.architecture)
                                .font(.system(size: 10, design: .monospaced))
                                .foregroundStyle(theme.inkTertiary)
                        }

                        if let profile = store.calibratedProfile {
                            let qkvANE = Int(round(profile.bf16QKVANEFrac * 100))
                            let ffnANE = Int(round(profile.bf16FFNANEFrac * 100))
                            HStack(spacing: 8) {
                                miniHardwareMetric("QKV ANE", "\(qkvANE)%", theme.ochre)
                                miniHardwareMetric("FFN ANE", "\(ffnANE)%", theme.ochre)
                                miniHardwareMetric("GPU BF16", String(format: "%.1f TF", profile.gpuBF16TFLOPS), theme.slate)
                            }
                        }

                        Button {
                            store.selectedWorkspace = .silicon
                        } label: {
                            HStack(spacing: 5) {
                                Text("Open Silicon Instrument")
                                    .font(.system(size: 11, weight: .medium))
                                Spacer()
                                Image(systemName: "arrow.up.right")
                                    .font(.system(size: 10, weight: .semibold))
                            }
                            .foregroundStyle(theme.inkSecondary)
                            .padding(.top, 2)
                        }
                        .buttonStyle(.plain)
                    }
                    .padding(11)
                    .background(theme.surface)
                    .clipShape(RoundedRectangle(cornerRadius: 7, style: .continuous))
                    .overlay(
                        RoundedRectangle(cornerRadius: 7, style: .continuous)
                            .strokeBorder(theme.hairline, lineWidth: 0.85)
                    )
                }
            }
            .padding(16)
        }
        .background(theme.sidebar.opacity(0.65))
    }

    private func pipelineStageRow(
        index: String,
        title: String,
        subtitle: String,
        seconds: Double,
        fraction: Double,
        tint: Color
    ) -> some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack(alignment: .firstTextBaseline, spacing: 6) {
                Text(index)
                    .font(.system(size: 9.5, weight: .semibold, design: .monospaced))
                    .foregroundStyle(theme.inkTertiary)
                Text(title)
                    .font(.system(size: 11.5, weight: .semibold))
                    .foregroundStyle(theme.inkPrimary)
                    .lineLimit(1)
                Spacer(minLength: 4)
                Text(String(format: "%.2fs", seconds))
                    .font(.system(size: 11, weight: .semibold, design: .monospaced))
                    .monospacedDigit()
                    .foregroundStyle(theme.inkPrimary)
            }

            Text(subtitle)
                .font(.system(size: 10.5))
                .foregroundStyle(theme.inkSecondary)
                .lineLimit(1)

            GeometryReader { geo in
                ZStack(alignment: .leading) {
                    RoundedRectangle(cornerRadius: 2)
                        .fill(theme.well)
                    RoundedRectangle(cornerRadius: 2)
                        .fill(tint)
                        .frame(width: max(3, geo.size.width * CGFloat(min(max(fraction, 0), 1))))
                }
            }
            .frame(height: 3.5)
        }
        .padding(10)
        .background(theme.surface)
        .clipShape(RoundedRectangle(cornerRadius: 7, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: 7, style: .continuous)
                .strokeBorder(theme.hairline, lineWidth: 0.85)
        )
    }

    private func miniHardwareMetric(_ label: String, _ value: String, _ tint: Color) -> some View {
        VStack(alignment: .leading, spacing: 2) {
            Text(label)
                .font(.system(size: 8.5, weight: .semibold, design: .monospaced))
                .foregroundStyle(theme.inkTertiary)
            Text(value)
                .font(.system(size: 11, weight: .semibold, design: .monospaced))
                .monospacedDigit()
                .foregroundStyle(tint)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(.horizontal, 7)
        .padding(.vertical, 5)
        .background(theme.well)
        .clipShape(RoundedRectangle(cornerRadius: 5, style: .continuous))
    }
}

// MARK: - 2. GALLERY WORKSPACE

struct GalleryView: View {
    @ObservedObject var store: EngineStore
    let theme: InstrumentTheme
    @Environment(\.isSnapshotRendering) private var isSnapshotRendering

    private let columns = [
        GridItem(.adaptive(minimum: 205, maximum: 280), spacing: 14)
    ]

    var body: some View {
        HStack(spacing: 0) {
            // Left: Filter Bar + 3-Column Adaptive Grid
            VStack(spacing: 0) {
                HStack(spacing: 10) {
                    HStack(spacing: 6) {
                        Image(systemName: "magnifyingglass")
                            .font(.system(size: 11.5))
                            .foregroundStyle(theme.inkTertiary)
                        if isSnapshotRendering {
                            Text(store.gallerySearchQuery.isEmpty ? "Filter prompts, seeds, resolutions..." : store.gallerySearchQuery)
                                .font(.system(size: 12))
                                .foregroundStyle(store.gallerySearchQuery.isEmpty ? theme.inkTertiary : theme.inkPrimary)
                                .frame(maxWidth: .infinity, alignment: .leading)
                        } else {
                            TextField("Filter prompts, seeds, resolutions...", text: $store.gallerySearchQuery)
                                .textFieldStyle(.plain)
                                .font(.system(size: 12))
                                .foregroundStyle(theme.inkPrimary)
                        }
                    }
                    .padding(.horizontal, 9)
                    .padding(.vertical, 6)
                    .background(theme.surface)
                    .clipShape(RoundedRectangle(cornerRadius: 6, style: .continuous))
                    .overlay(
                        RoundedRectangle(cornerRadius: 6, style: .continuous)
                            .strokeBorder(theme.hairline, lineWidth: 0.85)
                    )
                    .frame(maxWidth: 260)

                    PrecisionSegmentedControl(
                        items: [
                            .init(value: "all", title: "All"),
                            .init(value: "qwen-image-2.1-turbo", title: "Qwen-2.1"),
                            .init(value: "z-image-turbo", title: "Z-Image"),
                            .init(value: "flux1-schnell-turbo", title: "FLUX.1")
                        ],
                        selection: $store.galleryModelFilter,
                        theme: theme
                    )

                    Spacer()

                    SecondaryInstrumentButton(title: "Outputs Folder", symbol: "folder", theme: theme) {
                        store.openOutputsFolder()
                    }
                }
                .padding(.horizontal, 18)
                .padding(.vertical, 12)
                .background(theme.canvas)

                Rectangle()
                    .fill(theme.hairline)
                    .frame(height: 1)

                if store.filteredGalleryItems.isEmpty {
                    VStack(spacing: 10) {
                        Image(systemName: "square.grid.2x2")
                            .font(.system(size: 24, weight: .light))
                            .foregroundStyle(theme.inkTertiary)
                        Text("No Captures Found")
                            .font(.system(size: 14, weight: .semibold))
                            .foregroundStyle(theme.inkPrimary)
                        Text("Generated PNGs and JSON telemetry manifests from outputs/ appear here automatically.")
                            .font(.system(size: 12))
                            .foregroundStyle(theme.inkSecondary)
                    }
                    .frame(maxWidth: .infinity, maxHeight: .infinity)
                } else {
                    SnapshotSafeScrollContainer {
                        LazyVGrid(columns: columns, spacing: 14) {
                            ForEach(Array(store.filteredGalleryItems.prefix(isSnapshotRendering ? 9 : 200))) { item in
                                galleryTile(item)
                            }
                        }
                        .padding(18)
                    }
                }
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity)

            // Right: Selected Artwork Detail Inspector
            if let selected = store.selectedGalleryItem {
                Rectangle()
                    .fill(theme.hairline)
                    .frame(width: 1)

                galleryInspector(selected)
                    .frame(width: 304)
            }
        }
        .background(theme.canvas)
    }

    private func galleryTile(_ item: GalleryItem) -> some View {
        let isSelected = (store.selectedGalleryItem?.id == item.id)
        return Button {
            store.selectedGalleryItemID = item.id
        } label: {
            VStack(alignment: .leading, spacing: 8) {
                ZStack {
                    theme.well
                    if let img = store.loadImage(for: item) {
                        Image(nsImage: img)
                            .resizable()
                            .aspectRatio(contentMode: .fill)
                    } else {
                        Image(systemName: "photo")
                            .font(.system(size: 20, weight: .light))
                            .foregroundStyle(theme.inkTertiary)
                    }
                }
                .frame(height: 180)
                .clipShape(RoundedRectangle(cornerRadius: 5, style: .continuous))

                VStack(alignment: .leading, spacing: 4) {
                    Text(item.prompt)
                        .font(.system(size: 11.5, weight: .medium))
                        .foregroundStyle(theme.inkPrimary)
                        .lineLimit(1)

                    HStack(spacing: 6) {
                        Text(galleryModelShortTag(item.modelID))
                            .font(.system(size: 10, weight: .medium, design: .monospaced))
                            .foregroundStyle(theme.inkSecondary)
                            .lineLimit(1)
                        Spacer(minLength: 4)
                        Text("\(String(item.width))×\(String(item.height)) · \(String(format: "%.1fs", item.telemetry.totalSeconds))")
                            .font(.system(size: 10, weight: .medium, design: .monospaced))
                            .monospacedDigit()
                            .foregroundStyle(theme.inkTertiary)
                            .lineLimit(1)
                    }
                }
                .padding(.horizontal, 2)
            }
            .padding(8)
            .background(theme.surface)
            .clipShape(RoundedRectangle(cornerRadius: 8, style: .continuous))
            .overlay(
                RoundedRectangle(cornerRadius: 8, style: .continuous)
                    .strokeBorder(
                        isSelected ? theme.terracotta : theme.hairline,
                        lineWidth: isSelected ? 1.5 : 0.85
                    )
            )
        }
        .buttonStyle(.plain)
    }

    private func galleryInspector(_ item: GalleryItem) -> some View {
        SnapshotSafeScrollContainer {
            VStack(alignment: .leading, spacing: 14) {
                SectionEyebrow(text: "Capture Detail", theme: theme)

                if let img = store.loadImage(for: item) {
                    Image(nsImage: img)
                        .resizable()
                        .aspectRatio(contentMode: .fit)
                        .frame(maxWidth: .infinity, maxHeight: 240)
                        .clipShape(RoundedRectangle(cornerRadius: 6, style: .continuous))
                        .padding(5)
                        .background(theme.surface)
                        .clipShape(RoundedRectangle(cornerRadius: 8, style: .continuous))
                        .overlay(
                            RoundedRectangle(cornerRadius: 8, style: .continuous)
                                .strokeBorder(theme.hairline, lineWidth: 0.85)
                        )
                }

                // Actions
                VStack(spacing: 7) {
                    PrimaryTerracottaButton(
                        title: "Reuse in Studio",
                        symbol: "arrow.uturn.left",
                        theme: theme,
                        fullWidth: true
                    ) {
                        store.reuseInStudio(item)
                    }

                    HStack(spacing: 7) {
                        SecondaryInstrumentButton(title: "Finder", symbol: "folder", theme: theme, fullWidth: true) {
                            store.revealInFinder(item)
                        }

                        SecondaryInstrumentButton(title: "Copy Prompt", symbol: "doc.on.doc", theme: theme, fullWidth: true) {
                            store.copyText(item.prompt, label: "prompt")
                        }
                    }
                }

                Rectangle().fill(theme.hairline).frame(height: 1)

                VStack(alignment: .leading, spacing: 6) {
                    SectionEyebrow(text: "Prompt", theme: theme)
                    Text(item.prompt)
                        .font(.system(size: 11.5))
                        .lineSpacing(3)
                        .foregroundStyle(theme.inkPrimary)
                        .textSelection(.enabled)
                        .padding(10)
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .background(theme.surface)
                        .clipShape(RoundedRectangle(cornerRadius: 6, style: .continuous))
                        .overlay(
                            RoundedRectangle(cornerRadius: 6, style: .continuous)
                                .strokeBorder(theme.hairline, lineWidth: 0.75)
                        )
                }

                VStack(alignment: .leading, spacing: 7) {
                    SectionEyebrow(text: "Telemetry Manifest", theme: theme)
                    VStack(spacing: 6) {
                        specRow("Model", item.modelDisplayName)
                        specRow("Preset", item.presetID.capitalized)
                        specRow("Resolution", item.resolutionLabel)
                        specRow("Seed", String(item.seed))
                        specRow("Total", String(format: "%.2fs", item.telemetry.totalSeconds))
                        specRow("DiT / VAE", String(format: "%.2fs / %.2fs", item.telemetry.ditSeconds, item.telemetry.vaeSeconds))
                        specRow("Peak RAM", String(format: "%.2f GB", item.telemetry.peakMemoryGB))
                        specRow("Backend", item.telemetry.backendLabel)
                    }
                    .padding(11)
                    .background(theme.surface)
                    .clipShape(RoundedRectangle(cornerRadius: 7, style: .continuous))
                    .overlay(
                        RoundedRectangle(cornerRadius: 7, style: .continuous)
                            .strokeBorder(theme.hairline, lineWidth: 0.75)
                    )
                }
            }
            .padding(16)
        }
        .background(theme.sidebar.opacity(0.65))
    }

    private func galleryModelShortTag(_ modelID: String) -> String {
        switch modelID {
        case "qwen-image-2.1-turbo": return "Qwen-2.1"
        case "z-image-turbo": return "Z-Image"
        case "flux1-schnell-turbo": return "FLUX.1"
        default: return modelID
        }
    }

    private func specRow(_ key: String, _ val: String) -> some View {
        HStack(alignment: .firstTextBaseline) {
            Text(key)
                .font(.system(size: 10.5))
                .foregroundStyle(theme.inkSecondary)
            Spacer(minLength: 8)
            Text(val)
                .font(.system(size: 10.5, weight: .medium, design: .monospaced))
                .monospacedDigit()
                .foregroundStyle(theme.inkPrimary)
                .lineLimit(1)
                .truncationMode(.middle)
        }
    }
}

// MARK: - 3. SILICON WORKSPACE (Apple Silicon Hardware Instrument)

struct SiliconView: View {
    @ObservedObject var store: EngineStore
    let theme: InstrumentTheme

    private var chip: DetectedChipInfo { store.effectiveChip }
    private var profile: CalibratedChipProfile? { store.calibratedProfile }

    var body: some View {
        SnapshotSafeScrollContainer {
            VStack(alignment: .leading, spacing: 12) {
                heroSiliconHeader
                unifiedMemoryCard
                nashEquilibriumCard
            }
            .frame(maxWidth: 980, alignment: .leading)
            .padding(.horizontal, 24)
            .padding(.vertical, 14)
            .frame(maxWidth: .infinity, alignment: .center)
        }
        .background(theme.canvas)
    }

    // MARK: Hero Chip Specification Header

    private var heroSiliconHeader: some View {
        HairlineCard(theme: theme, padding: 16) {
            VStack(alignment: .leading, spacing: 12) {
                HStack(alignment: .top, spacing: 16) {
                    VStack(alignment: .leading, spacing: 5) {
                        SectionEyebrow(text: "Apple Silicon Hardware Instrument", theme: theme)
                        HStack(alignment: .firstTextBaseline, spacing: 10) {
                            Text(chip.deviceName)
                                .font(.system(size: 26, weight: .semibold))
                                .tracking(-0.5)
                                .foregroundStyle(theme.inkPrimary)

                            Text(chip.architecture)
                                .font(.system(size: 12, weight: .medium, design: .monospaced))
                                .foregroundStyle(theme.inkSecondary)
                                .padding(.horizontal, 7)
                                .padding(.vertical, 3)
                                .background(theme.well)
                                .clipShape(RoundedRectangle(cornerRadius: 4, style: .continuous))
                        }

                        HStack(spacing: 12) {
                            chipSpecPill("Unified Memory", String(format: "%.0f GB", max(chip.memoryGB, store.memory.totalGB)))
                            chipSpecPill("Tier", "M\(chip.generation > 0 ? String(chip.generation) : "?") \(chip.tier.capitalized)")
                            chipSpecPill("ANE Pipeline", profile?.aneFormatDisplay ?? (chip.prefersMIL ? "CoreML 9 MIL" : "NNv7 SRAM-Chunked"))
                            if let cal = profile {
                                chipSpecPill("Calibrated", String(format: "%.2fs probe", cal.calibrationSeconds))
                            }
                        }
                        .padding(.top, 2)
                    }

                    Spacer()

                    HStack(spacing: 8) {
                        SecondaryInstrumentButton(
                            title: "Refresh Telemetry",
                            symbol: "arrow.clockwise",
                            theme: theme
                        ) {
                            store.refreshAllNow()
                        }

                        PrimaryTerracottaButton(
                            title: store.isCalibrating ? "Calibrating..." : "Calibrate Silicon (4s)",
                            symbol: "dial.low",
                            theme: theme,
                            isBusy: store.isCalibrating
                        ) {
                            store.calibrateSilicon()
                        }
                    }
                }

                Rectangle().fill(theme.hairline).frame(height: 1)

                // 4 Architectural Capability Tiles
                HStack(spacing: 10) {
                    capabilityTile(
                        title: "Metal 4 GPU-NAX",
                        detail: chip.hasGPUNAX ? "Per-core Tensor Ops" : "SIMD FP16/BF16 GPU (M5+ NAX)",
                        active: chip.hasGPUNAX
                    )
                    capabilityTile(
                        title: "CoreML 9 MIL",
                        detail: chip.prefersMIL ? "Native INT8 ANE Program" : "NNv7 SRAM-Chunked Optimal",
                        active: chip.prefersMIL
                    )
                    capabilityTile(
                        title: "Zero-Copy IOSurface",
                        detail: "Shared MTLBuffer ↔ ANE Pool",
                        active: true
                    )
                    capabilityTile(
                        title: "Dual-ANE Ready",
                        detail: chip.hasDualANE ? "Dual 16-Core Concurrent" : "16-Core Single Cluster (M6+ Dual)",
                        active: chip.hasDualANE
                    )
                }
            }
        }
    }

    private func chipSpecPill(_ label: String, _ value: String) -> some View {
        HStack(spacing: 5) {
            Text(label)
                .font(.system(size: 11))
                .foregroundStyle(theme.inkTertiary)
            Text(value)
                .font(.system(size: 11, weight: .semibold, design: .monospaced))
                .monospacedDigit()
                .foregroundStyle(theme.inkPrimary)
        }
    }

    private func capabilityTile(title: String, detail: String, active: Bool) -> some View {
        VStack(alignment: .leading, spacing: 5) {
            HStack(spacing: 6) {
                Circle()
                    .fill(active ? theme.sage : theme.inkTertiary.opacity(0.45))
                    .frame(width: 6, height: 6)
                Text(title)
                    .font(.system(size: 11.5, weight: .semibold))
                    .foregroundStyle(active ? theme.inkPrimary : theme.inkSecondary)
                    .lineLimit(1)
            }
            Text(detail)
                .font(.system(size: 10.5))
                .foregroundStyle(theme.inkTertiary)
                .lineLimit(1)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(.horizontal, 11)
        .padding(.vertical, 9)
        .background(theme.well.opacity(active ? 0.72 : 0.45))
        .clipShape(RoundedRectangle(cornerRadius: 6, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: 6, style: .continuous)
                .strokeBorder(theme.hairline, lineWidth: 0.75)
        )
    }

    // MARK: Live Unified Memory Breakdown Card

    private var unifiedMemoryCard: some View {
        HairlineCard(theme: theme, padding: 16) {
            VStack(alignment: .leading, spacing: 12) {
                HStack(alignment: .firstTextBaseline) {
                    VStack(alignment: .leading, spacing: 3) {
                        SectionEyebrow(text: "Live Unified Memory · Mach VM", theme: theme)
                        HStack(alignment: .firstTextBaseline, spacing: 6) {
                            Text(String(format: "%.2f GB", store.memory.usedGB))
                                .font(.system(size: 22, weight: .semibold, design: .monospaced))
                                .monospacedDigit()
                                .foregroundStyle(theme.inkPrimary)
                            Text(String(format: "used of %.0f GB physical", store.memory.totalGB))
                                .font(.system(size: 12, design: .monospaced))
                                .monospacedDigit()
                                .foregroundStyle(theme.inkSecondary)
                        }
                    }

                    Spacer()

                    HStack(spacing: 8) {
                        MicroBadge(
                            label: store.memory.isZeroSwap
                                ? "Swap 0.00 GB · Zero-Swap"
                                : String(format: "Swap %.2f / %.1f GB", store.memory.swapUsedGB, store.memory.swapTotalGB),
                            tint: store.memory.isZeroSwap ? theme.sage : theme.ochre,
                            theme: theme,
                            dot: true
                        )
                        MicroBadge(
                            label: "Pressure: \(store.memory.pressure.rawValue)",
                            tint: theme.pressureColor(store.memory.pressure),
                            theme: theme,
                            dot: true
                        )
                    }
                }

                SegmentedMemoryTrack(memory: store.memory, theme: theme, height: 14)

                // 4-Column Tabular Breakdown
                HStack(spacing: 12) {
                    memoryStatColumn(
                        label: "Active",
                        gb: store.memory.activeGB,
                        total: store.memory.totalGB,
                        swatch: theme.slate
                    )
                    memoryStatColumn(
                        label: "Wired (Metal / OS)",
                        gb: store.memory.wiredGB,
                        total: store.memory.totalGB,
                        swatch: theme.ochre
                    )
                    memoryStatColumn(
                        label: "Compressed",
                        gb: store.memory.compressedGB,
                        total: store.memory.totalGB,
                        swatch: theme.terracotta
                    )
                    memoryStatColumn(
                        label: "Available",
                        gb: store.memory.availableGB,
                        total: store.memory.totalGB,
                        swatch: theme.sage
                    )
                }

                HStack {
                    Text("Mach Page Size: \(store.memory.pageSizeBytes / 1024) KB  ·  VM Swapouts: \(store.memory.swapouts)")
                        .font(.system(size: 10.5, design: .monospaced))
                        .monospacedDigit()
                        .foregroundStyle(theme.inkTertiary)
                    Spacer()
                    Text("Direct host_statistics64 + vm.swapusage (0 shell spawns)")
                        .font(.system(size: 10.5))
                        .foregroundStyle(theme.inkTertiary)
                }
            }
        }
    }

    private func memoryStatColumn(label: String, gb: Double, total: Double, swatch: Color) -> some View {
        let pct = total > 0 ? (gb / total) * 100.0 : 0.0
        return VStack(alignment: .leading, spacing: 4) {
            HStack(spacing: 5) {
                RoundedRectangle(cornerRadius: 1.5)
                    .fill(swatch)
                    .frame(width: 8, height: 8)
                Text(label)
                    .font(.system(size: 11, weight: .medium))
                    .foregroundStyle(theme.inkSecondary)
                    .lineLimit(1)
            }
            HStack(alignment: .firstTextBaseline, spacing: 5) {
                Text(String(format: "%.2f GB", gb))
                    .font(.system(size: 14, weight: .semibold, design: .monospaced))
                    .monospacedDigit()
                    .foregroundStyle(theme.inkPrimary)
                Text(String(format: "%.0f%%", pct))
                    .font(.system(size: 10.5, design: .monospaced))
                    .monospacedDigit()
                    .foregroundStyle(theme.inkTertiary)
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(.horizontal, 11)
        .padding(.vertical, 9)
        .background(theme.well.opacity(0.62))
        .clipShape(RoundedRectangle(cornerRadius: 6, style: .continuous))
    }

    // MARK: GPU ↔ ANE Nash Equilibrium Visualization Card

    private var nashEquilibriumCard: some View {
        HairlineCard(theme: theme, padding: 16) {
            VStack(alignment: .leading, spacing: 12) {
                HStack(alignment: .center) {
                    VStack(alignment: .leading, spacing: 3) {
                        SectionEyebrow(text: "GPU ↔ ANE Nash Equilibrium", theme: theme)
                        Text("Concurrent column-slice partitioning balancing Metal GPU and 16-Core Neural Engine completion time.")
                            .font(.system(size: 12))
                            .foregroundStyle(theme.inkSecondary)
                    }

                    Spacer()

                    PrecisionSegmentedControl(
                        items: [
                            .init(value: PrecisionMode.bf16, title: "BF16"),
                            .init(value: PrecisionMode.q8, title: "INT8 / Q8")
                        ],
                        selection: $store.precisionMode,
                        theme: theme,
                        monospaced: true
                    )
                }

                let qkvANE = profile?.qkvANEFraction(for: store.precisionMode) ?? 0.456
                let ffnANE = profile?.ffnANEFraction(for: store.precisionMode) ?? 0.536

                VStack(spacing: 12) {
                    nashSplitMeter(
                        title: "QKV Projection Partition",
                        subtitle: "Attention input channels split across Metal GPU & CoreML ANE",
                        aneFraction: qkvANE
                    )
                    nashSplitMeter(
                        title: "SwiGLU FFN Partition",
                        subtitle: "Gate / Up / Down MLP hidden width split across Metal GPU & CoreML ANE",
                        aneFraction: ffnANE
                    )
                }

                Rectangle().fill(theme.hairline).frame(height: 1)

                // 5 Measured TFLOPS Tiles
                HStack(spacing: 10) {
                    tflopsTile(
                        label: "GPU BF16",
                        value: profile.map { String(format: "%.2f", $0.gpuBF16TFLOPS) } ?? "--",
                        unit: "TFLOPS",
                        accent: theme.slate
                    )
                    tflopsTile(
                        label: "GPU Q8",
                        value: profile.map { String(format: "%.2f", $0.gpuQ8TFLOPS) } ?? "--",
                        unit: "TFLOPS",
                        accent: theme.slate
                    )
                    tflopsTile(
                        label: "ANE QKV",
                        value: profile.map { String(format: "%.2f", $0.aneQKVTFLOPS) } ?? "--",
                        unit: "TFLOPS",
                        accent: theme.ochre
                    )
                    tflopsTile(
                        label: "ANE FFN",
                        value: profile.map { String(format: "%.2f", $0.aneFFNTFLOPS) } ?? "--",
                        unit: "TFLOPS",
                        accent: theme.ochre
                    )
                    tflopsTile(
                        label: "Dual-ANE Ratio",
                        value: profile.map { String(format: "%.2f×", $0.dualANESpeedup) } ?? "1.00×",
                        unit: (profile?.enable512 ?? true) ? "512px ANE ON" : "512px GPU",
                        accent: (profile?.dualANERecommended ?? false) ? theme.sage : theme.inkSecondary
                    )
                }

                HStack {
                    Text("Profile Cache: ~/.cache/mlx-het-turbo/chip_profile.json")
                        .font(.system(size: 10.5, design: .monospaced))
                        .foregroundStyle(theme.inkTertiary)
                    Spacer()
                    HStack(spacing: 12) {
                        legendItem("Metal GPU", theme.slate)
                        legendItem("Apple Neural Engine", theme.ochre)
                    }
                }
            }
        }
    }

    private func nashSplitMeter(title: String, subtitle: String, aneFraction: Double) -> some View {
        let gpuFrac = max(0.05, min(0.95, 1.0 - aneFraction))
        let aneFrac = 1.0 - gpuFrac
        let gpuPct = String(format: "%.1f%%", gpuFrac * 100.0)
        let anePct = String(format: "%.1f%%", aneFrac * 100.0)

        return VStack(alignment: .leading, spacing: 6) {
            HStack(alignment: .firstTextBaseline) {
                Text(title)
                    .font(.system(size: 12, weight: .semibold))
                    .foregroundStyle(theme.inkPrimary)
                Text("— \(subtitle)")
                    .font(.system(size: 11))
                    .foregroundStyle(theme.inkTertiary)
                    .lineLimit(1)
                Spacer()
                HStack(spacing: 10) {
                    Text("GPU \(gpuPct)")
                        .font(.system(size: 11, weight: .semibold, design: .monospaced))
                        .monospacedDigit()
                        .foregroundStyle(theme.slate)
                    Text("ANE \(anePct)")
                        .font(.system(size: 11, weight: .semibold, design: .monospaced))
                        .monospacedDigit()
                        .foregroundStyle(theme.ochre)
                }
            }

            GeometryReader { geo in
                let gap: CGFloat = 3
                let usable = max(geo.size.width - gap, 10)
                let gpuW = usable * CGFloat(gpuFrac)
                let aneW = usable * CGFloat(aneFrac)

                HStack(spacing: gap) {
                    ZStack(alignment: .leading) {
                        RoundedRectangle(cornerRadius: 4.5, style: .continuous)
                            .fill(theme.slate)
                        if gpuW > 90 {
                            Text("METAL GPU · \(gpuPct)")
                                .font(.system(size: 9.5, weight: .semibold, design: .monospaced))
                                .monospacedDigit()
                                .foregroundStyle(.white.opacity(0.95))
                                .padding(.leading, 9)
                        }
                    }
                    .frame(width: gpuW)

                    ZStack(alignment: .trailing) {
                        RoundedRectangle(cornerRadius: 4.5, style: .continuous)
                            .fill(theme.ochre)
                        if aneW > 90 {
                            Text("ANE · \(anePct)")
                                .font(.system(size: 9.5, weight: .semibold, design: .monospaced))
                                .monospacedDigit()
                                .foregroundStyle(.white.opacity(0.95))
                                .padding(.trailing, 9)
                        }
                    }
                    .frame(width: aneW)
                }
            }
            .frame(height: 24)
        }
    }

    private func tflopsTile(label: String, value: String, unit: String, accent: Color) -> some View {
        VStack(alignment: .leading, spacing: 6) {
            RoundedRectangle(cornerRadius: 1)
                .fill(accent)
                .frame(width: 22, height: 2.5)

            Text(label)
                .font(.system(size: 10, weight: .semibold))
                .tracking(0.5)
                .textCase(.uppercase)
                .foregroundStyle(theme.inkSecondary)

            Text(value)
                .font(.system(size: 20, weight: .semibold, design: .monospaced))
                .monospacedDigit()
                .foregroundStyle(theme.inkPrimary)

            Text(unit)
                .font(.system(size: 10, weight: .medium, design: .monospaced))
                .foregroundStyle(theme.inkTertiary)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(12)
        .background(theme.well.opacity(0.58))
        .clipShape(RoundedRectangle(cornerRadius: 6.5, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: 6.5, style: .continuous)
                .strokeBorder(theme.hairline, lineWidth: 0.75)
        )
    }

    private func legendItem(_ title: String, _ tint: Color) -> some View {
        HStack(spacing: 5) {
            RoundedRectangle(cornerRadius: 1.5)
                .fill(tint)
                .frame(width: 8, height: 8)
            Text(title)
                .font(.system(size: 10.5))
                .foregroundStyle(theme.inkSecondary)
        }
    }
}

// MARK: - Segmented Memory Bar Component

struct SegmentedMemoryTrack: View {
    let memory: MachMemorySnapshot
    let theme: InstrumentTheme
    var height: CGFloat = 12

    var body: some View {
        GeometryReader { geo in
            let w = geo.size.width
            let activeW = w * CGFloat(memory.activeFraction)
            let wiredW = w * CGFloat(memory.wiredFraction)
            let compW = w * CGFloat(memory.compressedFraction)

            ZStack(alignment: .leading) {
                RoundedRectangle(cornerRadius: height / 3.2, style: .continuous)
                    .fill(theme.well)

                HStack(spacing: 1.5) {
                    if activeW > 1 {
                        Rectangle()
                            .fill(theme.slate)
                            .frame(width: activeW)
                    }
                    if wiredW > 1 {
                        Rectangle()
                            .fill(theme.ochre)
                            .frame(width: wiredW)
                    }
                    if compW > 1 {
                        Rectangle()
                            .fill(theme.terracotta)
                            .frame(width: compW)
                    }
                }
                .clipShape(RoundedRectangle(cornerRadius: height / 3.2, style: .continuous))
            }
        }
        .frame(height: height)
    }
}

// MARK: - 4. RUNTIME WORKSPACE

struct RuntimeView: View {
    @ObservedObject var store: EngineStore
    let theme: InstrumentTheme

    var body: some View {
        SnapshotSafeScrollContainer {
            VStack(alignment: .leading, spacing: 16) {
                engineServerCard
                registeredModelsCard
                integrationCardsRow
            }
            .frame(maxWidth: 980, alignment: .leading)
            .padding(.horizontal, 26)
            .padding(.vertical, 18)
            .frame(maxWidth: .infinity, alignment: .center)
        }
        .background(theme.canvas)
    }

    // MARK: Engine Server Card

    private var engineServerCard: some View {
        HairlineCard(theme: theme, padding: 20) {
            VStack(alignment: .leading, spacing: 14) {
                HStack(alignment: .top) {
                    VStack(alignment: .leading, spacing: 4) {
                        SectionEyebrow(text: "Local Inference Engine", theme: theme)
                        HStack(spacing: 10) {
                            Text("127.0.0.1:8088")
                                .font(.system(size: 20, weight: .semibold, design: .monospaced))
                                .monospacedDigit()
                                .foregroundStyle(theme.inkPrimary)

                            MicroBadge(
                                label: store.engineStateLabel,
                                tint: store.isServerOnline ? theme.sage : theme.inkSecondary,
                                theme: theme,
                                dot: true
                            )
                        }
                        Text(store.serverStatus.detail)
                            .font(.system(size: 12))
                            .foregroundStyle(theme.inkSecondary)
                    }

                    Spacer()

                    HStack(spacing: 8) {
                        if store.isServerOnline {
                            SecondaryInstrumentButton(
                                title: "Open Web Studio",
                                symbol: "arrow.up.right",
                                theme: theme
                            ) {
                                store.openWebStudio()
                            }

                            SecondaryInstrumentButton(
                                title: store.isStoppingServer ? "Stopping..." : "Stop Server",
                                symbol: "stop.fill",
                                theme: theme,
                                disabled: store.isStoppingServer
                            ) {
                                store.stopServer()
                            }
                        } else {
                            PrimaryTerracottaButton(
                                title: store.isStartingServer ? "Starting..." : "Start Server",
                                symbol: "play.fill",
                                theme: theme,
                                isBusy: store.isStartingServer
                            ) {
                                store.startServer()
                            }
                        }
                    }
                }

                Rectangle().fill(theme.hairline).frame(height: 1)

                HStack(spacing: 18) {
                    runtimeMeta("Workspace Root", store.repoRoot?.path ?? "Not Resolved")
                    Spacer()
                    runtimeMeta("Executable", store.mcpCommandPath)
                }
            }
        }
    }

    private func runtimeMeta(_ label: String, _ value: String) -> some View {
        HStack(spacing: 6) {
            Text(label)
                .font(.system(size: 10.5))
                .foregroundStyle(theme.inkTertiary)
            Text(value)
                .font(.system(size: 10.5, weight: .medium, design: .monospaced))
                .foregroundStyle(theme.inkSecondary)
                .lineLimit(1)
                .truncationMode(.middle)
        }
    }

    // MARK: Registered Models Table Card

    private var registeredModelsCard: some View {
        HairlineCard(theme: theme, padding: 20) {
            VStack(alignment: .leading, spacing: 14) {
                HStack {
                    VStack(alignment: .leading, spacing: 2) {
                        SectionEyebrow(text: "Registered Models", theme: theme)
                        Text("Auto-discovers local models/, custom folders, and ~/.cache/huggingface/hub without duplicate downloads.")
                            .font(.system(size: 12))
                            .foregroundStyle(theme.inkSecondary)
                    }
                    Spacer()
                    SecondaryInstrumentButton(
                        title: "Models Folder...",
                        symbol: "folder",
                        theme: theme
                    ) {
                        store.chooseCustomModelsFolder()
                    }
                    if store.serverStatus.activeModel != nil && store.isServerOnline {
                        SecondaryInstrumentButton(
                            title: "Unload & Free RAM",
                            symbol: "memorychip",
                            theme: theme,
                            disabled: store.isMutatingModel
                        ) {
                            store.unloadModel()
                        }
                    }
                }

                if let customDir = store.customModelsDir {
                    HStack(spacing: 8) {
                        Image(systemName: "folder.fill")
                            .font(.system(size: 10.5))
                            .foregroundStyle(theme.inkSecondary)
                        Text("Custom models folder: \(customDir)")
                            .font(.system(size: 10.5, design: .monospaced))
                            .foregroundStyle(theme.inkSecondary)
                            .lineLimit(1)
                            .truncationMode(.middle)
                        Spacer()
                        Button("Reset") {
                            store.clearCustomModelsFolder()
                        }
                        .buttonStyle(.plain)
                        .font(.system(size: 10.5, weight: .medium))
                        .foregroundStyle(theme.terracotta)
                    }
                    .padding(.horizontal, 10)
                    .padding(.vertical, 6)
                    .background(
                        RoundedRectangle(cornerRadius: 6, style: .continuous)
                            .fill(theme.well)
                    )
                }

                VStack(spacing: 0) {
                    // Header Row
                    HStack(spacing: 12) {
                        Text("MODEL")
                            .frame(maxWidth: .infinity, alignment: .leading)
                        Text("PARAMETERS")
                            .frame(width: 176, alignment: .leading)
                        Text("DISK")
                            .frame(width: 100, alignment: .leading)
                        Text("ANE CACHE")
                            .frame(width: 104, alignment: .leading)
                        Text("RESIDENCY")
                            .frame(width: 100, alignment: .trailing)
                    }
                    .font(.system(size: 9.5, weight: .semibold, design: .monospaced))
                    .tracking(0.6)
                    .foregroundStyle(theme.inkTertiary)
                    .padding(.horizontal, 12)
                    .padding(.vertical, 8)
                    .background(theme.well)

                    ForEach(store.models) { model in
                        Rectangle().fill(theme.hairline).frame(height: 1)

                        HStack(spacing: 12) {
                            VStack(alignment: .leading, spacing: 2) {
                                Text(model.name)
                                    .font(.system(size: 12.5, weight: .semibold))
                                    .foregroundStyle(theme.inkPrimary)
                                Text(model.tagline)
                                    .font(.system(size: 11))
                                    .foregroundStyle(theme.inkSecondary)
                                    .lineLimit(1)
                            }
                            .frame(maxWidth: .infinity, alignment: .leading)

                            Text(model.parameters)
                                .font(.system(size: 10.5, design: .monospaced))
                                .foregroundStyle(theme.inkSecondary)
                                .lineLimit(1)
                                .frame(width: 176, alignment: .leading)

                            MicroBadge(
                                label: model.diskStatusLabel,
                                tint: model.downloaded ? theme.sage : theme.inkTertiary,
                                theme: theme,
                                dot: model.downloaded
                            )
                            .help(model.modelPath ?? "Checks models/, MLX_HET_TURBO_MODELS_DIR, and ~/.cache/huggingface/hub")
                            .frame(width: 100, alignment: .leading)

                            MicroBadge(
                                label: model.aneCacheStatus.rawValue,
                                tint: aneBadgeColor(model.aneCacheStatus),
                                theme: theme
                            )
                            .frame(width: 104, alignment: .leading)

                            HStack {
                                Spacer()
                                if model.active && store.isServerOnline {
                                    SecondaryInstrumentButton(
                                        title: "Unload",
                                        theme: theme,
                                        disabled: store.isMutatingModel
                                    ) {
                                        store.unloadModel()
                                    }
                                } else {
                                    SecondaryInstrumentButton(
                                        title: "Load",
                                        theme: theme,
                                        disabled: !model.downloaded || !store.isServerOnline || store.isMutatingModel
                                    ) {
                                        store.loadModel(model.id)
                                    }
                                }
                            }
                            .frame(width: 100, alignment: .trailing)
                        }
                        .padding(.horizontal, 12)
                        .padding(.vertical, 11)
                    }
                }
                .clipShape(RoundedRectangle(cornerRadius: 6, style: .continuous))
                .overlay(
                    RoundedRectangle(cornerRadius: 6, style: .continuous)
                        .strokeBorder(theme.hairline, lineWidth: 0.85)
                )
            }
        }
    }

    private func aneBadgeColor(_ status: ANECacheStatus) -> Color {
        switch status {
        case .mil: return theme.sage
        case .nnv7: return theme.ochre
        case .gpuOnly: return theme.slate
        case .notCompiled: return theme.inkTertiary
        }
    }

    // MARK: Developer Integration Cards (OpenAI API + Native stdio MCP)

    private var integrationCardsRow: some View {
        HStack(alignment: .top, spacing: 16) {
            HairlineCard(theme: theme, padding: 18) {
                VStack(alignment: .leading, spacing: 11) {
                    HStack {
                        VStack(alignment: .leading, spacing: 2) {
                            SectionEyebrow(text: "OpenAI Compatible API", theme: theme)
                            Text(store.openAIBaseURLString)
                                .font(.system(size: 12.5, weight: .semibold, design: .monospaced))
                                .foregroundStyle(theme.inkPrimary)
                        }
                        Spacer()
                        SecondaryInstrumentButton(title: "Copy URL", symbol: "doc.on.doc", theme: theme) {
                            store.copyText(store.openAIBaseURLString, label: "OpenAI base URL")
                        }
                    }

                    Text(store.openAICurlSnippet)
                        .font(.system(size: 10, design: .monospaced))
                        .foregroundStyle(theme.inkSecondary)
                        .textSelection(.enabled)
                        .padding(11)
                        .frame(maxWidth: .infinity, minHeight: 118, alignment: .topLeading)
                        .background(theme.well)
                        .clipShape(RoundedRectangle(cornerRadius: 6, style: .continuous))

                    HStack {
                        Text("Compatible with Open WebUI, Cherry Studio, and LobeChat.")
                            .font(.system(size: 10.5))
                            .foregroundStyle(theme.inkTertiary)
                        Spacer()
                        Button("Copy curl") {
                            store.copyText(store.openAICurlSnippet, label: "curl snippet")
                        }
                        .buttonStyle(.plain)
                        .font(.system(size: 11, weight: .medium))
                        .foregroundStyle(theme.terracotta)
                    }
                }
            }
            .frame(maxWidth: .infinity)

            HairlineCard(theme: theme, padding: 18) {
                VStack(alignment: .leading, spacing: 11) {
                    HStack {
                        VStack(alignment: .leading, spacing: 2) {
                            SectionEyebrow(text: "Native stdio MCP Server", theme: theme)
                            Text("Claude Desktop / Cursor / Windsurf")
                                .font(.system(size: 12.5, weight: .semibold))
                                .foregroundStyle(theme.inkPrimary)
                        }
                        Spacer()
                        SecondaryInstrumentButton(title: "Copy JSON", symbol: "doc.on.doc", theme: theme) {
                            store.copyText(store.mcpConfigJSON, label: "MCP config JSON")
                        }
                    }

                    Text(store.mcpConfigJSON)
                        .font(.system(size: 10, design: .monospaced))
                        .foregroundStyle(theme.inkSecondary)
                        .textSelection(.enabled)
                        .padding(11)
                        .frame(maxWidth: .infinity, minHeight: 118, alignment: .topLeading)
                        .background(theme.well)
                        .clipShape(RoundedRectangle(cornerRadius: 6, style: .continuous))

                    Text("Auto-resolved to your local virtual environment binary.")
                        .font(.system(size: 10.5))
                        .foregroundStyle(theme.inkTertiary)
                }
            }
            .frame(maxWidth: .infinity)
        }
    }
}
