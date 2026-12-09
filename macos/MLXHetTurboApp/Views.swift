import AppKit
import SwiftUI
import UniformTypeIdentifiers

// MARK: - Snapshot Rendering Environment Key (Pure SwiftUI Mode for ImageRenderer)

private struct SnapshotRenderingKey: EnvironmentKey {
    static let defaultValue: Bool = false
}

extension EnvironmentValues {
    var isSnapshotRendering: Bool {
        get { self[SnapshotRenderingKey.self] }
        set { self[SnapshotRenderingKey.self] = newValue }
    }
}

// MARK: - AppKit Window Minimum Size & Chrome Enforcer

struct WindowBoundsEnforcer: NSViewRepresentable {
    let minContentSize: CGSize

    func makeNSView(context: Context) -> NSView {
        let view = WindowConfigNSView()
        view.targetMinSize = minContentSize
        return view
    }

    func updateNSView(_ nsView: NSView, context: Context) {
        if let cfgView = nsView as? WindowConfigNSView {
            cfgView.targetMinSize = minContentSize
            cfgView.applyWindowConfiguration()
        }
    }

    private final class WindowConfigNSView: NSView {
        var targetMinSize: CGSize = CGSize(width: 960, height: 640)

        override func viewDidMoveToWindow() {
            super.viewDidMoveToWindow()
            applyWindowConfiguration()
        }

        func applyWindowConfiguration() {
            guard let window else { return }
            let minNSSize = NSSize(width: targetMinSize.width, height: targetMinSize.height)
            if window.contentMinSize != minNSSize {
                window.contentMinSize = minNSSize
            }
            let minFrameSize = window.frameRect(
                forContentRect: NSRect(origin: .zero, size: minNSSize)
            ).size
            if window.minSize != minFrameSize {
                window.minSize = minFrameSize
            }
            window.titleVisibility = .hidden
            window.titlebarAppearsTransparent = true
            window.isMovableByWindowBackground = false
        }
    }
}

// MARK: - Native AppKit Pointing-Hand Cursor Modifier (Leak-Free & Pass-Through)

private struct PointingHandCursorOverlay: NSViewRepresentable {
    func makeNSView(context: Context) -> NSView {
        CursorPassThroughNSView()
    }

    func updateNSView(_ nsView: NSView, context: Context) {
        nsView.window?.invalidateCursorRects(for: nsView)
    }

    private final class CursorPassThroughNSView: NSView {
        private var trackingArea: NSTrackingArea?

        override func hitTest(_ point: NSPoint) -> NSView? {
            nil
        }

        override func updateTrackingAreas() {
            super.updateTrackingAreas()
            if let existing = trackingArea {
                removeTrackingArea(existing)
            }
            let area = NSTrackingArea(
                rect: .zero,
                options: [.cursorUpdate, .activeInKeyWindow, .inVisibleRect],
                owner: self,
                userInfo: nil
            )
            addTrackingArea(area)
            trackingArea = area
        }

        override func cursorUpdate(with event: NSEvent) {
            NSCursor.pointingHand.set()
        }

        override func resetCursorRects() {
            super.resetCursorRects()
            addCursorRect(bounds, cursor: .pointingHand)
        }
    }
}

private struct InteractiveCursorModifier: ViewModifier {
    @Environment(\.isSnapshotRendering) private var isSnapshotRendering
    let enabled: Bool

    func body(content: Content) -> some View {
        if isSnapshotRendering || !enabled {
            content
        } else {
            content.overlay(PointingHandCursorOverlay().allowsHitTesting(false))
        }
    }
}

extension View {
    func pointingHandCursor(_ enabled: Bool = true) -> some View {
        modifier(InteractiveCursorModifier(enabled: enabled))
    }
}

// MARK: - Tactile Spring Button Style

struct TactilePressButtonStyle: ButtonStyle {
    var pressedScale: CGFloat = 0.978

    func makeBody(configuration: Configuration) -> some View {
        configuration.label
            .scaleEffect(configuration.isPressed ? pressedScale : 1.0)
            .opacity(configuration.isPressed ? 0.92 : 1.0)
            .animation(.spring(response: 0.2, dampingFraction: 0.76), value: configuration.isPressed)
    }
}

// MARK: - Design Tokens & Warm Alabaster Atelier Theme

enum DS {
    static let minWindowWidth: CGFloat = 960
    static let minWindowHeight: CGFloat = 640
    static let railWidth: CGFloat = 208

    enum Space {
        static let xs: CGFloat = 4
        static let sm: CGFloat = 8
        static let md: CGFloat = 12
        static let lg: CGFloat = 16
        static let xl: CGFloat = 24
        static let xxl: CGFloat = 32
        static let maxDocumentWidth: CGFloat = 880
    }

    enum Motion {
        static let tabSpring = Animation.spring(response: 0.30, dampingFraction: 0.84)
        static let panelSpring = Animation.spring(response: 0.34, dampingFraction: 0.86)
        static let quickSpring = Animation.spring(response: 0.22, dampingFraction: 0.80)
    }
}

struct InstrumentTheme: Sendable {
    let isDark: Bool

    init(colorScheme: ColorScheme) {
        self.isDark = (colorScheme == .dark)
    }

    // Archival Gallery Paper (Light) / Darkroom Obsidian (Dark)
    var canvas: Color {
        isDark ? Color(hex: 0x10100F) : Color(hex: 0xF5F3EE)
    }

    var rail: Color {
        isDark ? Color(hex: 0x151513) : Color(hex: 0xECE9E1)
    }

    var surface: Color {
        isDark ? Color(hex: 0x1C1C19) : Color(hex: 0xFFFFFF)
    }

    var surfaceElevated: Color {
        isDark ? Color(hex: 0x22221E) : Color(hex: 0xFFFFFF)
    }

    var bezelTray: Color {
        isDark ? Color(hex: 0x141412) : Color(hex: 0xEAE7DF)
    }

    var well: Color {
        isDark ? Color(hex: 0x252521) : Color(hex: 0xEFECE5)
    }

    var hoverFill: Color {
        isDark
            ? Color(red: 244 / 255, green: 242 / 255, blue: 236 / 255, opacity: 0.06)
            : Color(red: 24 / 255, green: 23 / 255, blue: 21 / 255, opacity: 0.048)
    }

    var hoverFillStrong: Color {
        isDark
            ? Color(red: 244 / 255, green: 242 / 255, blue: 236 / 255, opacity: 0.10)
            : Color(red: 24 / 255, green: 23 / 255, blue: 21 / 255, opacity: 0.08)
    }

    var inkPrimary: Color {
        isDark ? Color(hex: 0xF3F1EB) : Color(hex: 0x181715)
    }

    var inkSecondary: Color {
        isDark ? Color(hex: 0x96938A) : Color(hex: 0x67645C)
    }

    var inkTertiary: Color {
        isDark ? Color(hex: 0x64625A) : Color(hex: 0x98948A)
    }

    var hairline: Color {
        isDark
            ? Color(red: 243 / 255, green: 241 / 255, blue: 235 / 255, opacity: 0.075)
            : Color(red: 24 / 255, green: 23 / 255, blue: 21 / 255, opacity: 0.075)
    }

    var hairlineStrong: Color {
        isDark
            ? Color(red: 243 / 255, green: 241 / 255, blue: 235 / 255, opacity: 0.14)
            : Color(red: 24 / 255, green: 23 / 255, blue: 21 / 255, opacity: 0.13)
    }

    // Signature Focal Accent: Leica / Braun Vermilion
    var terracotta: Color {
        isDark ? Color(hex: 0xD9573C) : Color(hex: 0xC94A30)
    }

    var sage: Color {
        isDark ? Color(hex: 0x52A379) : Color(hex: 0x2F7350)
    }

    var slate: Color {
        isDark ? Color(hex: 0x6794BD) : Color(hex: 0x3C6890)
    }

    var ochre: Color {
        isDark ? Color(hex: 0xD49535) : Color(hex: 0xB37418)
    }

    var crimson: Color {
        isDark ? Color(hex: 0xDC5E52) : Color(hex: 0xB5382C)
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

// MARK: - Brand Mark (Minimalist Optical Aperture × Dual Compute Core)

struct BrandMarkView: View {
    let theme: InstrumentTheme
    var size: CGFloat = 22

    var body: some View {
        Canvas { context, canvasSize in
            let s = min(canvasSize.width, canvasSize.height)
            let u = s / 22.0

            let outer = RoundedRectangle(cornerRadius: 5.5 * u, style: .continuous)
                .path(in: CGRect(x: 0.5 * u, y: 0.5 * u, width: 21 * u, height: 21 * u))
            context.fill(outer, with: .color(theme.isDark ? Color(hex: 0x242420) : Color(hex: 0x191816)))

            let leftPillar = RoundedRectangle(cornerRadius: 1.4 * u, style: .continuous)
                .path(in: CGRect(x: 5.2 * u, y: 5.2 * u, width: 4.2 * u, height: 11.6 * u))
            context.fill(leftPillar, with: .color(Color(hex: 0xF5F3EE).opacity(0.94)))

            let topBlock = RoundedRectangle(cornerRadius: 1.4 * u, style: .continuous)
                .path(in: CGRect(x: 11.2 * u, y: 5.2 * u, width: 5.6 * u, height: 4.8 * u))
            context.fill(topBlock, with: .color(Color(hex: 0xF5F3EE).opacity(0.52)))

            let accentBlock = RoundedRectangle(cornerRadius: 1.4 * u, style: .continuous)
                .path(in: CGRect(x: 11.2 * u, y: 11.8 * u, width: 5.6 * u, height: 5.0 * u))
            context.fill(accentBlock, with: .color(Color(hex: 0xD14E34)))
        }
        .frame(width: size, height: size)
    }
}

// MARK: - Snapshot-Safe Scroll Container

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

// MARK: - Clean Hairline Panel (Without Thick Outer Bezel)

struct AtelierPanel<Content: View>: View {
    let theme: InstrumentTheme
    var padding: CGFloat = 22
    var cornerRadius: CGFloat = 15
    @ViewBuilder let content: Content

    var body: some View {
        content
            .padding(padding)
            .background(theme.surface)
            .clipShape(RoundedRectangle(cornerRadius: cornerRadius, style: .continuous))
            .overlay(
                RoundedRectangle(cornerRadius: cornerRadius, style: .continuous)
                    .strokeBorder(theme.hairline, lineWidth: 0.8)
            )
            .shadow(
                color: .black.opacity(theme.isDark ? 0.22 : 0.025),
                radius: 8,
                y: 2
            )
    }
}

// MARK: - Spring-Animated Sliding Segmented Control (Full Hit Box + Hover + Pointer)

struct SlidingSegmentedControl<Option: Hashable>: View {
    struct Item: Identifiable {
        let value: Option
        let title: String
        var symbol: String? = nil
        var id: Option { value }
    }

    let items: [Item]
    @Binding var selection: Option
    let theme: InstrumentTheme
    var monospaced: Bool = false
    var expandEqually: Bool = false
    var itemPaddingH: CGFloat = 10.5

    @Namespace private var thumbNamespace
    @State private var hoveredID: Option?

    var body: some View {
        HStack(spacing: 2) {
            ForEach(items) { item in
                let isSelected = (selection == item.value)
                let isHovered = (hoveredID == item.value)

                Button {
                    withAnimation(DS.Motion.quickSpring) {
                        selection = item.value
                    }
                } label: {
                    HStack(spacing: 5) {
                        if let symbol = item.symbol {
                            Image(systemName: symbol)
                                .font(.system(size: 11, weight: isSelected ? .semibold : .medium))
                        }
                        Text(item.title)
                            .font(
                                monospaced
                                    ? .system(size: 11.5, weight: isSelected ? .semibold : .medium, design: .monospaced)
                                    : .system(size: 12, weight: isSelected ? .semibold : .medium)
                            )
                            .monospacedDigit()
                            .lineLimit(1)
                    }
                    .foregroundStyle(
                        isSelected
                            ? theme.inkPrimary
                            : (isHovered ? theme.inkPrimary.opacity(0.85) : theme.inkSecondary)
                    )
                    .frame(maxWidth: expandEqually ? .infinity : nil)
                        .padding(.horizontal, itemPaddingH)
                        .frame(height: 27)
                        .contentShape(RoundedRectangle(cornerRadius: 7, style: .continuous))
                        .background {
                            if isSelected {
                                RoundedRectangle(cornerRadius: 7, style: .continuous)
                                    .fill(theme.surfaceElevated)
                                    .overlay(
                                        RoundedRectangle(cornerRadius: 7, style: .continuous)
                                            .strokeBorder(theme.hairlineStrong, lineWidth: 0.65)
                                    )
                                    .shadow(
                                        color: .black.opacity(theme.isDark ? 0.25 : 0.05),
                                        radius: 2.5,
                                        y: 1
                                    )
                                    .matchedGeometryEffect(id: "SegmentThumb", in: thumbNamespace)
                            } else if isHovered {
                                RoundedRectangle(cornerRadius: 7, style: .continuous)
                                    .fill(theme.hoverFill)
                            }
                        }
                }
                .buttonStyle(TactilePressButtonStyle(pressedScale: 0.97))
                .pointingHandCursor()
                .onHover { hovering in
                    withAnimation(.easeOut(duration: 0.12)) {
                        if hovering {
                            hoveredID = item.value
                        } else if hoveredID == item.value {
                            hoveredID = nil
                        }
                    }
                }
            }
        }
        .padding(3)
        .background(theme.well)
        .clipShape(RoundedRectangle(cornerRadius: 9.5, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: 9.5, style: .continuous)
                .strokeBorder(theme.hairline, lineWidth: 0.75)
        )
    }
}

// MARK: - Interactive Buttons (Full Hit Target, Hover State, Press Physics, Pointer Cursor)

struct AtelierIconButton: View {
    let symbol: String
    let tooltip: String
    let theme: InstrumentTheme
    var isActive: Bool = false
    var isDestructive: Bool = false
    var disabled: Bool = false
    var size: CGFloat = 31
    let action: () -> Void

    @State private var isHovered: Bool = false

    var body: some View {
        Button(action: action) {
            Image(systemName: symbol)
                .font(.system(size: 12.5, weight: isActive ? .semibold : .medium))
                .foregroundStyle(foregroundColor)
                .frame(width: size, height: size)
                .contentShape(RoundedRectangle(cornerRadius: 8, style: .continuous))
                .background(backgroundFill)
                .clipShape(RoundedRectangle(cornerRadius: 8, style: .continuous))
                .overlay(
                    RoundedRectangle(cornerRadius: 8, style: .continuous)
                        .strokeBorder(borderColor, lineWidth: 0.75)
                )
        }
        .buttonStyle(TactilePressButtonStyle(pressedScale: 0.94))
        .disabled(disabled)
        .pointingHandCursor(!disabled)
        .onHover { hovering in
            withAnimation(.easeOut(duration: 0.12)) {
                isHovered = hovering
            }
        }
        .help(tooltip)
    }

    private var foregroundColor: Color {
        if disabled { return theme.inkTertiary.opacity(0.55) }
        if isDestructive { return isHovered ? theme.crimson : theme.inkSecondary }
        if isActive { return theme.terracotta }
        return isHovered ? theme.inkPrimary : theme.inkSecondary
    }

    private var backgroundFill: Color {
        if disabled { return .clear }
        if isDestructive && isHovered { return theme.crimson.opacity(0.12) }
        if isActive { return theme.terracotta.opacity(theme.isDark ? 0.15 : 0.10) }
        if isHovered { return theme.hoverFillStrong }
        return .clear
    }

    private var borderColor: Color {
        if disabled { return .clear }
        if isDestructive && isHovered { return theme.crimson.opacity(0.28) }
        if isActive { return theme.terracotta.opacity(0.30) }
        return .clear
    }
}

struct AtelierSecondaryButton: View {
    let title: String
    var symbol: String? = nil
    let theme: InstrumentTheme
    var isDestructive: Bool = false
    var isActive: Bool = false
    var disabled: Bool = false
    var fullWidth: Bool = false
    var compact: Bool = false
    let action: () -> Void

    @State private var isHovered: Bool = false

    var body: some View {
        Button(action: action) {
            HStack(spacing: 6) {
                if let symbol {
                    Image(systemName: symbol)
                        .font(.system(size: compact ? 11 : 11.5, weight: .medium))
                }
                Text(title)
                    .font(.system(size: compact ? 11.5 : 12.5, weight: .medium))
                    .lineLimit(1)
            }
            .foregroundStyle(foregroundColor)
            .frame(maxWidth: fullWidth ? .infinity : nil)
            .padding(.horizontal, compact ? 11 : 14)
            .frame(height: compact ? 28 : 33)
            .contentShape(RoundedRectangle(cornerRadius: 8.5, style: .continuous))
            .background(backgroundFill)
            .clipShape(RoundedRectangle(cornerRadius: 8.5, style: .continuous))
            .overlay(
                RoundedRectangle(cornerRadius: 8.5, style: .continuous)
                    .strokeBorder(borderColor, lineWidth: 0.85)
            )
        }
        .buttonStyle(TactilePressButtonStyle())
        .disabled(disabled)
        .pointingHandCursor(!disabled)
        .onHover { hovering in
            withAnimation(.easeOut(duration: 0.12)) {
                isHovered = hovering
            }
        }
    }

    private var foregroundColor: Color {
        if disabled { return theme.inkTertiary.opacity(0.6) }
        if isDestructive { return theme.crimson }
        if isActive { return theme.terracotta }
        return theme.inkPrimary
    }

    private var backgroundFill: Color {
        if disabled { return theme.well.opacity(0.5) }
        if isDestructive { return isHovered ? theme.crimson.opacity(0.14) : theme.crimson.opacity(0.08) }
        if isActive { return theme.terracotta.opacity(0.10) }
        return isHovered ? theme.well : theme.surface
    }

    private var borderColor: Color {
        if disabled { return theme.hairline }
        if isDestructive { return theme.crimson.opacity(0.28) }
        if isActive { return theme.terracotta.opacity(0.32) }
        return isHovered ? theme.hairlineStrong : theme.hairlineStrong.opacity(0.85)
    }
}

struct AtelierPrimaryButton: View {
    let title: String
    var symbol: String? = nil
    let theme: InstrumentTheme
    var isBusy: Bool = false
    var disabled: Bool = false
    var fullWidth: Bool = false
    var height: CGFloat = 35
    let action: () -> Void

    @State private var isHovered: Bool = false

    var body: some View {
        let inactive = disabled || isBusy
        Button(action: action) {
            HStack(spacing: 7) {
                if isBusy {
                    ProgressView()
                        .controlSize(.small)
                        .tint(.white)
                } else if let symbol {
                    Image(systemName: symbol)
                        .font(.system(size: 11.5, weight: .semibold))
                }
                Text(title)
                    .font(.system(size: 13, weight: .semibold))
                    .lineLimit(1)
            }
            .foregroundStyle(.white)
            .frame(maxWidth: fullWidth ? .infinity : nil)
            .padding(.horizontal, 16)
            .frame(height: height)
            .contentShape(RoundedRectangle(cornerRadius: 9.5, style: .continuous))
            .background(
                RoundedRectangle(cornerRadius: 9.5, style: .continuous)
                    .fill(
                        disabled
                            ? theme.terracotta.opacity(0.42)
                            : (isHovered ? theme.terracotta.opacity(0.90) : theme.terracotta)
                    )
            )
            .overlay(
                RoundedRectangle(cornerRadius: 9.5, style: .continuous)
                    .strokeBorder(.white.opacity(disabled ? 0.06 : 0.18), lineWidth: 0.75)
            )
            .shadow(
                color: disabled ? .clear : theme.terracotta.opacity(theme.isDark ? 0.30 : 0.22),
                radius: isHovered ? 10 : 6,
                y: 2
            )
        }
        .buttonStyle(TactilePressButtonStyle())
        .disabled(inactive)
        .pointingHandCursor(!inactive)
        .onHover { hovering in
            withAnimation(.easeOut(duration: 0.12)) {
                isHovered = hovering
            }
        }
    }
}

// MARK: - Root Main Window (Unified Custom Split + Strict Minimum Window Bounds)

struct MainWindowView: View {
    @ObservedObject var store: EngineStore
    @Environment(\.colorScheme) private var colorScheme

    private var theme: InstrumentTheme { InstrumentTheme(colorScheme: colorScheme) }

    var body: some View {
        ZStack(alignment: .bottomTrailing) {
            HStack(spacing: 0) {
                AppSidebarView(store: store, theme: theme, topInsetForTrafficLights: 38)
                    .frame(width: DS.railWidth)

                Rectangle()
                    .fill(theme.hairline)
                    .frame(width: 1)

                WorkspaceHostView(store: store, theme: theme)
                    .frame(maxWidth: .infinity, maxHeight: .infinity)
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity)
            .background(theme.canvas)
            .ignoresSafeArea(.container, edges: .top)

            if let message = store.noticeMessage {
                CornerToastView(
                    message: message,
                    isError: store.noticeIsError,
                    theme: theme,
                    onDismiss: { store.dismissNotice() }
                )
                .padding(.trailing, 20)
                .padding(.bottom, 20)
                .zIndex(50)
            }
        }
        .frame(minWidth: DS.minWindowWidth, minHeight: DS.minWindowHeight)
        .background(
            WindowBoundsEnforcer(
                minContentSize: CGSize(width: DS.minWindowWidth, height: DS.minWindowHeight)
            )
        )
        .preferredColorScheme(store.preferredColorScheme)
    }
}

// MARK: - Snapshot Window Frame (--export-previews Retina Renderer)

struct SnapshotWindowFrame: View {
    @ObservedObject var store: EngineStore
    let colorScheme: ColorScheme
    let size: CGSize

    private var theme: InstrumentTheme { InstrumentTheme(colorScheme: colorScheme) }

    var body: some View {
        HStack(spacing: 0) {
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
                .padding(.horizontal, 18)
                .padding(.top, 15)
                .padding(.bottom, 11)

                AppSidebarView(store: store, theme: theme, topInsetForTrafficLights: 0)
            }
            .frame(width: DS.railWidth)
            .background(theme.rail)

            Rectangle()
                .fill(theme.hairline)
                .frame(width: 1)

            WorkspaceHostView(store: store, theme: theme)
                .frame(width: size.width - DS.railWidth - 1, height: size.height, alignment: .topLeading)
                .clipped()
        }
        .frame(width: size.width, height: size.height)
        .background(theme.canvas)
        .clipShape(RoundedRectangle(cornerRadius: 14, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: 14, style: .continuous)
                .strokeBorder(theme.hairlineStrong, lineWidth: 1)
        )
        .environment(\.colorScheme, colorScheme)
        .environment(\.isSnapshotRendering, true)
    }
}

// MARK: - Non-Intrusive Bottom-Right Corner Toast

struct CornerToastView: View {
    let message: String
    let isError: Bool
    let theme: InstrumentTheme
    let onDismiss: () -> Void

    var body: some View {
        HStack(spacing: 10) {
            Circle()
                .fill(isError ? theme.crimson : theme.sage)
                .frame(width: 7, height: 7)

            Text(message)
                .font(.system(size: 12, weight: .medium))
                .foregroundStyle(theme.inkPrimary)
                .lineLimit(2)

            Button(action: onDismiss) {
                Image(systemName: "xmark")
                    .font(.system(size: 10, weight: .semibold))
                    .foregroundStyle(theme.inkTertiary)
                    .frame(width: 20, height: 20)
                    .contentShape(Rectangle())
            }
            .buttonStyle(.plain)
            .pointingHandCursor()
        }
        .padding(.leading, 14)
        .padding(.trailing, 8)
        .padding(.vertical, 9)
        .frame(maxWidth: 340)
        .background(theme.surfaceElevated)
        .clipShape(Capsule())
        .overlay(
            Capsule()
                .strokeBorder(isError ? theme.crimson.opacity(0.32) : theme.hairlineStrong, lineWidth: 0.9)
        )
        .shadow(
            color: .black.opacity(theme.isDark ? 0.36 : 0.09),
            radius: 16,
            y: 6
        )
        .transition(
            .asymmetric(
                insertion: .move(edge: .trailing).combined(with: .opacity),
                removal: .opacity.combined(with: .scale(scale: 0.95))
            )
        )
    }
}

// MARK: - Left Navigation Rail (Large Click Targets, Sliding Active Pill, Single Settings Entry)

struct AppSidebarView: View {
    @ObservedObject var store: EngineStore
    let theme: InstrumentTheme
    var topInsetForTrafficLights: CGFloat = 38

    @Namespace private var navNamespace
    @State private var hoveredSection: WorkspaceSection?
    @State private var isEngineDockHovered: Bool = false

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            // Minimalist Brand Identity
            HStack(spacing: 10) {
                BrandMarkView(theme: theme, size: 23)
                Text("MLX Het Turbo")
                    .font(.system(size: 14, weight: .semibold))
                    .tracking(-0.3)
                    .foregroundStyle(theme.inkPrimary)
                    .lineLimit(1)
                Spacer(minLength: 0)
            }
            .padding(.horizontal, 18)
            .padding(.top, topInsetForTrafficLights + 6)
            .padding(.bottom, 22)

            // Generous Interactive Workspace Tabs
            VStack(spacing: 5) {
                ForEach(WorkspaceSection.allCases) { section in
                    workspaceTabButton(section)
                }
            }
            .padding(.horizontal, 12)

            Spacer(minLength: 16)

            // Active Background Download Indicator
            if let activeDL = store.modelDownloads.values.first, store.selectedWorkspace != .runtime {
                Button {
                    withAnimation(DS.Motion.panelSpring) {
                        store.selectedWorkspace = .runtime
                    }
                } label: {
                    VStack(alignment: .leading, spacing: 6) {
                        HStack {
                            Text(store.L("正在下载模型", "Downloading Model"))
                                .font(.system(size: 11, weight: .medium))
                                .foregroundStyle(theme.inkPrimary)
                            Spacer()
                            Text(String(format: "%.0f%%", activeDL.percent))
                                .font(.system(size: 11, weight: .semibold, design: .monospaced))
                                .monospacedDigit()
                                .foregroundStyle(theme.terracotta)
                        }
                        ProgressTrackBar(fraction: activeDL.fraction, tint: theme.terracotta, theme: theme, height: 4)
                    }
                    .padding(11)
                    .contentShape(RoundedRectangle(cornerRadius: 10, style: .continuous))
                    .background(theme.surface)
                    .clipShape(RoundedRectangle(cornerRadius: 10, style: .continuous))
                    .overlay(
                        RoundedRectangle(cornerRadius: 10, style: .continuous)
                            .strokeBorder(theme.hairline, lineWidth: 0.75)
                    )
                }
                .buttonStyle(TactilePressButtonStyle())
                .pointingHandCursor()
                .padding(.horizontal, 12)
                .padding(.bottom, 8)
            }

            // Quiet Update Available Pill (triggers Sparkle 2 native in-app update dialog)
            if let newVersion = store.updateStatus.availableVersion {
                Button {
                    store.installUpdateInApp()
                } label: {
                    HStack(spacing: 7) {
                        Circle()
                            .fill(theme.terracotta)
                            .frame(width: 6, height: 6)
                        Text(store.L("新版本 v\(newVersion) 可用", "Update v\(newVersion) ready"))
                            .font(.system(size: 11.5, weight: .medium))
                            .foregroundStyle(theme.inkPrimary)
                            .lineLimit(1)
                        Spacer()
                        Image(systemName: "arrow.down.circle.fill")
                            .font(.system(size: 11, weight: .semibold))
                            .foregroundStyle(theme.terracotta)
                    }
                    .padding(.horizontal, 11)
                    .padding(.vertical, 8)
                    .contentShape(RoundedRectangle(cornerRadius: 9, style: .continuous))
                    .background(theme.terracotta.opacity(theme.isDark ? 0.14 : 0.09))
                    .clipShape(RoundedRectangle(cornerRadius: 9, style: .continuous))
                }
                .buttonStyle(TactilePressButtonStyle())
                .pointingHandCursor()
                .padding(.horizontal, 12)
                .padding(.bottom, 8)
            }

            // Calm Engine & Memory Footer Card + Single Settings Entry
            VStack(spacing: 10) {
                Button {
                    withAnimation(DS.Motion.panelSpring) {
                        store.selectedWorkspace = .runtime
                    }
                } label: {
                    VStack(alignment: .leading, spacing: 9) {
                        HStack(spacing: 8) {
                            Circle()
                                .fill(engineIndicatorColor)
                                .frame(width: 7, height: 7)
                            Text(store.engineStateLabel)
                                .font(.system(size: 12, weight: .semibold))
                                .foregroundStyle(theme.inkPrimary)
                                .lineLimit(1)
                            Spacer()
                            if let activeID = store.serverStatus.activeModel ?? (store.isServerOnline ? store.selectedModelID : nil) {
                                Text(shortModelDisplay(activeID))
                                    .font(.system(size: 10.5, weight: .medium, design: .monospaced))
                                    .foregroundStyle(theme.inkSecondary)
                                    .lineLimit(1)
                            }
                        }

                        VStack(alignment: .leading, spacing: 5) {
                            SegmentedMemoryTrack(memory: store.memory, theme: theme, height: 4.5)
                            HStack {
                                Text(store.effectiveChip.shortBadge)
                                    .font(.system(size: 10.5, weight: .medium))
                                    .foregroundStyle(theme.inkSecondary)
                                Spacer()
                                Text(String(format: "%.1f / %.0f GB", store.memory.usedGB, store.memory.totalGB))
                                    .font(.system(size: 10.5, weight: .medium, design: .monospaced))
                                    .monospacedDigit()
                                    .foregroundStyle(theme.inkSecondary)
                            }
                        }
                    }
                    .padding(12)
                    .contentShape(RoundedRectangle(cornerRadius: 11, style: .continuous))
                    .background(isEngineDockHovered ? theme.surfaceElevated : theme.surface.opacity(theme.isDark ? 0.72 : 0.78))
                    .clipShape(RoundedRectangle(cornerRadius: 11, style: .continuous))
                    .overlay(
                        RoundedRectangle(cornerRadius: 11, style: .continuous)
                            .strokeBorder(isEngineDockHovered ? theme.hairlineStrong : theme.hairline, lineWidth: 0.75)
                    )
                }
                .buttonStyle(TactilePressButtonStyle())
                .pointingHandCursor()
                .onHover { hovering in
                    withAnimation(.easeOut(duration: 0.12)) {
                        isEngineDockHovered = hovering
                    }
                }

                // Single Quiet Preferences Row
                HStack {
                    Button {
                        store.showPreferences.toggle()
                    } label: {
                        HStack(spacing: 7) {
                            Image(systemName: "slider.horizontal.3")
                                .font(.system(size: 12, weight: .medium))
                            Text(store.L("偏好设置", "Preferences"))
                                .font(.system(size: 12, weight: .medium))
                            Spacer()
                            Text("v\(store.currentAppVersion)")
                                .font(.system(size: 10.5, design: .monospaced))
                                .foregroundStyle(theme.inkTertiary)
                        }
                        .foregroundStyle(theme.inkSecondary)
                        .padding(.horizontal, 10)
                        .frame(height: 32)
                        .contentShape(RoundedRectangle(cornerRadius: 8, style: .continuous))
                    }
                    .buttonStyle(TactilePressButtonStyle())
                    .pointingHandCursor()
                    .popover(isPresented: $store.showPreferences, arrowEdge: .trailing) {
                        PreferencesPopoverView(store: store, theme: theme)
                    }
                }
            }
            .padding(.horizontal, 12)
            .padding(.bottom, 14)
        }
        .background(theme.rail)
    }

    private func workspaceTabButton(_ section: WorkspaceSection) -> some View {
        let isSelected = (store.selectedWorkspace == section)
        let isHovered = (hoveredSection == section)

        return Button {
            withAnimation(DS.Motion.tabSpring) {
                store.selectedWorkspace = section
            }
        } label: {
            HStack(spacing: 11) {
                Image(systemName: section.symbolName)
                    .font(.system(size: 13.5, weight: isSelected ? .semibold : .medium))
                    .foregroundStyle(
                        isSelected
                            ? theme.terracotta
                            : (isHovered ? theme.inkPrimary : theme.inkSecondary)
                    )
                    .frame(width: 18, alignment: .center)

                Text(section.title(in: store.language))
                    .font(.system(size: 13.5, weight: isSelected ? .semibold : .medium))
                    .foregroundStyle(
                        isSelected
                            ? theme.inkPrimary
                            : (isHovered ? theme.inkPrimary : theme.inkSecondary)
                    )

                Spacer()

                if section == .gallery && !store.galleryItems.isEmpty {
                    Text("\(store.galleryItems.count)")
                        .font(.system(size: 11, weight: .medium, design: .monospaced))
                        .monospacedDigit()
                        .foregroundStyle(isSelected ? theme.inkSecondary : theme.inkTertiary)
                } else if section == .runtime && !store.modelDownloads.isEmpty {
                    Circle()
                        .fill(theme.terracotta)
                        .frame(width: 6, height: 6)
                }
            }
            .padding(.horizontal, 12)
            .frame(height: 40)
            .frame(maxWidth: .infinity)
            .contentShape(RoundedRectangle(cornerRadius: 10, style: .continuous))
            .background {
                if isSelected {
                    RoundedRectangle(cornerRadius: 10, style: .continuous)
                        .fill(theme.surfaceElevated)
                        .overlay(
                            RoundedRectangle(cornerRadius: 10, style: .continuous)
                                .strokeBorder(theme.hairlineStrong, lineWidth: 0.75)
                        )
                        .shadow(
                            color: .black.opacity(theme.isDark ? 0.24 : 0.045),
                            radius: 4,
                            y: 1.5
                        )
                        .matchedGeometryEffect(id: "ActiveWorkspacePill", in: navNamespace)
                } else if isHovered {
                    RoundedRectangle(cornerRadius: 10, style: .continuous)
                        .fill(theme.hoverFill)
                }
            }
        }
        .buttonStyle(TactilePressButtonStyle(pressedScale: 0.985))
        .pointingHandCursor()
        .onHover { hovering in
            withAnimation(.easeOut(duration: 0.12)) {
                if hovering {
                    hoveredSection = section
                } else if hoveredSection == section {
                    hoveredSection = nil
                }
            }
        }
    }

    private func shortModelDisplay(_ modelID: String) -> String {
        switch modelID {
        case "z-image-turbo": return "Z-Image"
        case "qwen-image-2.1-turbo": return "Qwen 2.1"
        case "flux1-schnell-turbo": return "FLUX.1"
        default: return modelID
        }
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

// MARK: - Unified Preferences Popover (Theme, Language, Models Folder & Auto-Update)

struct PreferencesPopoverView: View {
    @ObservedObject var store: EngineStore
    let theme: InstrumentTheme

    var body: some View {
        VStack(alignment: .leading, spacing: 18) {
            Text(store.L("偏好设置", "Preferences"))
                .font(.system(size: 14, weight: .semibold))
                .foregroundStyle(theme.inkPrimary)

            VStack(alignment: .leading, spacing: 7) {
                Text(store.L("外观主题", "Appearance"))
                    .font(.system(size: 11.5, weight: .medium))
                    .foregroundStyle(theme.inkSecondary)

                SlidingSegmentedControl(
                    items: AppearancePreference.allCases.map {
                        .init(value: $0, title: $0.title(in: store.language))
                    },
                    selection: $store.appearance,
                    theme: theme,
                    expandEqually: true
                )
            }

            VStack(alignment: .leading, spacing: 7) {
                Text(store.L("界面语言", "Language"))
                    .font(.system(size: 11.5, weight: .medium))
                    .foregroundStyle(theme.inkSecondary)

                SlidingSegmentedControl(
                    items: AppLanguage.allCases.map {
                        .init(value: $0, title: $0.displayName)
                    },
                    selection: $store.language,
                    theme: theme,
                    expandEqually: true
                )
            }

            Rectangle().fill(theme.hairline).frame(height: 1)

            VStack(alignment: .leading, spacing: 7) {
                HStack {
                    Text(store.L("模型存储路径", "Models Directory"))
                        .font(.system(size: 11.5, weight: .medium))
                        .foregroundStyle(theme.inkSecondary)
                    Spacer()
                    if store.customModelsDir != nil {
                        Button(store.L("恢复默认", "Reset")) {
                            store.clearCustomModelsFolder()
                        }
                        .buttonStyle(.plain)
                        .font(.system(size: 11, weight: .medium))
                        .foregroundStyle(theme.terracotta)
                        .pointingHandCursor()
                    }
                }

                HStack(spacing: 8) {
                    Text(store.customModelsDir ?? store.L("默认（models/ 与 HF 缓存）", "Default (models/ & HF Cache)"))
                        .font(.system(size: 11, design: .monospaced))
                        .foregroundStyle(theme.inkSecondary)
                        .lineLimit(1)
                        .truncationMode(.middle)
                        .frame(maxWidth: .infinity, alignment: .leading)

                    AtelierSecondaryButton(
                        title: store.L("更改…", "Choose..."),
                        symbol: "folder",
                        theme: theme,
                        compact: true
                    ) {
                        store.chooseCustomModelsFolder()
                    }
                }
            }

            Rectangle().fill(theme.hairline).frame(height: 1)

            VStack(alignment: .leading, spacing: 10) {
                Toggle(isOn: $store.autoCheckUpdates) {
                    Text(store.L("启动时自动检查版本更新", "Automatically check for updates"))
                        .font(.system(size: 12))
                        .foregroundStyle(theme.inkPrimary)
                }
                .toggleStyle(.switch)
                .controlSize(.small)

                HStack(spacing: 8) {
                    Text(updateStatusCaption)
                        .font(.system(size: 11))
                        .foregroundStyle(updateStatusColor)
                        .lineLimit(1)

                    Spacer()

                    if store.updateStatus.availableVersion != nil {
                        AtelierPrimaryButton(
                            title: store.L("应用内更新", "Install Update"),
                            symbol: "arrow.down.circle",
                            theme: theme,
                            height: 28
                        ) {
                            store.installUpdateInApp()
                        }
                    } else {
                        AtelierSecondaryButton(
                            title: store.updateStatus == .checking
                                ? store.L("检查中…", "Checking...")
                                : store.L("检查更新", "Check Now"),
                            symbol: "arrow.clockwise",
                            theme: theme,
                            disabled: store.updateStatus == .checking,
                            compact: true
                        ) {
                            store.checkForUpdates(silent: false)
                        }
                    }
                }
            }
        }
        .padding(18)
        .frame(width: 310)
        .background(theme.surfaceElevated)
    }

    private var updateStatusCaption: String {
        switch store.updateStatus {
        case .idle:
            return store.L("当前版本 v\(store.currentAppVersion)", "Version v\(store.currentAppVersion)")
        case .checking:
            return store.L("正在连接 GitHub 检查…", "Checking GitHub releases...")
        case .upToDate(let ver):
            return store.L("已是最新版本 (v\(ver))", "Up to date (v\(ver))")
        case .available(let ver, _, _):
            return store.L("发现新版本 v\(ver)", "New version v\(ver) available")
        case .failed(let msg):
            return msg
        }
    }

    private var updateStatusColor: Color {
        switch store.updateStatus {
        case .upToDate: return theme.sage
        case .available: return theme.terracotta
        case .failed: return theme.crimson
        default: return theme.inkSecondary
        }
    }
}

// MARK: - Smooth Animated Progress Bar Primitive

struct ProgressTrackBar: View {
    let fraction: Double
    let tint: Color
    let theme: InstrumentTheme
    var height: CGFloat = 6

    var body: some View {
        GeometryReader { geo in
            let clamped = min(max(fraction, 0.0), 1.0)
            ZStack(alignment: .leading) {
                Capsule()
                    .fill(theme.well)
                Capsule()
                    .fill(tint)
                    .frame(width: max(height, geo.size.width * CGFloat(clamped)))
                    .animation(.spring(response: 0.32, dampingFraction: 0.88), value: clamped)
            }
        }
        .frame(height: height)
    }
}

// MARK: - Workspace Router with Silky Choreography

struct WorkspaceHostView: View {
    @ObservedObject var store: EngineStore
    let theme: InstrumentTheme

    var body: some View {
        ZStack {
            switch store.selectedWorkspace {
            case .studio:
                StudioView(store: store, theme: theme)
                    .transition(workspaceTransition)
            case .gallery:
                GalleryView(store: store, theme: theme)
                    .transition(workspaceTransition)
            case .silicon:
                SiliconView(store: store, theme: theme)
                    .transition(workspaceTransition)
            case .runtime:
                RuntimeView(store: store, theme: theme)
                    .transition(workspaceTransition)
            }
        }
        .animation(DS.Motion.panelSpring, value: store.selectedWorkspace)
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .background(theme.canvas)
    }

    private var workspaceTransition: AnyTransition {
        .asymmetric(
            insertion: .opacity.combined(with: .offset(y: 6)),
            removal: .opacity
        )
    }
}

// MARK: - 1. STUDIO WORKSPACE (Darkroom Stage + Floating Composer)

struct StudioView: View {
    @ObservedObject var store: EngineStore
    let theme: InstrumentTheme
    @Environment(\.isSnapshotRendering) private var isSnapshotRendering
    @State private var isEmptyDropTargeted: Bool = false

    var body: some View {
        GeometryReader { outerGeo in
            let dockInspectorInline = outerGeo.size.width >= 900

            ZStack(alignment: .trailing) {
                HStack(spacing: 0) {
                    VStack(spacing: 0) {
                        studioHeaderBar
                        artworkCanvasArea
                            .frame(maxWidth: .infinity, maxHeight: .infinity)
                        floatingComposerDock
                    }
                    .frame(maxWidth: .infinity, maxHeight: .infinity)

                    if store.showInspector && dockInspectorInline {
                        Rectangle()
                            .fill(theme.hairline)
                            .frame(width: 1)

                        StudioInspectorView(store: store, theme: theme)
                            .frame(width: 268)
                            .transition(.move(edge: .trailing).combined(with: .opacity))
                    }
                }

                if store.showInspector && !dockInspectorInline {
                    HStack(spacing: 0) {
                        Spacer()
                        StudioInspectorView(store: store, theme: theme)
                            .frame(width: 268)
                            .background(theme.surfaceElevated)
                            .overlay(
                                Rectangle()
                                    .fill(theme.hairlineStrong)
                                    .frame(width: 1),
                                alignment: .leading
                            )
                            .shadow(color: .black.opacity(theme.isDark ? 0.45 : 0.12), radius: 22, x: -6)
                    }
                    .transition(.move(edge: .trailing).combined(with: .opacity))
                }
            }
            .animation(DS.Motion.panelSpring, value: store.showInspector)
            .background(theme.canvas)
        }
    }

    private var studioHeaderBar: some View {
        HStack(spacing: 12) {
            SlidingSegmentedControl(
                items: StudioMode.allCases.map {
                    .init(value: $0, title: $0.title(in: store.language))
                },
                selection: Binding(
                    get: { store.studioMode },
                    set: { store.switchStudioMode($0) }
                ),
                theme: theme,
                itemPaddingH: 10
            )

            if (store.studioMode == .create || store.studioMode == .video), let item = store.activeStudioItem {
                Rectangle()
                    .fill(theme.hairline)
                    .frame(width: 1, height: 15)

                HStack(spacing: 7) {
                    Text(item.modelDisplayName)
                        .font(.system(size: 12.5, weight: .semibold))
                        .foregroundStyle(theme.inkPrimary)

                    Text("·")
                        .foregroundStyle(theme.inkTertiary)

                    Text("\(item.width) × \(item.height)")
                        .font(.system(size: 11.5, design: .monospaced))
                        .monospacedDigit()
                        .foregroundStyle(theme.inkSecondary)

                    if item.isVideo, let dur = item.durationSeconds, dur > 0 {
                        Text("·")
                            .foregroundStyle(theme.inkTertiary)

                        Text(String(format: "%.1fs%@", dur, (item.hasAudio ?? false) ? " · 32kHz" : ""))
                            .font(.system(size: 11.5, weight: .medium, design: .monospaced))
                            .monospacedDigit()
                            .foregroundStyle(theme.sage)
                    }

                    if item.telemetry.totalSeconds > 0 {
                        Text("·")
                            .foregroundStyle(theme.inkTertiary)

                        Text(String(format: "%.1fs", item.telemetry.totalSeconds))
                            .font(.system(size: 11.5, weight: .medium, design: .monospaced))
                            .monospacedDigit()
                            .foregroundStyle(theme.inkSecondary)
                    }
                }
                .lineLimit(1)
            } else if store.studioMode == .edit, store.showEditResultPreview, let item = store.activeStudioItem {
                Rectangle()
                    .fill(theme.hairline)
                    .frame(width: 1, height: 15)

                HStack(spacing: 7) {
                    Text(item.modelDisplayName)
                        .font(.system(size: 12.5, weight: .semibold))
                        .foregroundStyle(theme.inkPrimary)

                    Text("·")
                        .foregroundStyle(theme.inkTertiary)

                    Text("\(item.width) × \(item.height)")
                        .font(.system(size: 11.5, design: .monospaced))
                        .monospacedDigit()
                        .foregroundStyle(theme.inkSecondary)

                    if item.telemetry.totalSeconds > 0 {
                        Text("·")
                            .foregroundStyle(theme.inkTertiary)

                        Text(String(format: "%.1fs", item.telemetry.totalSeconds))
                            .font(.system(size: 11.5, weight: .medium, design: .monospaced))
                            .monospacedDigit()
                            .foregroundStyle(theme.inkSecondary)
                    }
                }
                .lineLimit(1)
            } else if store.studioMode == .edit, store.editSourceImage != nil {
                let px = store.editSourcePixelSize
                Rectangle()
                    .fill(theme.hairline)
                    .frame(width: 1, height: 15)

                HStack(spacing: 7) {
                    Text(
                        store.editSourceItemID != nil
                            ? store.L("图库原图", "Gallery Source")
                            : store.editSourceLabel
                    )
                    .font(.system(size: 12.5, weight: .semibold))
                    .foregroundStyle(theme.inkPrimary)
                    .lineLimit(1)
                    .truncationMode(.middle)

                    Text("·")
                        .foregroundStyle(theme.inkTertiary)

                    Text("\(px.width) × \(px.height)")
                        .font(.system(size: 11.5, design: .monospaced))
                        .monospacedDigit()
                        .foregroundStyle(theme.inkSecondary)
                }
                .lineLimit(1)
            }

            Spacer()

            HStack(spacing: 4) {
                if store.studioMode == .create, let item = store.activeStudioItem, !item.isVideo {
                    AtelierIconButton(
                        symbol: "paintbrush.pointed",
                        tooltip: store.L("标注编辑此图 (⌘E)", "Annotate & Edit (⌘E)"),
                        theme: theme
                    ) {
                        store.enterEditMode(with: item)
                    }
                }

                if store.studioMode == .create, !(store.activeStudioItem?.isVideo ?? false) {
                    AtelierIconButton(
                        symbol: store.canvasZoomActual
                            ? "arrow.down.right.and.arrow.up.left"
                            : "arrow.up.left.and.arrow.down.right",
                        tooltip: store.canvasZoomActual
                            ? store.L("适应画布", "Fit to Stage")
                            : store.L("1:1 实际像素", "Actual Pixels (1:1)"),
                        theme: theme,
                        isActive: store.canvasZoomActual,
                        disabled: store.activeStudioItem == nil
                    ) {
                        withAnimation(DS.Motion.quickSpring) {
                            store.canvasZoomActual.toggle()
                        }
                    }
                }

                if !(store.activeStudioItem?.isVideo ?? false) {
                    AtelierIconButton(
                        symbol: "doc.on.doc",
                        tooltip: store.L("复制图像", "Copy Image"),
                        theme: theme,
                        disabled: store.activeStudioItem == nil
                    ) {
                        if let item = store.activeStudioItem {
                            store.copyArtwork(item)
                        }
                    }
                }

                AtelierIconButton(
                    symbol: "square.and.arrow.down",
                    tooltip: (store.activeStudioItem?.isVideo ?? false)
                        ? store.L("导出 MP4…", "Export MP4...")
                        : store.L("导出 PNG…", "Export PNG..."),
                    theme: theme,
                    disabled: store.activeStudioItem == nil
                ) {
                    if let item = store.activeStudioItem {
                        store.saveArtwork(item)
                    }
                }

                AtelierIconButton(
                    symbol: "folder",
                    tooltip: store.L("在访达中显示", "Reveal in Finder"),
                    theme: theme,
                    disabled: store.activeStudioItem == nil
                ) {
                    if let item = store.activeStudioItem {
                        store.revealInFinder(item)
                    }
                }

                Rectangle()
                    .fill(theme.hairline)
                    .frame(width: 1, height: 16)
                    .padding(.horizontal, 4)

                AtelierIconButton(
                    symbol: "sidebar.right",
                    tooltip: store.L("详情面板 (⌘I)", "Inspector (⌘I)"),
                    theme: theme,
                    isActive: store.showInspector
                ) {
                    withAnimation(DS.Motion.panelSpring) {
                        store.showInspector.toggle()
                    }
                }
            }
        }
        .padding(.horizontal, 24)
        .frame(height: 50)
    }

    private var artworkCanvasArea: some View {
        GeometryReader { geo in
            if store.studioMode == .edit {
                editStageCanvas(geo: geo)
            } else {
                ZStack {
                    if let item = store.activeStudioItem, item.isVideo {
                        let maxW = max(240, geo.size.width - 64)
                        let maxH = max(180, geo.size.height - 28)
                        let aspect = CGFloat(max(item.width, 1)) / CGFloat(max(item.height, 1))
                        let fitted = fittedSize(maxWidth: maxW, maxHeight: maxH, aspect: aspect)

                        AtelierVideoPlayerView(
                            videoURL: store.videoFileURL(for: item),
                            posterImage: store.loadImage(for: item),
                            durationSeconds: item.durationSeconds ?? 3.0,
                            hasAudio: item.hasAudio ?? true,
                            width: fitted.width,
                            height: fitted.height,
                            theme: theme
                        )
                        .id(item.id)
                        .transition(.opacity.combined(with: .scale(scale: 0.985)))
                    } else if let item = store.activeStudioItem, let nsImage = store.loadImage(for: item) {
                        let maxW = max(180, geo.size.width - 64)
                        let maxH = max(180, geo.size.height - 28)
                        let aspect = CGFloat(max(item.width, 1)) / CGFloat(max(item.height, 1))
                        let fitted = fittedSize(maxWidth: maxW, maxHeight: maxH, aspect: aspect)

                        if store.canvasZoomActual && !isSnapshotRendering {
                            ScrollView([.horizontal, .vertical]) {
                                sculptedArtworkFrame(
                                    nsImage: nsImage,
                                    width: CGFloat(item.width),
                                    height: CGFloat(item.height)
                                )
                                .padding(28)
                            }
                        } else {
                            sculptedArtworkFrame(
                                nsImage: nsImage,
                                width: fitted.width,
                                height: fitted.height
                            )
                            .id(item.id)
                            .transition(.opacity.combined(with: .scale(scale: 0.985)))
                        }
                    } else {
                        emptyStudioCanvas
                    }
                }
                .frame(width: geo.size.width, height: geo.size.height)
            }
        }
    }

    @ViewBuilder
    private func editStageCanvas(geo: GeometryProxy) -> some View {
        VStack(spacing: 12) {
            if store.showEditResultPreview, let resultItem = store.activeStudioItem {
                EditResultReviewBar(store: store, item: resultItem, theme: theme)
                    .padding(.top, 2)
                    .transition(.move(edge: .top).combined(with: .opacity))
            } else if store.editSourceImage != nil {
                FloatingRetouchToolbar(store: store, theme: theme)
                    .padding(.top, 2)
                    .transition(.move(edge: .top).combined(with: .opacity))
            }

            ZStack {
                if store.showEditResultPreview, let resultItem = store.activeStudioItem,
                   let editedImg = store.loadImage(for: resultItem) {
                    let showingOriginal = store.isComparingBefore && store.editBeforeCompareImage != nil
                    let displayImg = showingOriginal ? (store.editBeforeCompareImage ?? editedImg) : editedImg
                    let maxW = max(180, geo.size.width - 64)
                    let maxH = max(160, geo.size.height - 84)
                    let aspect = CGFloat(max(resultItem.width, 1)) / CGFloat(max(resultItem.height, 1))
                    let fitted = fittedSize(maxWidth: maxW, maxHeight: maxH, aspect: aspect)

                    ZStack(alignment: .topLeading) {
                        sculptedArtworkFrame(
                            nsImage: displayImg,
                            width: fitted.width,
                            height: fitted.height
                        )
                        if showingOriginal {
                            Text(store.L("原图对比", "ORIGINAL"))
                                .font(.system(size: 10.5, weight: .semibold, design: .monospaced))
                                .foregroundStyle(.white)
                                .padding(.horizontal, 9)
                                .padding(.vertical, 4)
                                .background(Color(hex: 0x181715).opacity(0.78))
                                .clipShape(Capsule())
                                .padding(18)
                                .transition(.opacity)
                        }
                    }
                } else if let srcImg = store.editSourceImage {
                    let maxW = max(180, geo.size.width - 64)
                    let maxH = max(160, geo.size.height - 84)
                    let imgW = max(srcImg.size.width, 1)
                    let imgH = max(srcImg.size.height, 1)
                    let fitted = fittedSize(maxWidth: maxW, maxHeight: maxH, aspect: imgW / imgH)

                    AtelierAnnotationCanvasView(
                        store: store,
                        sourceImage: srcImg,
                        displayWidth: fitted.width,
                        displayHeight: fitted.height,
                        theme: theme
                    )
                } else {
                    emptyEditStage
                }
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity)
        }
        .frame(width: geo.size.width, height: geo.size.height)
        .animation(DS.Motion.quickSpring, value: store.showEditResultPreview)
    }

    private var emptyEditStage: some View {
        VStack(spacing: 14) {
            ZStack {
                Circle()
                    .fill(theme.bezelTray)
                    .frame(width: 58, height: 58)
                Image(systemName: "photo.badge.plus")
                    .font(.system(size: 23, weight: .light))
                    .foregroundStyle(theme.terracotta)
            }

            Text(store.L("导入图片开始标注编辑", "Import an Image to Annotate & Edit"))
                .font(.system(size: 15.5, weight: .semibold))
                .tracking(-0.2)
                .foregroundStyle(theme.inkPrimary)

            Text(store.L("拖放任意 PNG / JPG 到此处，或从图库直接点「标注编辑」。支持画笔涂抹、框选、AI 智能选区及纯自然语言修图。", "Drop any PNG / JPG here, or open any Gallery capture in Edit mode. Supports brush/box masks, AI auto-mask, and natural-language edits."))
                .font(.system(size: 12.5))
                .foregroundStyle(theme.inkSecondary)
                .multilineTextAlignment(.center)
                .frame(maxWidth: 370)

            AtelierPrimaryButton(
                title: store.L("选择本地图片…", "Choose Local Image..."),
                symbol: "folder",
                theme: theme,
                height: 34
            ) {
                store.importEditSourceFromDisk()
            }
            .padding(.top, 4)
        }
        .padding(32)
        .background(
            RoundedRectangle(cornerRadius: 16, style: .continuous)
                .strokeBorder(
                    isEmptyDropTargeted ? theme.terracotta : theme.hairlineStrong,
                    style: StrokeStyle(lineWidth: isEmptyDropTargeted ? 1.6 : 1, dash: [6, 5])
                )
                .background(
                    (isEmptyDropTargeted ? theme.terracotta.opacity(0.06) : theme.surface.opacity(0.45))
                        .clipShape(RoundedRectangle(cornerRadius: 16, style: .continuous))
                )
        )
        .modifier(
            SnapshotSafeFileDropModifier(isTargeted: $isEmptyDropTargeted) { providers in
                guard let provider = providers.first(where: { $0.hasItemConformingToTypeIdentifier(UTType.fileURL.identifier) }) else {
                    return false
                }
                provider.loadItem(forTypeIdentifier: UTType.fileURL.identifier, options: nil) { item, _ in
                    guard let data = item as? Data,
                          let url = URL(dataRepresentation: data, relativeTo: nil) else { return }
                    Task { @MainActor in
                        store.importEditSource(from: url)
                    }
                }
                return true
            }
        )
    }

    private func sculptedArtworkFrame(nsImage: NSImage, width: CGFloat, height: CGFloat) -> some View {
        Image(nsImage: nsImage)
            .resizable()
            .interpolation(.high)
            .aspectRatio(contentMode: .fit)
            .frame(width: width, height: height)
            .clipShape(RoundedRectangle(cornerRadius: 8, style: .continuous))
            .overlay(
                RoundedRectangle(cornerRadius: 8, style: .continuous)
                    .strokeBorder(.black.opacity(0.06), lineWidth: 0.5)
            )
            .padding(6)
            .background(theme.surface)
            .clipShape(RoundedRectangle(cornerRadius: 13, style: .continuous))
            .overlay(
                RoundedRectangle(cornerRadius: 13, style: .continuous)
                    .strokeBorder(theme.hairline, lineWidth: 0.8)
            )
            .shadow(
                color: .black.opacity(theme.isDark ? 0.42 : 0.075),
                radius: 24,
                y: 9
            )
    }

    private var emptyStudioCanvas: some View {
        VStack(spacing: 14) {
            ZStack {
                Circle()
                    .fill(theme.bezelTray)
                    .frame(width: 56, height: 56)
                Image(systemName: store.studioMode == .video ? "film" : "camera.aperture")
                    .font(.system(size: 24, weight: .light))
                    .foregroundStyle(store.studioMode == .video ? theme.terracotta : theme.inkSecondary)
            }

            Text(
                store.studioMode == .video
                    ? store.L("输入电影镜头，合成音画视频", "Ready for Cinema Audio-Video")
                    : store.L("输入灵感，开始创作", "Ready to Create")
            )
                .font(.system(size: 16, weight: .semibold))
                .tracking(-0.2)
                .foregroundStyle(theme.inkPrimary)

            Text(
                store.studioMode == .video
                    ? store.L("MiniMax-H3 33.1B 原生同步生成 24fps 电影视频与 32 kHz 立体声音景，Sol-H3-VAE 无缝解码。", "MiniMax-H3 33.1B synthesizes 24fps cinema video + 32 kHz stereo soundscape locally via Sol-H3-VAE.")
                    : store.L("支持中英双语画面描述，使用本机 Apple Silicon 异构引擎实时渲染。", "Describe your scene in Chinese or English to synthesize locally on Apple Silicon.")
            )
                .font(.system(size: 12.5))
                .foregroundStyle(theme.inkSecondary)
                .multilineTextAlignment(.center)
                .frame(maxWidth: 340)
        }
        .padding(32)
    }

    private func fittedSize(maxWidth: CGFloat, maxHeight: CGFloat, aspect: CGFloat) -> CGSize {
        let boxAspect = maxWidth / max(maxHeight, 1)
        if aspect > boxAspect {
            return CGSize(width: maxWidth, height: maxWidth / aspect)
        } else {
            return CGSize(width: maxHeight * aspect, height: maxHeight)
        }
    }

    private var floatingComposerDock: some View {
        VStack(spacing: 10) {
            if let dl = store.modelDownloads[store.effectiveComposerModelID] {
                inlineDownloadBanner(dl)
            } else if let record = store.effectiveComposerModelRecord, !record.downloaded {
                missingModelPromptBanner(record)
            } else if !store.isServerOnline && !isSnapshotRendering {
                offlineEnginePromptBanner
            } else if store.isServerOnline
                && store.serverStatus.activeModel == nil
                && store.serverStatus.state.lowercased() == "idle"
                && !isSnapshotRendering {
                idleSelectModelBanner
            }

            VStack(alignment: .leading, spacing: 11) {
                if store.studioMode == .edit {
                    editComposerContextStrip
                } else if store.studioMode == .video {
                    videoComposerContextStrip
                }

                Group {
                    if isSnapshotRendering {
                        let textVal = store.activeStudioPromptText
                        let placeholder: String = {
                            switch store.studioMode {
                            case .edit:
                                return store.L("用自然语言描述修改内容（例如：把光影改成暖金黄昏，或把标注区域换成黑色皮夹克）…", "Describe your edit in natural language (e.g., golden hour sunset, or replace masked region with a leather jacket)...")
                            case .video:
                                return store.L("描述电影景别、运镜、主体动作、35mm 光影与雨雾氛围…", "Describe camera tracking, subject motion, 35mm lighting, and atmosphere...")
                            case .create:
                                return store.L("描述画面主体、光影氛围、镜头焦段或文字排版…", "Describe subject, lighting, lens, materials, or typography...")
                            }
                        }()
                        Text(textVal.isEmpty ? placeholder : textVal)
                            .font(.system(size: 13.5))
                            .lineSpacing(3.5)
                            .foregroundStyle(textVal.isEmpty ? theme.inkTertiary : theme.inkPrimary)
                            .lineLimit(3)
                            .frame(maxWidth: .infinity, minHeight: 42, alignment: .topLeading)
                    } else if store.studioMode == .edit {
                        TextField(
                            store.L("用自然语言描述修改内容（例如：把光影改成暖金黄昏，或把标注区域换成黑色皮夹克）…", "Describe your edit in natural language (e.g., golden hour sunset, or replace masked region with a leather jacket)..."),
                            text: $store.editPromptText,
                            axis: .vertical
                        )
                        .textFieldStyle(.plain)
                        .font(.system(size: 13.5))
                        .lineSpacing(3.5)
                        .lineLimit(2...5)
                        .foregroundStyle(theme.inkPrimary)
                        .frame(maxWidth: .infinity, minHeight: 42, alignment: .topLeading)
                    } else if store.studioMode == .video {
                        TextField(
                            store.L("描述电影景别、运镜、主体动作、35mm 光影与雨雾氛围…", "Describe camera tracking, subject motion, 35mm lighting, and atmosphere..."),
                            text: $store.videoPromptText,
                            axis: .vertical
                        )
                        .textFieldStyle(.plain)
                        .font(.system(size: 13.5))
                        .lineSpacing(3.5)
                        .lineLimit(2...5)
                        .foregroundStyle(theme.inkPrimary)
                        .frame(maxWidth: .infinity, minHeight: 42, alignment: .topLeading)
                    } else {
                        TextField(
                            store.L("描述画面主体、光影氛围、镜头焦段或文字排版…", "Describe subject, lighting, lens, materials, or typography..."),
                            text: $store.promptText,
                            axis: .vertical
                        )
                        .textFieldStyle(.plain)
                        .font(.system(size: 13.5))
                        .lineSpacing(3.5)
                        .lineLimit(2...5)
                        .foregroundStyle(theme.inkPrimary)
                        .frame(maxWidth: .infinity, minHeight: 42, alignment: .topLeading)
                    }
                }
                .padding(.horizontal, 4)

                if store.studioMode == .video && !isSnapshotRendering {
                    HStack(spacing: 7) {
                        Image(systemName: "waveform")
                            .font(.system(size: 11, weight: .medium))
                            .foregroundStyle(theme.sage)
                        TextField(
                            store.L("环境音与音效描述（可选 · 32 kHz 立体声同步合成，例：细雨打在塑料伞面、脚步踏过水洼）", "Optional soundscape / foley (32 kHz stereo sync, e.g., soft rain on vinyl umbrella, footsteps in puddles)"),
                            text: $store.videoAudioPromptText
                        )
                        .textFieldStyle(.plain)
                        .font(.system(size: 12))
                        .foregroundStyle(theme.inkSecondary)
                    }
                    .padding(.horizontal, 10)
                    .padding(.vertical, 6)
                    .background(theme.well.opacity(0.75))
                    .clipShape(RoundedRectangle(cornerRadius: 8, style: .continuous))
                }

                ViewThatFits(in: .horizontal) {
                    HStack(spacing: 8) {
                        if store.studioMode == .video {
                            videoSizePickerControl
                            videoDurationPickerControl
                            videoPresetPickerControl
                        } else {
                            if store.studioMode == .edit {
                                editModelBadgeControl
                            } else {
                                modelPickerControl
                            }
                            sizePickerControl
                            presetPickerControl
                        }
                        seedPillControl
                        Spacer(minLength: 6)
                        generateCTAButton
                    }

                    VStack(spacing: 8) {
                        HStack(spacing: 8) {
                            if store.studioMode == .video {
                                videoSizePickerControl
                                videoDurationPickerControl
                            } else {
                                if store.studioMode == .edit {
                                    editModelBadgeControl
                                } else {
                                    modelPickerControl
                                }
                                sizePickerControl
                            }
                            Spacer()
                        }
                        HStack(spacing: 8) {
                            if store.studioMode == .video {
                                videoPresetPickerControl
                            } else {
                                presetPickerControl
                            }
                            seedPillControl
                            Spacer()
                            generateCTAButton
                        }
                    }
                }
            }
            .padding(14)
            .background(theme.surface)
            .clipShape(RoundedRectangle(cornerRadius: 15, style: .continuous))
            .overlay(
                RoundedRectangle(cornerRadius: 15, style: .continuous)
                    .strokeBorder(theme.hairlineStrong, lineWidth: 0.8)
            )
            .overlay(alignment: .top) {
                if store.isBusyGenerating {
                    GeometryReader { geo in
                        let pct = CGFloat(min(max(store.serverStatus.progress.percent, 6), 100)) / 100.0
                        Capsule()
                            .fill(theme.terracotta)
                            .frame(width: geo.size.width * pct, height: 2.2)
                            .animation(.spring(response: 0.35, dampingFraction: 0.88), value: pct)
                    }
                    .frame(height: 2.2)
                    .padding(.horizontal, 12)
                }
            }
            .shadow(
                color: .black.opacity(theme.isDark ? 0.30 : 0.05),
                radius: 16,
                y: 5
            )
        }
        .frame(maxWidth: 820)
        .padding(.horizontal, 22)
        .padding(.top, 6)
        .padding(.bottom, 18)
    }

    private var modelPickerControl: some View {
        SlidingSegmentedControl(
            items: [
                .init(value: "z-image-turbo", title: "Z-Image"),
                .init(value: "qwen-image-2.1-turbo", title: "Qwen 2.1"),
                .init(value: "flux1-schnell-turbo", title: "FLUX.1")
            ],
            selection: $store.selectedModelID,
            theme: theme,
            itemPaddingH: 8.5
        )
    }

    private var sizePickerControl: some View {
        SlidingSegmentedControl(
            items: [
                .init(value: 512, title: "512"),
                .init(value: 768, title: "768"),
                .init(value: 1024, title: "1024")
            ],
            selection: $store.selectedSize,
            theme: theme,
            monospaced: true,
            itemPaddingH: 8.5
        )
    }

    private var presetPickerControl: some View {
        SlidingSegmentedControl(
            items: [
                .init(value: "fast", title: store.L("极速", "Fast")),
                .init(value: "balanced", title: store.L("均衡", "Balanced")),
                .init(value: "exact", title: store.L("无损", "Exact"))
            ],
            selection: $store.selectedPresetID,
            theme: theme,
            itemPaddingH: 8.5
        )
    }

    private var seedPillControl: some View {
        HStack(spacing: 4) {
            Image(systemName: "number")
                .font(.system(size: 10, weight: .medium))
                .foregroundStyle(theme.inkTertiary)

            Group {
                if isSnapshotRendering {
                    Text(store.seedText.isEmpty ? store.L("随机", "Auto") : store.seedText)
                        .font(.system(size: 11, weight: .medium, design: .monospaced))
                        .monospacedDigit()
                        .foregroundStyle(store.seedText.isEmpty ? theme.inkTertiary : theme.inkPrimary)
                        .lineLimit(1)
                        .frame(width: 68, alignment: .leading)
                } else {
                    TextField(store.L("随机", "Auto"), text: $store.seedText)
                        .textFieldStyle(.plain)
                        .font(.system(size: 11, weight: .medium, design: .monospaced))
                        .monospacedDigit()
                        .foregroundStyle(theme.inkPrimary)
                        .frame(width: 68)
                }
            }

            Button {
                store.randomizeSeed()
            } label: {
                Image(systemName: "dice")
                    .font(.system(size: 11.5, weight: .medium))
                    .foregroundStyle(theme.inkSecondary)
                    .frame(width: 24, height: 24)
                    .contentShape(RoundedRectangle(cornerRadius: 6, style: .continuous))
            }
            .buttonStyle(TactilePressButtonStyle(pressedScale: 0.9))
            .pointingHandCursor()
            .help(store.L("随机种子 (⇧⌘R)", "Randomize Seed (⇧⌘R)"))
        }
        .padding(.leading, 10)
        .padding(.trailing, 4)
        .frame(height: 33)
        .background(theme.well)
        .clipShape(RoundedRectangle(cornerRadius: 9.5, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: 9.5, style: .continuous)
                .strokeBorder(theme.hairline, lineWidth: 0.75)
        )
    }

    private var editComposerContextStrip: some View {
        HStack(spacing: 8) {
            if let src = store.editSourceImage {
                Image(nsImage: src)
                    .resizable()
                    .aspectRatio(contentMode: .fill)
                    .frame(width: 22, height: 22)
                    .clipShape(RoundedRectangle(cornerRadius: 5, style: .continuous))
                    .overlay(
                        RoundedRectangle(cornerRadius: 5, style: .continuous)
                            .strokeBorder(theme.hairlineStrong, lineWidth: 0.7)
                    )
            }

            HStack(spacing: 5) {
                Circle()
                    .fill(store.hasActiveMask ? theme.terracotta : theme.inkTertiary)
                    .frame(width: 6, height: 6)
                Text(
                    store.hasActiveMask
                        ? store.L("已标注局部遮罩 · 框外零漂移", "Masked Region · Outside Locked")
                        : store.L("全图自然语言编辑", "Full-Image Natural Language Edit")
                )
                .font(.system(size: 11, weight: .medium))
                .foregroundStyle(store.hasActiveMask ? theme.terracotta : theme.inkSecondary)
                .lineLimit(1)
            }
            .padding(.horizontal, 8)
            .frame(height: 23)
            .background(store.hasActiveMask ? theme.terracotta.opacity(theme.isDark ? 0.14 : 0.09) : theme.well)
            .clipShape(Capsule())

            // Reference image thumbnails + add button
            ForEach(store.editReferenceAttachments) { att in
                ZStack(alignment: .topTrailing) {
                    if let thumb = store.referenceThumbnail(for: att) {
                        Image(nsImage: thumb)
                            .resizable()
                            .aspectRatio(contentMode: .fill)
                            .frame(width: 22, height: 22)
                            .clipShape(RoundedRectangle(cornerRadius: 5, style: .continuous))
                            .overlay(
                                RoundedRectangle(cornerRadius: 5, style: .continuous)
                                    .strokeBorder(theme.hairlineStrong, lineWidth: 0.7)
                            )
                    }
                    Button {
                        store.removeReferenceAttachment(att.id)
                    } label: {
                        Image(systemName: "xmark.circle.fill")
                            .font(.system(size: 10))
                            .foregroundStyle(theme.inkPrimary)
                            .background(Circle().fill(theme.surfaceElevated))
                    }
                    .buttonStyle(.plain)
                    .offset(x: 4, y: -4)
                    .pointingHandCursor()
                }
            }

            if store.editReferenceAttachments.count < 4 {
                Button {
                    store.addReferenceImageFromDisk()
                } label: {
                    HStack(spacing: 3) {
                        Image(systemName: "plus")
                            .font(.system(size: 9.5, weight: .semibold))
                        Text(store.L("参考图", "Ref"))
                            .font(.system(size: 11, weight: .medium))
                    }
                    .foregroundStyle(theme.inkSecondary)
                    .padding(.horizontal, 7)
                    .frame(height: 23)
                    .background(theme.well)
                    .clipShape(Capsule())
                    .overlay(Capsule().strokeBorder(theme.hairline, lineWidth: 0.7))
                }
                .buttonStyle(TactilePressButtonStyle(pressedScale: 0.95))
                .pointingHandCursor()
                .help(store.L("添加多图参考（风格 / 物品 / 人物）", "Attach reference images (up to 4)"))
            }

            Spacer(minLength: 4)

            // AI Rewrite Instruction Button
            Button {
                store.runEnhanceEditPrompt()
            } label: {
                HStack(spacing: 4) {
                    if store.isEnhancingPrompt {
                        ProgressView().controlSize(.mini)
                    } else {
                        Image(systemName: "wand.and.stars")
                            .font(.system(size: 10.5, weight: .medium))
                    }
                    Text(store.L("AI 润色", "Refine"))
                        .font(.system(size: 11, weight: .medium))
                }
                .foregroundStyle(theme.inkSecondary)
                .padding(.horizontal, 8)
                .frame(height: 23)
                .background(theme.well)
                .clipShape(Capsule())
                .overlay(Capsule().strokeBorder(theme.hairline, lineWidth: 0.7))
            }
            .buttonStyle(TactilePressButtonStyle(pressedScale: 0.95))
            .disabled(
                store.editPromptText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
                    || store.editSourceImage == nil
                    || store.isBusyGenerating
            )
            .pointingHandCursor()
            .help(store.L("用 Qwen3-VL 润色简短指令", "Expand terse edit instruction with Qwen3-VL"))

            // Strength & Feather Popover Button
            let customFineTune = store.editStrength < 0.99 || store.editMaskFeather != 8
            Button {
                store.showEditFineTunePopover.toggle()
            } label: {
                HStack(spacing: 4) {
                    Image(systemName: "slider.horizontal.3")
                        .font(.system(size: 10.5, weight: .medium))
                    Text(store.L("精调", "Tune"))
                        .font(.system(size: 11, weight: .medium))
                    if customFineTune {
                        Circle().fill(theme.terracotta).frame(width: 5, height: 5)
                    }
                }
                .foregroundStyle(customFineTune ? theme.terracotta : theme.inkSecondary)
                .padding(.horizontal, 8)
                .frame(height: 23)
                .background(customFineTune ? theme.terracotta.opacity(0.10) : theme.well)
                .clipShape(Capsule())
                .overlay(
                    Capsule().strokeBorder(
                        customFineTune ? theme.terracotta.opacity(0.28) : theme.hairline,
                        lineWidth: 0.7
                    )
                )
            }
            .buttonStyle(TactilePressButtonStyle(pressedScale: 0.95))
            .pointingHandCursor()
            .popover(isPresented: $store.showEditFineTunePopover, arrowEdge: .top) {
                EditFineTunePopoverView(store: store, theme: theme)
            }
        }
        .padding(.horizontal, 4)
    }

    private var videoComposerContextStrip: some View {
        let pol = store.effectiveVideoPolicy
        return HStack(spacing: 8) {
            HStack(spacing: 5) {
                Circle().fill(theme.sage).frame(width: 6, height: 6)
                Text("MiniMax-H3 · 33.1B AV")
                    .font(.system(size: 11, weight: .semibold))
                    .foregroundStyle(theme.inkPrimary)
            }
            Text("·")
                .foregroundStyle(theme.inkTertiary)
            Text(pol.executionMode)
                .font(.system(size: 10.5, weight: .medium, design: .monospaced))
                .foregroundStyle(theme.inkSecondary)
                .lineLimit(1)
            Spacer(minLength: 6)
            Text("Sol-H3-VAE · 32 kHz")
                .font(.system(size: 10.5, weight: .medium, design: .monospaced))
                .foregroundStyle(theme.sage)
        }
        .padding(.horizontal, 4)
    }

    private var videoSizePickerControl: some View {
        SlidingSegmentedControl(
            items: [
                .init(value: ModelSizeSpec(width: 832, height: 480), title: "480p"),
                .init(value: ModelSizeSpec(width: 960, height: 544), title: "544p"),
                .init(value: ModelSizeSpec(width: 1280, height: 704), title: "704p")
            ],
            selection: $store.selectedVideoSize,
            theme: theme,
            monospaced: true,
            itemPaddingH: 8.5
        )
    }

    private var videoDurationPickerControl: some View {
        SlidingSegmentedControl(
            items: [
                .init(value: 56, title: "2.3s"),
                .init(value: 73, title: "3.0s"),
                .init(value: 124, title: "5.2s")
            ],
            selection: $store.selectedVideoFrames,
            theme: theme,
            monospaced: true,
            itemPaddingH: 8.5
        )
    }

    private var videoPresetPickerControl: some View {
        SlidingSegmentedControl(
            items: [
                .init(value: "fast", title: store.L("4步极速", "4-Step")),
                .init(value: "exact", title: store.L("8步原味", "8-Step"))
            ],
            selection: $store.selectedVideoPresetID,
            theme: theme,
            itemPaddingH: 8.5
        )
    }

    private var editModelBadgeControl: some View {
        HStack(spacing: 6) {
            Circle()
                .fill(theme.sage)
                .frame(width: 6, height: 6)
            Text("Qwen 2.1")
                .font(.system(size: 11.5, weight: .semibold))
                .foregroundStyle(theme.inkPrimary)
            Text(store.L("原生编辑", "Edit"))
                .font(.system(size: 10.5, weight: .medium))
                .foregroundStyle(theme.inkSecondary)
        }
        .padding(.horizontal, 11)
        .frame(height: 33)
        .background(theme.well)
        .clipShape(RoundedRectangle(cornerRadius: 9.5, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: 9.5, style: .continuous)
                .strokeBorder(theme.hairline, lineWidth: 0.75)
        )
        .help(store.L("与文生图共用同一份 Qwen-Image-2.1-Turbo 权重与 32 层 ANE 缓存", "Shares the exact resident Qwen-Image-2.1-Turbo weights & 32-layer ANE pool"))
    }

    private var generateCTAButton: some View {
        let runningTitle: String = {
            if store.isRunningAutoMask {
                return store.L("定位中…", "Locating...")
            }
            let pct = store.serverStatus.progress.percent
            if pct > 0 && pct < 100 {
                return "\(pct)%"
            }
            return store.studioMode == .edit ? store.L("编辑中…", "Editing...") : store.L("生成中…", "Running...")
        }()

        let idleTitle: String = {
            if store.studioMode == .edit {
                return store.hasActiveMask ? store.L("局部重绘", "Inpaint") : store.L("编辑生成", "Edit")
            }
            if store.studioMode == .video {
                return store.L("生成视频", "Render")
            }
            return store.L("生成", "Generate")
        }()

        let idleSymbol: String = {
            if store.studioMode == .edit {
                return store.hasActiveMask ? "paintbrush.pointed.fill" : "wand.and.stars"
            }
            if store.studioMode == .video {
                return "film.stack"
            }
            return "sparkles"
        }()

        return AtelierPrimaryButton(
            title: store.isBusyGenerating ? runningTitle : idleTitle,
            symbol: store.isBusyGenerating ? nil : idleSymbol,
            theme: theme,
            isBusy: store.isBusyGenerating,
            disabled: !store.canTriggerPrimaryStudioAction,
            height: 34
        ) {
            store.performPrimaryStudioAction()
        }
    }

    private func inlineDownloadBanner(_ dl: ModelDownloadProgress) -> some View {
        VStack(alignment: .leading, spacing: 7) {
            HStack(spacing: 8) {
                Text(store.L("正在下载 \(store.selectedModelRecord?.shortName ?? dl.modelID)", "Downloading \(store.selectedModelRecord?.shortName ?? dl.modelID)"))
                    .font(.system(size: 12, weight: .semibold))
                    .foregroundStyle(theme.inkPrimary)

                Spacer()

                HStack(spacing: 8) {
                    if !dl.formattedBytes.isEmpty {
                        Text(dl.formattedBytes)
                            .font(.system(size: 11, design: .monospaced))
                            .monospacedDigit()
                            .foregroundStyle(theme.inkSecondary)
                    }
                    if !dl.formattedSpeed.isEmpty {
                        Text(dl.formattedSpeed)
                            .font(.system(size: 11, design: .monospaced))
                            .monospacedDigit()
                            .foregroundStyle(theme.inkSecondary)
                    }
                    Text(String(format: "%.1f%%", dl.percent))
                        .font(.system(size: 11.5, weight: .semibold, design: .monospaced))
                        .monospacedDigit()
                        .foregroundStyle(theme.terracotta)

                    AtelierSecondaryButton(
                        title: store.L("暂停", "Pause"),
                        theme: theme,
                        compact: true
                    ) {
                        store.cancelModelDownload(dl.modelID)
                    }
                }
            }

            ProgressTrackBar(fraction: dl.fraction, tint: theme.terracotta, theme: theme, height: 5)
        }
        .padding(.horizontal, 15)
        .padding(.vertical, 11)
        .background(theme.surfaceElevated)
        .clipShape(RoundedRectangle(cornerRadius: 12, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: 12, style: .continuous)
                .strokeBorder(theme.hairlineStrong, lineWidth: 0.8)
        )
    }

    private func missingModelPromptBanner(_ record: ModelRecord) -> some View {
        HStack(spacing: 10) {
            Image(systemName: "arrow.down.circle")
                .font(.system(size: 13.5, weight: .medium))
                .foregroundStyle(theme.terracotta)

            Text(store.L("本机尚未下载 \(record.shortName) 模型权重", "\(record.shortName) weights are not downloaded yet"))
                .font(.system(size: 12, weight: .medium))
                .foregroundStyle(theme.inkPrimary)
                .lineLimit(1)

            Spacer()

            AtelierSecondaryButton(
                title: store.L("一键下载权重", "Download Model"),
                symbol: "arrow.down.to.line",
                theme: theme,
                compact: true
            ) {
                store.downloadModel(record.id)
            }
        }
        .padding(.horizontal, 14)
        .padding(.vertical, 9)
        .background(theme.surfaceElevated)
        .clipShape(RoundedRectangle(cornerRadius: 11, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: 11, style: .continuous)
                .strokeBorder(theme.hairlineStrong, lineWidth: 0.8)
        )
    }

    private var offlineEnginePromptBanner: some View {
        Group {
            if store.isBootstrappingRuntime {
                VStack(alignment: .leading, spacing: 8) {
                    HStack(spacing: 8) {
                        ProgressView()
                            .controlSize(.small)
                        Text(store.bootstrapStatusMessage.isEmpty ? store.L("正在一键配置本机异构环境…", "Setting up local Apple Silicon runtime...") : store.bootstrapStatusMessage)
                            .font(.system(size: 12, weight: .medium))
                            .foregroundStyle(theme.inkPrimary)
                            .lineLimit(1)
                        Spacer()
                        Text("\(Int(round(store.bootstrapProgress * 100)))%")
                            .font(.system(size: 11, weight: .semibold, design: .monospaced))
                            .monospacedDigit()
                            .foregroundStyle(theme.terracotta)
                    }
                    ProgressTrackBar(fraction: store.bootstrapProgress, tint: theme.terracotta, theme: theme, height: 5)
                }
            } else if store.needsRuntimeBootstrap {
                HStack(spacing: 10) {
                    Circle()
                        .fill(theme.terracotta)
                        .frame(width: 6.5, height: 6.5)

                    Text(
                        store.L(
                            "首次运行 · 一键为 \(store.effectiveChip.shortBadge) 部署 MLX + ANE 环境并自动标定最佳性能",
                            "First run — one-click MLX + ANE setup & Auto-Nash calibration for \(store.effectiveChip.shortBadge)"
                        )
                    )
                    .font(.system(size: 12, weight: .medium))
                    .foregroundStyle(theme.inkPrimary)
                    .lineLimit(1)

                    Spacer()

                    AtelierPrimaryButton(
                        title: store.L("一键配置环境", "One-Click Setup"),
                        symbol: "wand.and.stars",
                        theme: theme,
                        height: 30
                    ) {
                        store.bootstrapLocalRuntime()
                    }
                }
            } else {
                HStack(spacing: 10) {
                    Circle()
                        .fill(theme.ochre)
                        .frame(width: 6.5, height: 6.5)

                    Text(
                        store.studioMode == .video
                            ? store.L("本地推理引擎未启动，启动后可自由选择要加载的视频或生图模型", "Start the local engine, then pick which model to load")
                            : store.L("本地推理引擎未启动，启动后可自由选择要加载的模型（不强占内存）", "Start the local engine — no model is preloaded until you choose")
                    )
                        .font(.system(size: 12, weight: .medium))
                        .foregroundStyle(theme.inkSecondary)
                        .lineLimit(1)

                    Spacer()

                    AtelierSecondaryButton(
                        title: store.isStartingServer ? store.L("正在启动…", "Starting...") : store.L("启动引擎", "Start Engine"),
                        symbol: "bolt.fill",
                        theme: theme,
                        disabled: store.isStartingServer,
                        compact: true
                    ) {
                        store.startServer()
                    }
                }
            }
        }
        .padding(.horizontal, 14)
        .padding(.vertical, 9)
        .background(theme.surfaceElevated)
        .clipShape(RoundedRectangle(cornerRadius: 11, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: 11, style: .continuous)
                .strokeBorder(store.needsRuntimeBootstrap ? theme.terracotta.opacity(0.35) : theme.hairline, lineWidth: 0.85)
        )
    }

    private var idleSelectModelBanner: some View {
        let readyModels = store.models.filter(\.downloaded)
        return HStack(spacing: 10) {
            Circle()
                .fill(theme.sage)
                .frame(width: 6.5, height: 6.5)

            Text(
                readyModels.isEmpty
                    ? store.L("引擎已在线，请先在「引擎」页下载模型权重", "Engine online — download a model in the Engine tab")
                    : store.L("引擎已在线 · 选择要加载的模型：", "Engine online — choose a model to load:")
            )
            .font(.system(size: 12, weight: .medium))
            .foregroundStyle(theme.inkSecondary)
            .lineLimit(1)

            Spacer(minLength: 6)

            if !readyModels.isEmpty {
                HStack(spacing: 6) {
                    ForEach(readyModels) { model in
                        AtelierSecondaryButton(
                            title: model.shortName,
                            symbol: model.isVideoModel ? "film" : "sparkles",
                            theme: theme,
                            disabled: store.isMutatingModel,
                            compact: true
                        ) {
                            store.loadModelAndAlignMode(model.id)
                        }
                    }
                }
            }
        }
        .padding(.horizontal, 14)
        .padding(.vertical, 8.5)
        .background(theme.surfaceElevated)
        .clipShape(RoundedRectangle(cornerRadius: 11, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: 11, style: .continuous)
                .strokeBorder(theme.sage.opacity(0.32), lineWidth: 0.9)
        )
    }
}

// MARK: - Studio Clean Editorial Inspector

struct StudioInspectorView: View {
    @ObservedObject var store: EngineStore
    let theme: InstrumentTheme

    var body: some View {
        VStack(spacing: 0) {
            HStack {
                Text(store.L("作品详情", "Synthesis Detail"))
                    .font(.system(size: 13, weight: .semibold))
                    .foregroundStyle(theme.inkPrimary)
                Spacer()
                AtelierIconButton(
                    symbol: "xmark",
                    tooltip: store.L("收起面板 (⌘I)", "Close Inspector (⌘I)"),
                    theme: theme,
                    size: 26
                ) {
                    withAnimation(DS.Motion.panelSpring) {
                        store.showInspector = false
                    }
                }
            }
            .padding(.horizontal, 18)
            .frame(height: 50)

            Rectangle().fill(theme.hairline).frame(height: 1)

            SnapshotSafeScrollContainer {
                if let item = store.activeStudioItem {
                    VStack(alignment: .leading, spacing: 22) {
                        VStack(alignment: .leading, spacing: 10) {
                            inspectorSectionHeader(store.L("参数规格", "Specifications"))

                            VStack(spacing: 8) {
                                inspectorKeyValue(store.L("模型", "Model"), item.modelDisplayName)
                                inspectorKeyValue(store.L("尺寸", "Dimensions"), "\(item.width) × \(item.height)")
                                inspectorKeyValue(store.L("档位", "Quality"), localizedPresetLabel(item.presetID))
                                HStack {
                                    Text(store.L("随机种子", "Seed"))
                                        .font(.system(size: 12))
                                        .foregroundStyle(theme.inkSecondary)
                                    Spacer()
                                    Button {
                                        store.copyText(String(item.seed), label: store.L("种子", "seed"))
                                    } label: {
                                        HStack(spacing: 4) {
                                            Text(String(item.seed))
                                                .font(.system(size: 11.5, weight: .medium, design: .monospaced))
                                                .monospacedDigit()
                                            Image(systemName: "doc.on.doc")
                                                .font(.system(size: 10))
                                        }
                                        .foregroundStyle(theme.inkPrimary)
                                    }
                                    .buttonStyle(.plain)
                                    .pointingHandCursor()
                                }
                                inspectorKeyValue(
                                    store.L("峰值内存", "Peak Memory"),
                                    String(format: "%.2f GB", item.telemetry.peakMemoryGB)
                                )
                                if item.isEditResult {
                                    inspectorKeyValue(
                                        store.L("编辑模式", "Edit Mode"),
                                        (item.maskUsed == true)
                                            ? store.L("局部遮罩重绘", "Masked Inpaint")
                                            : store.L("全图指令编辑", "Instruction Edit")
                                    )
                                    if let st = item.strength, st < 0.99 {
                                        inspectorKeyValue(
                                            store.L("重绘强度", "Strength"),
                                            String(format: "%.2f", st)
                                        )
                                    }
                                    inspectorKeyValue(
                                        "Prefix-KV",
                                        item.telemetry.prefixCacheHit
                                            ? store.L("缓存命中 (0.00s)", "Cache Hit (0.00s)")
                                            : String(format: "%.2fs", item.telemetry.prefixCacheSeconds)
                                    )
                                }
                            }
                        }

                        Rectangle().fill(theme.hairline).frame(height: 1)

                        VStack(alignment: .leading, spacing: 11) {
                            HStack {
                                inspectorSectionHeader(store.L("耗时分布", "Stage Timing"))
                                Spacer()
                                Text(String(format: "%.2fs", item.telemetry.totalSeconds))
                                    .font(.system(size: 12, weight: .semibold, design: .monospaced))
                                    .monospacedDigit()
                                    .foregroundStyle(theme.inkPrimary)
                            }

                            proportionalTimingBar(item.telemetry)

                            HStack(spacing: 0) {
                                stageLegendCell(store.L("编码", "Encode"), seconds: item.telemetry.textEncodeSeconds, color: theme.sage)
                                stageLegendCell(store.L("去噪", "Denoise"), seconds: item.telemetry.ditSeconds, color: theme.slate)
                                stageLegendCell(store.L("解码", "Decode"), seconds: item.telemetry.vaeSeconds, color: theme.ochre)
                            }
                        }

                        if !item.telemetry.perStepSeconds.isEmpty {
                            Rectangle().fill(theme.hairline).frame(height: 1)

                            VStack(alignment: .leading, spacing: 10) {
                                HStack {
                                    inspectorSectionHeader(store.L("去噪步序", "Step Cadence"))
                                    Spacer()
                                    Text(
                                        store.L(
                                            "\(item.telemetry.computedSteps)/\(item.telemetry.totalSteps) 步实算",
                                            "\(item.telemetry.computedSteps)/\(item.telemetry.totalSteps) steps"
                                        )
                                    )
                                    .font(.system(size: 11, design: .monospaced))
                                    .monospacedDigit()
                                    .foregroundStyle(theme.inkSecondary)
                                }

                                let steps = item.telemetry.perStepSeconds
                                let maxStep = max(steps.max() ?? 1.0, 0.1)
                                VStack(spacing: 6) {
                                    ForEach(Array(steps.enumerated()), id: \.offset) { idx, sec in
                                        let isCached = sec < 0.05
                                        HStack(spacing: 8) {
                                            Text(String(format: "%02d", idx + 1))
                                                .font(.system(size: 10.5, design: .monospaced))
                                                .monospacedDigit()
                                                .foregroundStyle(theme.inkTertiary)
                                                .frame(width: 20, alignment: .leading)

                                            GeometryReader { geo in
                                                ZStack(alignment: .leading) {
                                                    Capsule().fill(theme.well)
                                                    Capsule()
                                                        .fill(isCached ? theme.sage.opacity(0.45) : theme.slate)
                                                        .frame(
                                                            width: isCached
                                                                ? 8
                                                                : max(6, geo.size.width * CGFloat(sec / maxStep))
                                                        )
                                                }
                                            }
                                            .frame(height: 5)

                                            Text(isCached ? store.L("复用", "Skip") : String(format: "%.2fs", sec))
                                                .font(.system(size: 10.5, weight: .medium, design: .monospaced))
                                                .monospacedDigit()
                                                .foregroundStyle(isCached ? theme.sage : theme.inkSecondary)
                                                .frame(width: 40, alignment: .trailing)
                                        }
                                    }
                                }
                            }
                        }

                        Rectangle().fill(theme.hairline).frame(height: 1)

                        VStack(alignment: .leading, spacing: 10) {
                            HStack {
                                inspectorSectionHeader(store.L("画面描述", "Prompt"))
                                Spacer()
                                Button(store.L("复制", "Copy")) {
                                    store.copyText(item.prompt, label: store.L("提示词", "prompt"))
                                }
                                .buttonStyle(.plain)
                                .font(.system(size: 11.5, weight: .medium))
                                .foregroundStyle(theme.terracotta)
                                .pointingHandCursor()
                            }

                            Text(item.prompt)
                                .font(.system(size: 12))
                                .lineSpacing(3.5)
                                .foregroundStyle(theme.inkSecondary)
                                .textSelection(.enabled)
                        }
                    }
                    .padding(18)
                } else {
                    Text(store.L("生成或选择作品后查看详情", "Select or generate an artwork to inspect"))
                        .font(.system(size: 12))
                        .foregroundStyle(theme.inkTertiary)
                        .padding(24)
                }
            }
        }
        .background(theme.rail.opacity(theme.isDark ? 0.88 : 0.55))
    }

    private func inspectorSectionHeader(_ title: String) -> some View {
        Text(title)
            .font(.system(size: 11.5, weight: .semibold))
            .foregroundStyle(theme.inkPrimary)
    }

    private func inspectorKeyValue(_ key: String, _ value: String) -> some View {
        HStack {
            Text(key)
                .font(.system(size: 12))
                .foregroundStyle(theme.inkSecondary)
            Spacer(minLength: 8)
            Text(value)
                .font(.system(size: 11.5, weight: .medium, design: .monospaced))
                .monospacedDigit()
                .foregroundStyle(theme.inkPrimary)
                .lineLimit(1)
        }
    }

    private func proportionalTimingBar(_ t: GenerationTelemetry) -> some View {
        let total = max(t.textEncodeSeconds + t.ditSeconds + t.vaeSeconds, 0.01)
        return GeometryReader { geo in
            let usable = max(geo.size.width - 4, 12)
            let w1 = usable * CGFloat(t.textEncodeSeconds / total)
            let w2 = usable * CGFloat(t.ditSeconds / total)
            let w3 = max(2, usable - w1 - w2)

            HStack(spacing: 2) {
                RoundedRectangle(cornerRadius: 2.5).fill(theme.sage).frame(width: max(2, w1))
                RoundedRectangle(cornerRadius: 2.5).fill(theme.slate).frame(width: max(4, w2))
                RoundedRectangle(cornerRadius: 2.5).fill(theme.ochre).frame(width: w3)
            }
        }
        .frame(height: 7)
    }

    private func stageLegendCell(_ label: String, seconds: Double, color: Color) -> some View {
        VStack(alignment: .leading, spacing: 3) {
            HStack(spacing: 5) {
                Circle().fill(color).frame(width: 5.5, height: 5.5)
                Text(label)
                    .font(.system(size: 10.5))
                    .foregroundStyle(theme.inkSecondary)
            }
            Text(String(format: "%.2fs", seconds))
                .font(.system(size: 11.5, weight: .semibold, design: .monospaced))
                .monospacedDigit()
                .foregroundStyle(theme.inkPrimary)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
    }

    private func localizedPresetLabel(_ raw: String) -> String {
        switch raw.lowercased() {
        case "fast", "turbo": return store.L("极速", "Fast")
        case "exact": return store.L("无损", "Exact")
        default: return store.L("均衡", "Balanced")
        }
    }
}

// MARK: - 2. GALLERY WORKSPACE (Grid + Silky Modal Lightbox + macOS Finder Gallery Mode)

struct GalleryView: View {
    @ObservedObject var store: EngineStore
    let theme: InstrumentTheme
    @Environment(\.isSnapshotRendering) private var isSnapshotRendering

    @State private var itemPendingDelete: GalleryItem?
    @State private var confirmBatchDelete: Bool = false
    @State private var stageHovered: Bool = false
    @State private var lightboxStageHovered: Bool = false

    private let gridColumns = [
        GridItem(.adaptive(minimum: 198, maximum: 280), spacing: 18)
    ]

    var body: some View {
        GeometryReader { outerGeo in
            let isFinderMode = (store.galleryDisplayMode == .finder) && !store.isGallerySelectionMode

            ZStack {
                // Base gallery workspace — NEVER squeezed or reflowed when clicking a card!
                VStack(spacing: 0) {
                    galleryHeaderToolbar

                    if store.isGallerySelectionMode {
                        batchSelectionBar
                            .transition(.move(edge: .top).combined(with: .opacity))
                    }

                    Rectangle()
                        .fill(theme.hairline)
                        .frame(height: 1)

                    if store.filteredGalleryItems.isEmpty {
                        emptyGalleryPlaceholder
                    } else if isFinderMode {
                        finderGalleryWorkspace
                            .transition(.opacity)
                    } else {
                        gridContactSheetWorkspace
                            .transition(.opacity)
                    }
                }
                .frame(maxWidth: .infinity, maxHeight: .infinity)
                .background(theme.canvas)
                .animation(.easeInOut(duration: 0.2), value: isFinderMode)
                .animation(DS.Motion.quickSpring, value: store.isGallerySelectionMode)

                // Silky Modal Lightbox Overlay (zero layout shift on the underlying grid!)
                if let modalItem = store.lightboxItem, !isSnapshotRendering {
                    galleryLightboxOverlay(modalItem, viewport: outerGeo.size)
                        .zIndex(50)
                }
            }
            .focusable(true)
            .focusEffectDisabled()
            .onKeyPress(.escape) {
                if store.lightboxItemID != nil {
                    store.closeLightbox()
                    return .handled
                }
                return .ignored
            }
            .onKeyPress(.leftArrow) {
                if store.lightboxItemID != nil {
                    store.stepLightbox(delta: -1)
                    return .handled
                }
                if store.galleryDisplayMode == .finder && !store.isGallerySelectionMode {
                    store.stepFinderSelection(delta: -1)
                    return .handled
                }
                return .ignored
            }
            .onKeyPress(.rightArrow) {
                if store.lightboxItemID != nil {
                    store.stepLightbox(delta: 1)
                    return .handled
                }
                if store.galleryDisplayMode == .finder && !store.isGallerySelectionMode {
                    store.stepFinderSelection(delta: 1)
                    return .handled
                }
                return .ignored
            }
            .onKeyPress(.space) {
                if store.lightboxItemID != nil {
                    store.closeLightbox()
                    return .handled
                }
                if store.galleryDisplayMode == .finder, let active = store.activeFinderItem {
                    store.openLightbox(for: active)
                    return .handled
                }
                return .ignored
            }
            .confirmationDialog(
                store.L("确定要将此作品移至废纸篓吗？", "Move this capture to Trash?"),
                isPresented: Binding(
                    get: { itemPendingDelete != nil },
                    set: { if !$0 { itemPendingDelete = nil } }
                ),
                titleVisibility: .visible
            ) {
                Button(store.L("移至废纸篓", "Move to Trash"), role: .destructive) {
                    if let target = itemPendingDelete {
                        store.deleteGalleryItem(target)
                    }
                    itemPendingDelete = nil
                }
                Button(store.L("取消", "Cancel"), role: .cancel) {
                    itemPendingDelete = nil
                }
            } message: {
                Text(store.L("对应的作品文件与元数据将移入系统废纸篓，随时可恢复。", "The artwork file and metadata will be moved to your macOS Trash."))
            }
            .confirmationDialog(
                store.L("确定要将所选的 \(store.selectedGalleryIDs.count) 张作品移至废纸篓吗？", "Move \(store.selectedGalleryIDs.count) selected captures to Trash?"),
                isPresented: $confirmBatchDelete,
                titleVisibility: .visible
            ) {
                Button(store.L("移至废纸篓 (\(store.selectedGalleryIDs.count))", "Move \(store.selectedGalleryIDs.count) to Trash"), role: .destructive) {
                    store.deleteSelectedGalleryItems()
                }
                Button(store.L("取消", "Cancel"), role: .cancel) {}
            }
        }
    }

    // MARK: - Grid Mode (Full-Width Contact Sheet, Click Opens Silky Modal)

    private var gridContactSheetWorkspace: some View {
        SnapshotSafeScrollContainer {
            LazyVGrid(columns: gridColumns, spacing: 20) {
                ForEach(Array(store.filteredGalleryItems.prefix(isSnapshotRendering ? 9 : 240))) { item in
                    GalleryArtworkCard(
                        item: item,
                        image: store.loadImage(for: item),
                        isSelected: store.isGallerySelectionMode
                            ? store.selectedGalleryIDs.contains(item.id)
                            : (store.lightboxItemID == item.id),
                        isSelectionMode: store.isGallerySelectionMode,
                        language: store.language,
                        theme: theme,
                        onTap: {
                            if store.isGallerySelectionMode {
                                store.toggleGalleryItemSelection(item.id)
                            } else {
                                store.openLightbox(for: item)
                            }
                        },
                        onReuse: { store.reuseInStudio(item) },
                        onEdit: { store.enterEditMode(with: item) },
                        onCopyImage: { store.copyArtwork(item) },
                        onCopyPrompt: { store.copyText(item.prompt, label: store.L("提示词", "prompt")) },
                        onSave: { store.saveArtwork(item) },
                        onReveal: { store.revealInFinder(item) },
                        onDelete: { itemPendingDelete = item }
                    )
                }
            }
            .padding(24)
        }
    }

    // MARK: - Authentic macOS Finder Gallery Mode (Hero Stage + Fixed Info Pane + Bottom Filmstrip)

    private var finderGalleryWorkspace: some View {
        let items = store.filteredGalleryItems
        let active = store.activeFinderItem ?? items.first
        let activeIdx = active.flatMap { cur in items.firstIndex(where: { $0.id == cur.id }) } ?? 0

        return VStack(spacing: 0) {
            // Top Split: Large Hero Preview + Fixed Finder Metadata Inspector
            HStack(spacing: 0) {
                // Hero Stage
                GeometryReader { stageGeo in
                    ZStack {
                        theme.canvas

                        if let active {
                            let maxW = max(stageGeo.size.width - 76, 220)
                            let maxH = max(stageGeo.size.height - 56, 180)
                            let aspect = max(CGFloat(active.width) / max(CGFloat(active.height), 1), 0.35)
                            let fitted = finderFittedSize(maxWidth: maxW, maxHeight: maxH, aspect: aspect)

                            Group {
                                if active.isVideo {
                                    AtelierVideoPlayerView(
                                        videoURL: store.videoFileURL(for: active),
                                        posterImage: store.loadImage(for: active),
                                        durationSeconds: active.durationSeconds ?? 3.0,
                                        hasAudio: active.hasAudio ?? true,
                                        width: fitted.width,
                                        height: fitted.height,
                                        theme: theme
                                    )
                                } else if let img = store.loadImage(for: active) {
                                    Image(nsImage: img)
                                        .resizable()
                                        .interpolation(.high)
                                        .aspectRatio(contentMode: .fit)
                                        .frame(width: fitted.width, height: fitted.height)
                                        .clipShape(RoundedRectangle(cornerRadius: 10, style: .continuous))
                                        .padding(6)
                                        .background(theme.surface)
                                        .clipShape(RoundedRectangle(cornerRadius: 14, style: .continuous))
                                        .overlay(
                                            RoundedRectangle(cornerRadius: 14, style: .continuous)
                                                .strokeBorder(theme.hairline, lineWidth: 0.8)
                                        )
                                        .shadow(color: .black.opacity(theme.isDark ? 0.42 : 0.09), radius: 22, y: 10)
                                        .onTapGesture(count: 2) {
                                            store.openLightbox(for: active)
                                        }
                                } else {
                                    RoundedRectangle(cornerRadius: 12, style: .continuous)
                                        .fill(theme.well)
                                        .frame(width: fitted.width, height: fitted.height)
                                        .overlay(
                                            Image(systemName: active.isVideo ? "film" : "photo")
                                                .font(.system(size: 30, weight: .light))
                                                .foregroundStyle(theme.inkTertiary)
                                        )
                                }
                            }
                            .id(active.id)
                            .transition(.opacity)
                            .animation(.easeOut(duration: 0.16), value: active.id)

                            // Subtle floating navigation arrows & Lightbox zoom trigger
                            if items.count > 1 {
                                HStack {
                                    finderEdgeNavButton(
                                        symbol: "chevron.left",
                                        disabled: activeIdx <= 0,
                                        visible: stageHovered
                                    ) {
                                        store.stepFinderSelection(delta: -1)
                                    }
                                    Spacer()
                                    finderEdgeNavButton(
                                        symbol: "chevron.right",
                                        disabled: activeIdx >= items.count - 1,
                                        visible: stageHovered
                                    ) {
                                        store.stepFinderSelection(delta: 1)
                                    }
                                }
                                .padding(.horizontal, 16)
                            }

                            // Top-right quick expand to Lightbox button
                            VStack {
                                HStack {
                                    Spacer()
                                    Button {
                                        store.openLightbox(for: active)
                                    } label: {
                                        Image(systemName: "arrow.up.left.and.arrow.down.right")
                                            .font(.system(size: 11.5, weight: .medium))
                                            .foregroundStyle(theme.inkPrimary)
                                            .frame(width: 30, height: 30)
                                            .background(.ultraThinMaterial)
                                            .clipShape(Circle())
                                            .overlay(Circle().strokeBorder(theme.hairlineStrong, lineWidth: 0.7))
                                    }
                                    .buttonStyle(TactilePressButtonStyle())
                                    .pointingHandCursor()
                                    .help(store.L("弹窗放大检视 (空格键)", "Open Lightbox (Space)"))
                                    .opacity(stageHovered ? 0.96 : 0.45)
                                    .animation(.easeOut(duration: 0.16), value: stageHovered)
                                }
                                Spacer()
                            }
                            .padding(14)
                        }
                    }
                    .onHover { hovering in
                        stageHovered = hovering
                    }
                }
                .frame(maxWidth: .infinity, maxHeight: .infinity)

                // Fixed Finder Inspector Sidebar (never causes layout jump when switching items)
                if store.showFinderInspector, let active {
                    Rectangle()
                        .fill(theme.hairline)
                        .frame(width: 1)

                    artworkInfoSidebar(active, showCloseButton: false, onClose: {})
                        .frame(width: 288)
                }
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity)

            Rectangle()
                .fill(theme.hairline)
                .frame(height: 1)

            // Bottom macOS Finder Filmstrip Carousel
            VStack(spacing: 0) {
                ScrollViewReader { proxy in
                    ScrollView(.horizontal, showsIndicators: false) {
                        LazyHStack(spacing: 10) {
                            ForEach(items) { item in
                                let isCurrent = (item.id == active?.id)
                                FinderFilmstripTile(
                                    item: item,
                                    image: store.loadImage(for: item),
                                    isSelected: isCurrent,
                                    theme: theme
                                ) {
                                    withAnimation(.spring(response: 0.26, dampingFraction: 0.86)) {
                                        store.selectedGalleryItemID = item.id
                                    }
                                }
                                .id(item.id)
                            }
                        }
                        .padding(.horizontal, 24)
                        .padding(.vertical, 12)
                    }
                    .onChange(of: active?.id) { _, newID in
                        if let newID {
                            withAnimation(.spring(response: 0.30, dampingFraction: 0.86)) {
                                proxy.scrollTo(newID, anchor: .center)
                            }
                        }
                    }
                    .onAppear {
                        if let id = active?.id {
                            proxy.scrollTo(id, anchor: .center)
                        }
                    }
                }
                .frame(height: 92)

                // Subtle Finder Status Footer inside the filmstrip bar
                if let active {
                    HStack(spacing: 10) {
                        Text("\(activeIdx + 1) / \(items.count)")
                            .font(.system(size: 11, weight: .semibold, design: .monospaced))
                            .monospacedDigit()
                            .foregroundStyle(theme.inkSecondary)

                        Text("·")
                            .foregroundStyle(theme.inkTertiary)

                        Text(active.filename)
                            .font(.system(size: 11, design: .monospaced))
                            .foregroundStyle(theme.inkTertiary)
                            .lineLimit(1)
                            .truncationMode(.middle)

                        Spacer()

                        Text(store.L("← / → 切换 · 空格键放大检视", "← / → Navigate · Space for Lightbox"))
                            .font(.system(size: 10.5))
                            .foregroundStyle(theme.inkTertiary)
                    }
                    .padding(.horizontal, 24)
                    .padding(.bottom, 8)
                }
            }
            .background(theme.rail.opacity(theme.isDark ? 0.92 : 0.65))
        }
    }

    private func finderEdgeNavButton(
        symbol: String,
        disabled: Bool,
        visible: Bool,
        action: @escaping () -> Void
    ) -> some View {
        Button(action: action) {
            Image(systemName: symbol)
                .font(.system(size: 14, weight: .semibold))
                .foregroundStyle(theme.inkPrimary)
                .frame(width: 34, height: 34)
                .background(.ultraThinMaterial)
                .clipShape(Circle())
                .overlay(Circle().strokeBorder(theme.hairlineStrong, lineWidth: 0.7))
                .shadow(color: .black.opacity(theme.isDark ? 0.35 : 0.10), radius: 8, y: 3)
        }
        .buttonStyle(TactilePressButtonStyle())
        .pointingHandCursor()
        .disabled(disabled)
        .opacity(disabled ? 0.0 : (visible ? 0.95 : 0.28))
        .animation(.easeOut(duration: 0.16), value: visible)
    }

    private func finderFittedSize(maxWidth: CGFloat, maxHeight: CGFloat, aspect: CGFloat) -> CGSize {
        let boxAspect = maxWidth / max(maxHeight, 1)
        if aspect > boxAspect {
            return CGSize(width: maxWidth, height: maxWidth / aspect)
        } else {
            return CGSize(width: maxHeight * aspect, height: maxHeight)
        }
    }

    // MARK: - Silky Floating Modal Lightbox (Zero Layout Reflow!)

    private func galleryLightboxOverlay(_ item: GalleryItem, viewport: CGSize) -> some View {
        let items = store.filteredGalleryItems
        let idx = items.firstIndex(where: { $0.id == item.id }) ?? 0
        let modalW = min(max(viewport.width - 72, 620), 1160)
        let modalH = min(max(viewport.height - 64, 460), 760)
        let sidebarW: CGFloat = modalW >= 820 ? 304 : 264
        let mediaMaxW = max(modalW - sidebarW - 56, 260)
        let mediaMaxH = max(modalH - 64, 240)
        let aspect = max(CGFloat(item.width) / max(CGFloat(item.height), 1), 0.35)
        let fitted = finderFittedSize(maxWidth: mediaMaxW, maxHeight: mediaMaxH, aspect: aspect)

        return ZStack {
            // Translucent darkroom backdrop — click outside to dismiss smoothly
            Color.black.opacity(theme.isDark ? 0.72 : 0.46)
                .ignoresSafeArea()
                .onTapGesture {
                    store.closeLightbox()
                }
                .transition(.opacity)

            // Floating Theater Card
            HStack(spacing: 0) {
                // Left Media Stage
                ZStack {
                    (theme.isDark ? Color(red: 0.075, green: 0.075, blue: 0.082) : Color(red: 0.945, green: 0.937, blue: 0.922))

                    Group {
                        if item.isVideo {
                            AtelierVideoPlayerView(
                                videoURL: store.videoFileURL(for: item),
                                posterImage: store.loadImage(for: item),
                                durationSeconds: item.durationSeconds ?? 3.0,
                                hasAudio: item.hasAudio ?? true,
                                width: fitted.width,
                                height: fitted.height,
                                theme: theme
                            )
                        } else if let img = store.loadImage(for: item) {
                            Image(nsImage: img)
                                .resizable()
                                .interpolation(.high)
                                .aspectRatio(contentMode: .fit)
                                .frame(width: fitted.width, height: fitted.height)
                                .clipShape(RoundedRectangle(cornerRadius: 10, style: .continuous))
                                .shadow(color: .black.opacity(theme.isDark ? 0.5 : 0.16), radius: 22, y: 10)
                        } else {
                            Image(systemName: item.isVideo ? "film" : "photo")
                                .font(.system(size: 32, weight: .light))
                                .foregroundStyle(theme.inkTertiary)
                        }
                    }
                    .id(item.id)
                    .transition(.opacity)
                    .animation(.easeOut(duration: 0.16), value: item.id)

                    // Left / Right Modal Flip Chevrons
                    if items.count > 1 {
                        HStack {
                            finderEdgeNavButton(
                                symbol: "chevron.left",
                                disabled: false,
                                visible: lightboxStageHovered
                            ) {
                                store.stepLightbox(delta: -1)
                            }
                            Spacer()
                            finderEdgeNavButton(
                                symbol: "chevron.right",
                                disabled: false,
                                visible: lightboxStageHovered
                            ) {
                                store.stepLightbox(delta: 1)
                            }
                        }
                        .padding(.horizontal, 14)
                    }

                    // Bottom Frosted Counter Pill
                    VStack {
                        Spacer()
                        HStack(spacing: 8) {
                            Text("\(idx + 1) / \(max(items.count, 1))")
                                .font(.system(size: 11, weight: .semibold, design: .monospaced))
                                .monospacedDigit()
                            Text("·")
                                .foregroundStyle(theme.inkTertiary)
                            Text("\(item.width) × \(item.height)")
                                .font(.system(size: 11, design: .monospaced))
                                .monospacedDigit()
                            if item.isVideo, let dur = item.durationSeconds {
                                Text("·")
                                    .foregroundStyle(theme.inkTertiary)
                                Text(String(format: "%.1fs · %dfps", dur, item.fps ?? 24))
                                    .font(.system(size: 11, design: .monospaced))
                                    .monospacedDigit()
                            }
                        }
                        .foregroundStyle(theme.inkPrimary)
                        .padding(.horizontal, 12)
                        .padding(.vertical, 5.5)
                        .background(.ultraThinMaterial)
                        .clipShape(Capsule())
                        .overlay(Capsule().strokeBorder(theme.hairlineStrong, lineWidth: 0.65))
                        .padding(.bottom, 14)
                    }
                }
                .frame(maxWidth: .infinity, maxHeight: .infinity)
                .onHover { hovering in
                    lightboxStageHovered = hovering
                }

                Rectangle()
                    .fill(theme.hairline)
                    .frame(width: 1)

                // Right Metadata & Actions Panel
                artworkInfoSidebar(item, showCloseButton: true) {
                    store.closeLightbox()
                }
                .frame(width: sidebarW)
            }
            .frame(width: modalW, height: modalH)
            .background(theme.surfaceElevated)
            .clipShape(RoundedRectangle(cornerRadius: 18, style: .continuous))
            .overlay(
                RoundedRectangle(cornerRadius: 18, style: .continuous)
                    .strokeBorder(theme.hairlineStrong, lineWidth: 0.9)
            )
            .shadow(color: .black.opacity(theme.isDark ? 0.60 : 0.24), radius: 38, y: 18)
            .transition(
                .asymmetric(
                    insertion: .scale(scale: 0.94).combined(with: .opacity),
                    removal: .scale(scale: 0.96).combined(with: .opacity)
                )
            )
        }
        .animation(.spring(response: 0.28, dampingFraction: 0.86), value: store.lightboxItemID)
    }

    // MARK: - Gallery Toolbar

    private var galleryHeaderToolbar: some View {
        ViewThatFits(in: .horizontal) {
            HStack(spacing: 10) {
                gallerySearchField
                    .frame(minWidth: 140, idealWidth: 188, maxWidth: 215)
                modelFilterControl
                sortOrderControl
                Spacer(minLength: 4)
                displayModeControl
                galleryManagementButtons
            }

            VStack(spacing: 10) {
                HStack(spacing: 10) {
                    gallerySearchField
                        .frame(maxWidth: .infinity)
                    displayModeControl
                    galleryManagementButtons
                }
                HStack(spacing: 10) {
                    modelFilterControl
                    sortOrderControl
                    Spacer()
                }
            }
        }
        .padding(.horizontal, 24)
        .padding(.vertical, 14)
    }

    private var displayModeControl: some View {
        SlidingSegmentedControl(
            items: GalleryDisplayMode.allCases.map {
                .init(value: $0, title: $0.title(in: store.language), symbol: $0.symbolName)
            },
            selection: Binding(
                get: { store.galleryDisplayMode },
                set: { newMode in
                    if store.isGallerySelectionMode && newMode == .finder {
                        store.isGallerySelectionMode = false
                    }
                    store.galleryDisplayMode = newMode
                    if newMode == .finder && store.selectedGalleryItemID == nil {
                        store.selectedGalleryItemID = store.filteredGalleryItems.first?.id
                    }
                }
            ),
            theme: theme,
            itemPaddingH: 9
        )
    }

    private var gallerySearchField: some View {
        HStack(spacing: 7) {
            Image(systemName: "magnifyingglass")
                .font(.system(size: 12))
                .foregroundStyle(theme.inkTertiary)

            if isSnapshotRendering {
                Text(
                    store.gallerySearchQuery.isEmpty
                        ? store.L("搜索提示词或种子…", "Search prompts or seeds...")
                        : store.gallerySearchQuery
                )
                .font(.system(size: 12.5))
                .foregroundStyle(store.gallerySearchQuery.isEmpty ? theme.inkTertiary : theme.inkPrimary)
                .frame(maxWidth: .infinity, alignment: .leading)
            } else {
                TextField(
                    store.L("搜索提示词或种子…", "Search prompts or seeds..."),
                    text: $store.gallerySearchQuery
                )
                .textFieldStyle(.plain)
                .font(.system(size: 12.5))
                .foregroundStyle(theme.inkPrimary)

                if !store.gallerySearchQuery.isEmpty {
                    Button {
                        store.gallerySearchQuery = ""
                    } label: {
                        Image(systemName: "xmark.circle.fill")
                            .font(.system(size: 12))
                            .foregroundStyle(theme.inkTertiary)
                    }
                    .buttonStyle(.plain)
                    .pointingHandCursor()
                }
            }
        }
        .padding(.horizontal, 11)
        .frame(height: 33)
        .background(theme.surface)
        .clipShape(RoundedRectangle(cornerRadius: 9.5, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: 9.5, style: .continuous)
                .strokeBorder(theme.hairlineStrong, lineWidth: 0.8)
        )
    }

    private var modelFilterControl: some View {
        SlidingSegmentedControl(
            items: [
                .init(value: "all", title: store.L("全部", "All")),
                .init(value: "minimax-h3-turbo", title: "MiniMax-H3"),
                .init(value: "qwen-image-2.1-turbo", title: "Qwen 2.1"),
                .init(value: "z-image-turbo", title: "Z-Image"),
                .init(value: "flux1-schnell-turbo", title: "FLUX.1")
            ],
            selection: $store.galleryModelFilter,
            theme: theme,
            itemPaddingH: 8.5
        )
    }

    private var sortOrderControl: some View {
        SlidingSegmentedControl(
            items: GallerySortOrder.allCases.map {
                .init(value: $0, title: $0.title(in: store.language))
            },
            selection: $store.gallerySortOrder,
            theme: theme,
            itemPaddingH: 8.5
        )
    }

    private var galleryManagementButtons: some View {
        HStack(spacing: 8) {
            if store.galleryDisplayMode == .finder && !store.isGallerySelectionMode {
                AtelierIconButton(
                    symbol: store.showFinderInspector ? "sidebar.right" : "info.circle",
                    tooltip: store.showFinderInspector
                        ? store.L("隐藏右侧信息栏", "Hide Info Sidebar")
                        : store.L("显示右侧信息栏", "Show Info Sidebar"),
                    theme: theme,
                    isActive: store.showFinderInspector,
                    size: 33
                ) {
                    withAnimation(DS.Motion.panelSpring) {
                        store.showFinderInspector.toggle()
                    }
                }
            }

            if !store.galleryItems.isEmpty {
                AtelierSecondaryButton(
                    title: store.isGallerySelectionMode
                        ? store.L("完成", "Done")
                        : store.L("批量管理", "Select"),
                    symbol: store.isGallerySelectionMode ? "checkmark" : "checkmark.circle",
                    theme: theme,
                    isActive: store.isGallerySelectionMode
                ) {
                    store.toggleGallerySelectionMode()
                }
            }

            AtelierIconButton(
                symbol: "folder",
                tooltip: store.L("在访达中打开输出目录", "Open Outputs Folder in Finder"),
                theme: theme,
                size: 33
            ) {
                store.openOutputsFolder()
            }
        }
    }

    private var batchSelectionBar: some View {
        let allFilteredSelected = !store.filteredGalleryItems.isEmpty
            && store.selectedGalleryIDs == Set(store.filteredGalleryItems.map(\.id))

        return HStack(spacing: 12) {
            Text(
                store.L(
                    "已选择 \(store.selectedGalleryIDs.count) 张作品",
                    "\(store.selectedGalleryIDs.count) selected"
                )
            )
            .font(.system(size: 12.5, weight: .semibold))
            .foregroundStyle(theme.inkPrimary)

            AtelierSecondaryButton(
                title: allFilteredSelected
                    ? store.L("取消全选", "Deselect All")
                    : store.L("全选当前", "Select All"),
                theme: theme,
                compact: true
            ) {
                store.selectAllFilteredGalleryItems()
            }

            Spacer()

            AtelierSecondaryButton(
                title: store.L("移至废纸篓", "Move to Trash"),
                symbol: "trash",
                theme: theme,
                isDestructive: true,
                disabled: store.selectedGalleryIDs.isEmpty,
                compact: true
            ) {
                confirmBatchDelete = true
            }
        }
        .padding(.horizontal, 24)
        .padding(.bottom, 12)
    }

    private var emptyGalleryPlaceholder: some View {
        VStack(spacing: 12) {
            Image(systemName: "photo.on.rectangle.angled")
                .font(.system(size: 28, weight: .light))
                .foregroundStyle(theme.inkTertiary)
            Text(
                store.gallerySearchQuery.isEmpty && store.galleryModelFilter == "all"
                    ? store.L("图库暂无作品", "Gallery is Empty")
                    : store.L("没有匹配的作品", "No Matching Captures")
            )
            .font(.system(size: 15, weight: .semibold))
            .foregroundStyle(theme.inkPrimary)
            Text(store.L("在工作台生成的图像与电影音画视频会自动归档于此，支持参数复用与画廊浏览。", "Generated images and cinema audio-video clips are archived here for reuse and curation."))
                .font(.system(size: 12.5))
                .foregroundStyle(theme.inkSecondary)
                .multilineTextAlignment(.center)
                .frame(maxWidth: 360)
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
    }

    // MARK: - Shared Artwork Info & Actions Sidebar (Used in Both Lightbox Modal & Finder Gallery Mode)

    private func artworkInfoSidebar(
        _ item: GalleryItem,
        showCloseButton: Bool,
        onClose: @escaping () -> Void
    ) -> some View {
        VStack(spacing: 0) {
            HStack(spacing: 8) {
                HStack(spacing: 5) {
                    Image(systemName: item.isVideo ? "film" : "photo")
                        .font(.system(size: 11.5, weight: .medium))
                        .foregroundStyle(item.isVideo ? theme.terracotta : theme.inkSecondary)
                    Text(item.isVideo ? store.L("电影音画视频", "Cinema Video") : store.L("作品检视", "Artwork Info"))
                        .font(.system(size: 13, weight: .semibold))
                        .foregroundStyle(theme.inkPrimary)
                }

                Spacer()

                if showCloseButton {
                    AtelierIconButton(
                        symbol: "xmark",
                        tooltip: store.L("关闭弹窗 (Esc)", "Close (Esc)"),
                        theme: theme,
                        size: 26,
                        action: onClose
                    )
                }
            }
            .padding(.horizontal, 18)
            .frame(height: 50)

            Rectangle().fill(theme.hairline).frame(height: 1)

            SnapshotSafeScrollContainer {
                VStack(alignment: .leading, spacing: 16) {
                    // Primary Actions
                    HStack(spacing: 8) {
                        if !item.isVideo {
                            AtelierPrimaryButton(
                                title: store.L("标注编辑", "Edit"),
                                symbol: "paintbrush.pointed",
                                theme: theme,
                                fullWidth: true,
                                height: 34
                            ) {
                                store.enterEditMode(with: item)
                            }
                        }

                        AtelierSecondaryButton(
                            title: item.isVideo ? store.L("在工作台打开", "Open in Studio") : store.L("复用参数", "Reuse"),
                            symbol: item.isVideo ? "play.rectangle" : "arrow.uturn.backward",
                            theme: theme,
                            fullWidth: true
                        ) {
                            store.reuseInStudio(item)
                        }
                    }

                    // Quick Utility Row
                    HStack(spacing: 7) {
                        if !item.isVideo {
                            AtelierSecondaryButton(
                                title: store.L("复制", "Copy"),
                                symbol: "doc.on.doc",
                                theme: theme,
                                fullWidth: true,
                                compact: true
                            ) {
                                store.copyArtwork(item)
                            }
                        } else {
                            AtelierSecondaryButton(
                                title: store.L("导出", "Export"),
                                symbol: "square.and.arrow.up",
                                theme: theme,
                                fullWidth: true,
                                compact: true
                            ) {
                                store.saveArtwork(item)
                            }
                        }

                        AtelierSecondaryButton(
                            title: store.L("访达", "Finder"),
                            symbol: "folder",
                            theme: theme,
                            fullWidth: true,
                            compact: true
                        ) {
                            store.revealInFinder(item)
                        }

                        AtelierSecondaryButton(
                            title: store.L("删除", "Delete"),
                            symbol: "trash",
                            theme: theme,
                            isDestructive: true,
                            fullWidth: true,
                            compact: true
                        ) {
                            itemPendingDelete = item
                        }
                    }

                    Rectangle().fill(theme.hairline).frame(height: 1)

                    // Prompt Section
                    VStack(alignment: .leading, spacing: 8) {
                        HStack {
                            Text(store.L("提示词", "Prompt"))
                                .font(.system(size: 11.5, weight: .semibold))
                                .foregroundStyle(theme.inkPrimary)
                            Spacer()
                            Button(store.L("复制文本", "Copy Text")) {
                                store.copyText(item.prompt, label: store.L("提示词", "prompt"))
                            }
                            .buttonStyle(.plain)
                            .font(.system(size: 11, weight: .medium))
                            .foregroundStyle(theme.terracotta)
                            .pointingHandCursor()
                        }

                        Text(item.prompt)
                            .font(.system(size: 12))
                            .lineSpacing(3.5)
                            .foregroundStyle(theme.inkSecondary)
                            .textSelection(.enabled)
                    }

                    if item.isVideo, let ap = item.audioPrompt, !ap.isEmpty {
                        VStack(alignment: .leading, spacing: 6) {
                            HStack(spacing: 5) {
                                Image(systemName: "waveform")
                                    .font(.system(size: 10.5, weight: .semibold))
                                    .foregroundStyle(theme.terracotta)
                                Text(store.L("32 kHz 立体声声景", "32 kHz Soundscape"))
                                    .font(.system(size: 11.5, weight: .semibold))
                                    .foregroundStyle(theme.inkPrimary)
                            }
                            Text(ap)
                                .font(.system(size: 11.5))
                                .lineSpacing(3)
                                .foregroundStyle(theme.inkSecondary)
                                .textSelection(.enabled)
                        }
                    }

                    Rectangle().fill(theme.hairline).frame(height: 1)

                    // Technical Specs
                    VStack(spacing: 8) {
                        detailSpecRow(store.L("模型", "Model"), item.modelDisplayName)
                        detailSpecRow(store.L("分辨率", "Size"), "\(item.width) × \(item.height)")
                        if item.isVideo, let dur = item.durationSeconds {
                            detailSpecRow(
                                store.L("时长 / 帧率", "Duration"),
                                String(format: "%.1fs · %df @ %dfps", dur, item.numFrames ?? 73, item.fps ?? 24)
                            )
                        }
                        detailSpecRow(store.L("随机种子", "Seed"), String(item.seed))
                        detailSpecRow(store.L("总耗时", "Total Time"), String(format: "%.2fs", item.telemetry.totalSeconds))
                        if item.telemetry.ditSeconds > 0 {
                            detailSpecRow(
                                "DiT / VAE",
                                String(format: "%.1fs / %.1fs", item.telemetry.ditSeconds, item.telemetry.vaeSeconds)
                            )
                        }
                        detailSpecRow(store.L("峰值内存", "Peak RAM"), String(format: "%.2f GB", item.telemetry.peakMemoryGB))
                    }
                }
                .padding(18)
            }
        }
        .background(theme.rail.opacity(theme.isDark ? 0.90 : 0.58))
    }

    private func detailSpecRow(_ key: String, _ val: String) -> some View {
        HStack {
            Text(key)
                .font(.system(size: 12))
                .foregroundStyle(theme.inkSecondary)
            Spacer(minLength: 8)
            Text(val)
                .font(.system(size: 11.5, weight: .medium, design: .monospaced))
                .monospacedDigit()
                .foregroundStyle(theme.inkPrimary)
                .lineLimit(1)
        }
    }
}

// MARK: - Finder Gallery Bottom Filmstrip Thumbnail Tile

struct FinderFilmstripTile: View {
    let item: GalleryItem
    let image: NSImage?
    let isSelected: Bool
    let theme: InstrumentTheme
    let onTap: () -> Void

    @State private var isHovered: Bool = false

    private var tileWidth: CGFloat {
        item.isVideo ? 92 : 66
    }

    var body: some View {
        Button(action: onTap) {
            ZStack(alignment: .bottomTrailing) {
                Group {
                    if let image {
                        Image(nsImage: image)
                            .resizable()
                            .interpolation(.medium)
                            .aspectRatio(contentMode: .fill)
                    } else {
                        theme.well
                            .overlay(
                                Image(systemName: item.isVideo ? "film" : "photo")
                                    .font(.system(size: 15, weight: .light))
                                    .foregroundStyle(theme.inkTertiary)
                            )
                    }
                }
                .frame(width: tileWidth, height: 64)
                .clipped()

                if item.isVideo {
                    HStack(spacing: 2.5) {
                        Image(systemName: "play.fill")
                            .font(.system(size: 7.5))
                        if let dur = item.durationSeconds {
                            Text(String(format: "%.0fs", dur))
                                .font(.system(size: 8.5, weight: .semibold, design: .monospaced))
                        }
                    }
                    .foregroundStyle(.white)
                    .padding(.horizontal, 5)
                    .padding(.vertical, 2)
                    .background(.black.opacity(0.62))
                    .clipShape(Capsule())
                    .padding(4)
                }
            }
            .clipShape(RoundedRectangle(cornerRadius: 8, style: .continuous))
            .overlay(
                RoundedRectangle(cornerRadius: 8, style: .continuous)
                    .strokeBorder(
                        isSelected
                            ? theme.terracotta
                            : (isHovered ? theme.hairlineStrong : theme.hairline),
                        lineWidth: isSelected ? 2.4 : 0.8
                    )
            )
            .shadow(
                color: isSelected
                    ? theme.terracotta.opacity(theme.isDark ? 0.42 : 0.25)
                    : .black.opacity(theme.isDark ? 0.25 : 0.06),
                radius: isSelected ? 8 : 3,
                y: isSelected ? 3 : 1
            )
            .scaleEffect(isSelected ? 1.06 : (isHovered ? 1.025 : 1.0))
            .animation(.spring(response: 0.24, dampingFraction: 0.82), value: isSelected)
            .animation(.easeOut(duration: 0.14), value: isHovered)
        }
        .buttonStyle(.plain)
        .pointingHandCursor()
        .onHover { hovering in
            isHovered = hovering
        }
    }
}

// MARK: - Gallery Contact-Sheet Artwork Card

struct GalleryArtworkCard: View {
    let item: GalleryItem
    let image: NSImage?
    let isSelected: Bool
    let isSelectionMode: Bool
    let language: AppLanguage
    let theme: InstrumentTheme
    let onTap: () -> Void
    let onReuse: () -> Void
    let onEdit: () -> Void
    let onCopyImage: () -> Void
    let onCopyPrompt: () -> Void
    let onSave: () -> Void
    let onReveal: () -> Void
    let onDelete: () -> Void

    @State private var isHovered: Bool = false

    var body: some View {
        ZStack(alignment: .topTrailing) {
            Button(action: onTap) {
                VStack(alignment: .leading, spacing: 10) {
                    GeometryReader { geo in
                        ZStack {
                            theme.well
                            if let image {
                                Image(nsImage: image)
                                    .resizable()
                                    .interpolation(.high)
                                    .aspectRatio(contentMode: .fill)
                                    .frame(width: geo.size.width, height: geo.size.height)
                                    .scaleEffect(isHovered && !isSelectionMode ? 1.025 : 1.0)
                                    .animation(.spring(response: 0.32, dampingFraction: 0.82), value: isHovered)
                            } else {
                                Image(systemName: item.isVideo ? "film" : "photo")
                                    .font(.system(size: 22, weight: .light))
                                    .foregroundStyle(theme.inkTertiary)
                            }
                            if item.isVideo {
                                VStack {
                                    HStack {
                                        Spacer()
                                        HStack(spacing: 4) {
                                            Image(systemName: "play.fill")
                                                .font(.system(size: 8.5, weight: .bold))
                                            Text(String(format: "%.1fs", item.durationSeconds ?? 3.0))
                                                .font(.system(size: 9.5, weight: .semibold, design: .monospaced))
                                                .monospacedDigit()
                                        }
                                        .foregroundStyle(.white)
                                        .padding(.horizontal, 6.5)
                                        .padding(.vertical, 3)
                                        .background(Color(hex: 0x141413).opacity(0.76))
                                        .clipShape(Capsule())
                                        .padding(7)
                                    }
                                    Spacer()
                                }
                            }
                        }
                    }
                    .aspectRatio(1.0, contentMode: .fit)
                    .clipShape(RoundedRectangle(cornerRadius: 10, style: .continuous))
                    .overlay(
                        RoundedRectangle(cornerRadius: 10, style: .continuous)
                            .strokeBorder(.black.opacity(0.05), lineWidth: 0.5)
                    )

                    VStack(alignment: .leading, spacing: 4) {
                        Text(item.prompt)
                            .font(.system(size: 12, weight: .medium))
                            .foregroundStyle(theme.inkPrimary)
                            .lineLimit(1)

                        HStack(spacing: 6) {
                            Text(shortModelName(item.modelID))
                                .font(.system(size: 10.5, weight: .medium))
                                .foregroundStyle(theme.inkSecondary)
                            if item.isEditResult {
                                Text(language.tr("编辑", "Edit"))
                                    .font(.system(size: 9.5, weight: .semibold))
                                    .foregroundStyle(theme.terracotta)
                                    .padding(.horizontal, 5)
                                    .padding(.vertical, 1)
                                    .background(theme.terracotta.opacity(0.11))
                                    .clipShape(Capsule())
                            }
                            Spacer(minLength: 4)
                            Text(String(format: "%.1fs", item.telemetry.totalSeconds))
                                .font(.system(size: 10.5, design: .monospaced))
                                .monospacedDigit()
                                .foregroundStyle(theme.inkTertiary)
                        }
                    }
                    .padding(.horizontal, 3)
                }
                .padding(9)
                .contentShape(RoundedRectangle(cornerRadius: 14, style: .continuous))
                .background(theme.surface)
                .clipShape(RoundedRectangle(cornerRadius: 14, style: .continuous))
                .overlay(
                    RoundedRectangle(cornerRadius: 14, style: .continuous)
                        .strokeBorder(
                            isSelected
                                ? theme.terracotta
                                : (isHovered ? theme.hairlineStrong : theme.hairline),
                            lineWidth: isSelected ? 1.75 : 0.8
                        )
                )
                .shadow(
                    color: .black.opacity(isHovered ? (theme.isDark ? 0.30 : 0.07) : (theme.isDark ? 0.14 : 0.025)),
                    radius: isHovered ? 14 : 5,
                    y: isHovered ? 5 : 2
                )
            }
            .buttonStyle(TactilePressButtonStyle(pressedScale: 0.988))
            .pointingHandCursor()

            if isSelectionMode {
                ZStack {
                    Circle()
                        .fill(isSelected ? theme.terracotta : theme.surface.opacity(0.88))
                        .frame(width: 24, height: 24)
                        .overlay(
                            Circle()
                                .strokeBorder(isSelected ? .white.opacity(0.25) : theme.hairlineStrong, lineWidth: 1)
                        )
                    if isSelected {
                        Image(systemName: "checkmark")
                            .font(.system(size: 11, weight: .bold))
                            .foregroundStyle(.white)
                    }
                }
                .padding(16)
                .allowsHitTesting(false)
            } else if isHovered {
                HStack(spacing: 4) {
                    if !item.isVideo {
                        quickOverlayButton(
                            symbol: "paintbrush.pointed",
                            tooltip: language.tr("标注编辑", "Annotate & Edit"),
                            destructive: false,
                            action: onEdit
                        )
                    }
                    quickOverlayButton(
                        symbol: item.isVideo ? "play.fill" : "arrow.uturn.backward",
                        tooltip: item.isVideo ? language.tr("在工作台播放", "Play in Studio") : language.tr("复用参数", "Reuse in Studio"),
                        destructive: false,
                        action: onReuse
                    )
                    quickOverlayButton(
                        symbol: "trash",
                        tooltip: language.tr("移至废纸篓", "Move to Trash"),
                        destructive: true,
                        action: onDelete
                    )
                }
                .padding(4)
                .background(theme.surfaceElevated.opacity(0.94))
                .clipShape(Capsule())
                .overlay(Capsule().strokeBorder(theme.hairlineStrong, lineWidth: 0.75))
                .shadow(color: .black.opacity(0.16), radius: 6, y: 2)
                .padding(15)
                .transition(.opacity.combined(with: .scale(scale: 0.92)))
            }
        }
        .onHover { hovering in
            withAnimation(.easeOut(duration: 0.14)) {
                isHovered = hovering
            }
        }
        .contextMenu {
            Button(language.tr("在工作台标注编辑", "Annotate & Edit in Studio"), action: onEdit)
            Button(language.tr("在工作台复用参数", "Reuse in Studio"), action: onReuse)
            Divider()
            Button(language.tr("复制图像", "Copy Image"), action: onCopyImage)
            Button(language.tr("复制提示词", "Copy Prompt"), action: onCopyPrompt)
            Button(language.tr("导出 PNG…", "Export PNG..."), action: onSave)
            Button(language.tr("在访达中显示", "Reveal in Finder"), action: onReveal)
            Divider()
            Button(language.tr("移至废纸篓", "Move to Trash"), role: .destructive, action: onDelete)
        }
    }

    private func quickOverlayButton(
        symbol: String,
        tooltip: String,
        destructive: Bool,
        action: @escaping () -> Void
    ) -> some View {
        Button(action: action) {
            Image(systemName: symbol)
                .font(.system(size: 11, weight: .semibold))
                .foregroundStyle(destructive ? theme.crimson : theme.inkPrimary)
                .frame(width: 26, height: 26)
                .contentShape(Circle())
        }
        .buttonStyle(TactilePressButtonStyle(pressedScale: 0.9))
        .pointingHandCursor()
        .help(tooltip)
    }

    private func shortModelName(_ id: String) -> String {
        switch id {
        case "qwen-image-2.1-turbo": return "Qwen 2.1"
        case "minimax-h3-turbo": return "MiniMax-H3"
        case "z-image-turbo": return "Z-Image"
        case "flux1-schnell-turbo": return "FLUX.1"
        default: return id
        }
    }
}

// MARK: - 3. SILICON WORKSPACE

struct SiliconView: View {
    @ObservedObject var store: EngineStore
    let theme: InstrumentTheme

    private var chip: DetectedChipInfo { store.effectiveChip }
    private var profile: CalibratedChipProfile? { store.calibratedProfile }

    private let metricGridColumns = [
        GridItem(.adaptive(minimum: 148, maximum: 230), spacing: 16)
    ]

    var body: some View {
        SnapshotSafeScrollContainer {
            VStack(alignment: .leading, spacing: 24) {
                siliconHeroHeader
                unifiedMemoryPanel
                computePartitionPanel
                videoComputePartitionPanel
            }
            .frame(maxWidth: DS.Space.maxDocumentWidth, alignment: .leading)
            .padding(.horizontal, DS.Space.xxl)
            .padding(.vertical, 28)
            .frame(maxWidth: .infinity, alignment: .center)
        }
        .background(theme.canvas)
    }

    private var siliconHeroHeader: some View {
        HStack(alignment: .bottom, spacing: 16) {
            VStack(alignment: .leading, spacing: 6) {
                Text(chip.deviceName)
                    .font(.system(size: 28, weight: .semibold))
                    .tracking(-0.6)
                    .foregroundStyle(theme.inkPrimary)

                Text(
                    "\(chip.architecture)  ·  \(String(format: "%.0f GB", max(chip.memoryGB, store.memory.totalGB))) \(store.L("统一内存", "Unified Memory"))  ·  \(profile?.aneFormatDisplay ?? (chip.prefersMIL ? "CoreML 9 MIL" : "NNv7 ANE"))"
                )
                .font(.system(size: 12.5))
                .foregroundStyle(theme.inkSecondary)
            }

            Spacer()

            HStack(spacing: 8) {
                AtelierSecondaryButton(
                    title: store.L("刷新", "Refresh"),
                    symbol: "arrow.clockwise",
                    theme: theme
                ) {
                    store.refreshAllNow()
                }

                AtelierPrimaryButton(
                    title: store.isCalibrating
                        ? store.L("正在标定…", "Calibrating...")
                        : store.L("实测算力标定", "Calibrate Silicon"),
                    symbol: "dial.medium",
                    theme: theme,
                    isBusy: store.isCalibrating
                ) {
                    store.calibrateSilicon()
                }
            }
        }
        .padding(.bottom, 4)
    }

    private var unifiedMemoryPanel: some View {
        AtelierPanel(theme: theme) {
            VStack(alignment: .leading, spacing: 18) {
                HStack(alignment: .firstTextBaseline) {
                    VStack(alignment: .leading, spacing: 4) {
                        Text(store.L("统一内存实时水位", "Unified Memory"))
                            .font(.system(size: 13, weight: .semibold))
                            .foregroundStyle(theme.inkPrimary)

                        HStack(alignment: .firstTextBaseline, spacing: 7) {
                            Text(String(format: "%.2f GB", store.memory.usedGB))
                                .font(.system(size: 26, weight: .semibold, design: .monospaced))
                                .monospacedDigit()
                                .foregroundStyle(theme.inkPrimary)
                            Text(String(format: "/ %.0f GB", store.memory.totalGB))
                                .font(.system(size: 13.5, design: .monospaced))
                                .monospacedDigit()
                                .foregroundStyle(theme.inkSecondary)
                        }
                    }

                    Spacer()

                    HStack(spacing: 16) {
                        calmStatusMetric(
                            label: store.L("交换区", "Swap"),
                            value: store.memory.isZeroSwap
                                ? store.L("零交换", "0.0 GB")
                                : String(format: "%.2f GB", store.memory.swapUsedGB),
                            color: store.memory.isZeroSwap ? theme.sage : theme.ochre
                        )
                        calmStatusMetric(
                            label: store.L("内存压力", "Pressure"),
                            value: store.memory.pressure.title(in: store.language),
                            color: theme.pressureColor(store.memory.pressure)
                        )
                    }
                }

                SegmentedMemoryTrack(memory: store.memory, theme: theme, height: 10)

                LazyVGrid(columns: metricGridColumns, alignment: .leading, spacing: 14) {
                    memoryLegendItem(store.L("活跃内存", "Active"), gb: store.memory.activeGB, total: store.memory.totalGB, color: theme.slate)
                    memoryLegendItem(store.L("系统联动", "Wired"), gb: store.memory.wiredGB, total: store.memory.totalGB, color: theme.ochre)
                    memoryLegendItem(store.L("压缩页", "Compressed"), gb: store.memory.compressedGB, total: store.memory.totalGB, color: theme.terracotta)
                    memoryLegendItem(store.L("空闲可用", "Available"), gb: store.memory.availableGB, total: store.memory.totalGB, color: theme.sage)
                }
            }
        }
    }

    private func calmStatusMetric(label: String, value: String, color: Color) -> some View {
        VStack(alignment: .trailing, spacing: 2) {
            Text(label)
                .font(.system(size: 11))
                .foregroundStyle(theme.inkTertiary)
            HStack(spacing: 5) {
                Circle().fill(color).frame(width: 6, height: 6)
                Text(value)
                    .font(.system(size: 12, weight: .semibold, design: .monospaced))
                    .monospacedDigit()
                    .foregroundStyle(theme.inkPrimary)
            }
        }
    }

    private func memoryLegendItem(_ label: String, gb: Double, total: Double, color: Color) -> some View {
        let pct = total > 0 ? (gb / total) * 100.0 : 0.0
        return VStack(alignment: .leading, spacing: 4) {
            HStack(spacing: 6) {
                Circle().fill(color).frame(width: 7, height: 7)
                Text(label)
                    .font(.system(size: 11.5, weight: .medium))
                    .foregroundStyle(theme.inkSecondary)
            }
            HStack(alignment: .firstTextBaseline, spacing: 6) {
                Text(String(format: "%.2f GB", gb))
                    .font(.system(size: 15.5, weight: .semibold, design: .monospaced))
                    .monospacedDigit()
                    .foregroundStyle(theme.inkPrimary)
                Text(String(format: "%.0f%%", pct))
                    .font(.system(size: 11, design: .monospaced))
                    .monospacedDigit()
                    .foregroundStyle(theme.inkTertiary)
            }
        }
    }

    private var computePartitionPanel: some View {
        AtelierPanel(theme: theme) {
            VStack(alignment: .leading, spacing: 20) {
                HStack(alignment: .center) {
                    VStack(alignment: .leading, spacing: 3) {
                        Text(store.L("GPU 与神经网络引擎并发配比", "GPU + Neural Engine Partition"))
                            .font(.system(size: 13.5, weight: .semibold))
                            .foregroundStyle(theme.inkPrimary)
                        Text(store.L("按本机实测吞吐自动平衡两个计算单元的完成时间。", "Balances matrix slices across Metal GPU and CoreML ANE so both finish together."))
                            .font(.system(size: 12))
                            .foregroundStyle(theme.inkSecondary)
                    }

                    Spacer()

                    SlidingSegmentedControl(
                        items: [
                            .init(value: PrecisionMode.bf16, title: "BF16"),
                            .init(value: PrecisionMode.q8, title: "INT8")
                        ],
                        selection: $store.precisionMode,
                        theme: theme,
                        monospaced: true
                    )
                }

                let qkvANE = profile?.qkvANEFraction(for: store.precisionMode) ?? 0.456
                let ffnANE = profile?.ffnANEFraction(for: store.precisionMode) ?? 0.536

                VStack(spacing: 14) {
                    partitionTrack(
                        title: store.L("注意力 QKV 投影", "Attention QKV Projection"),
                        aneFraction: qkvANE
                    )
                    partitionTrack(
                        title: store.L("前馈网络 SwiGLU FFN", "Feed-Forward SwiGLU FFN"),
                        aneFraction: ffnANE
                    )
                }

                Rectangle().fill(theme.hairline).frame(height: 1)

                LazyVGrid(columns: metricGridColumns, alignment: .leading, spacing: 16) {
                    throughputStatTile(
                        label: "Metal GPU · BF16",
                        value: profile.map { String(format: "%.2f", $0.gpuBF16TFLOPS) } ?? "—",
                        unit: "TFLOPS",
                        tint: theme.slate
                    )
                    throughputStatTile(
                        label: "Metal GPU · INT8",
                        value: profile.map { String(format: "%.2f", $0.gpuQ8TFLOPS) } ?? "—",
                        unit: "TFLOPS",
                        tint: theme.slate
                    )
                    throughputStatTile(
                        label: "Neural Engine · QKV",
                        value: profile.map { String(format: "%.2f", $0.aneQKVTFLOPS) } ?? "—",
                        unit: "TFLOPS",
                        tint: theme.terracotta
                    )
                    throughputStatTile(
                        label: "Neural Engine · FFN",
                        value: profile.map { String(format: "%.2f", $0.aneFFNTFLOPS) } ?? "—",
                        unit: "TFLOPS",
                        tint: theme.terracotta
                    )
                }
            }
        }
    }

    private var videoComputePartitionPanel: some View {
        let pol = store.effectiveVideoPolicy
        return AtelierPanel(theme: theme) {
            VStack(alignment: .leading, spacing: 18) {
                HStack(alignment: .center) {
                    VStack(alignment: .leading, spacing: 3) {
                        Text(store.L("音画视频引擎自动优化策略（MiniMax-H3 33.1B）", "Cinema Video Auto-Nash Policy (MiniMax-H3 33.1B)"))
                            .font(.system(size: 13.5, weight: .semibold))
                            .foregroundStyle(theme.inkPrimary)
                        Text(store.L("跨 M1–M6 Ultra 自动切换 BF16 / Fast-Q8、32/64 核 Dual-ANE 双路并发与常驻窗口。", "Automatically scales precision, Dual-ANE streams (M5 Ultra / M6+), and residency across M1–M6+ Ultra."))
                            .font(.system(size: 12))
                            .foregroundStyle(theme.inkSecondary)
                    }
                    Spacer()
                    Text(pol.executionMode)
                        .font(.system(size: 11, weight: .semibold, design: .monospaced))
                        .foregroundStyle(theme.sage)
                        .padding(.horizontal, 10)
                        .padding(.vertical, 5)
                        .background(theme.sage.opacity(0.12))
                        .clipShape(Capsule())
                }

                VStack(spacing: 14) {
                    partitionTrack(
                        title: store.L("视频 QKV 头切分 (21504 ch)", "Video QKV Head Shard (21504 ch)"),
                        aneFraction: pol.qkvANEFraction
                    )
                    partitionTrack(
                        title: store.L("视频 SwiGLU FFN 通道切分 (14336 ch)", "Video SwiGLU FFN Channel Shard (14336 ch)"),
                        aneFraction: pol.ffnANEFraction
                    )
                }

                Rectangle().fill(theme.hairline).frame(height: 1)

                LazyVGrid(columns: metricGridColumns, alignment: .leading, spacing: 14) {
                    videoPolicyTile(
                        label: store.L("GPU 算子精度", "GPU Precision"),
                        value: pol.useBF16GPU ? (chip.hasGPUNAX ? "NAX BF16" : "Dense BF16") : "Fast-Q8→BF16"
                    )
                    videoPolicyTile(
                        label: store.L("ANE 并发拓扑", "ANE Topology"),
                        value: pol.dualANEStream ? "\(chip.aneCores)c Dual-Stream" : "16c Single-Stream"
                    )
                    videoPolicyTile(
                        label: store.L("50层 ANE 驻留", "50L ANE Window"),
                        value: pol.aneWindowSize >= 50 ? store.L("全量常驻 (50L)", "Resident (50L)") : "Ring (w=\(pol.aneWindowSize))"
                    )
                    videoPolicyTile(
                        label: store.L("文本编码器", "Qwen3-VL-32B"),
                        value: pol.streamTextEncoderFromSSD ? store.L("NVMe 零换页流式", "NVMe Stream") : store.L("统一内存常驻", "RAM Resident")
                    )
                }
            }
        }
    }

    private func videoPolicyTile(label: String, value: String) -> some View {
        VStack(alignment: .leading, spacing: 4) {
            Text(label)
                .font(.system(size: 11, weight: .medium))
                .foregroundStyle(theme.inkSecondary)
            Text(value)
                .font(.system(size: 13.5, weight: .semibold, design: .monospaced))
                .foregroundStyle(theme.inkPrimary)
                .lineLimit(1)
        }
    }

    private func partitionTrack(title: String, aneFraction: Double) -> some View {
        let gpuFrac = max(0.05, min(0.95, 1.0 - aneFraction))
        let aneFrac = 1.0 - gpuFrac
        let gpuPct = String(format: "%.1f%%", gpuFrac * 100.0)
        let anePct = String(format: "%.1f%%", aneFrac * 100.0)

        return VStack(alignment: .leading, spacing: 7) {
            HStack {
                Text(title)
                    .font(.system(size: 12.5, weight: .medium))
                    .foregroundStyle(theme.inkPrimary)
                Spacer()
                HStack(spacing: 14) {
                    Text("GPU \(gpuPct)")
                        .font(.system(size: 11.5, weight: .semibold, design: .monospaced))
                        .monospacedDigit()
                        .foregroundStyle(theme.slate)
                    Text("ANE \(anePct)")
                        .font(.system(size: 11.5, weight: .semibold, design: .monospaced))
                        .monospacedDigit()
                        .foregroundStyle(theme.terracotta)
                }
            }

            GeometryReader { geo in
                let gap: CGFloat = 4
                let usable = max(geo.size.width - gap, 10)
                let gpuW = usable * CGFloat(gpuFrac)
                let aneW = usable * CGFloat(aneFrac)

                HStack(spacing: gap) {
                    RoundedRectangle(cornerRadius: 6, style: .continuous)
                        .fill(theme.slate.opacity(theme.isDark ? 0.85 : 0.88))
                        .frame(width: gpuW)
                    RoundedRectangle(cornerRadius: 6, style: .continuous)
                        .fill(theme.terracotta.opacity(theme.isDark ? 0.85 : 0.88))
                        .frame(width: aneW)
                }
                .animation(DS.Motion.panelSpring, value: gpuFrac)
            }
            .frame(height: 12)
        }
    }

    private func throughputStatTile(label: String, value: String, unit: String, tint: Color) -> some View {
        VStack(alignment: .leading, spacing: 5) {
            HStack(spacing: 6) {
                Circle().fill(tint).frame(width: 6, height: 6)
                Text(label)
                    .font(.system(size: 11, weight: .medium))
                    .foregroundStyle(theme.inkSecondary)
                    .lineLimit(1)
            }
            HStack(alignment: .firstTextBaseline, spacing: 5) {
                Text(value)
                    .font(.system(size: 22, weight: .semibold, design: .monospaced))
                    .monospacedDigit()
                    .foregroundStyle(theme.inkPrimary)
                Text(unit)
                    .font(.system(size: 10.5, weight: .medium, design: .monospaced))
                    .foregroundStyle(theme.inkTertiary)
            }
        }
    }
}

// MARK: - Segmented Memory Bar Component

struct SegmentedMemoryTrack: View {
    let memory: MachMemorySnapshot
    let theme: InstrumentTheme
    var height: CGFloat = 10

    var body: some View {
        GeometryReader { geo in
            let w = geo.size.width
            let activeW = w * CGFloat(memory.activeFraction)
            let wiredW = w * CGFloat(memory.wiredFraction)
            let compW = w * CGFloat(memory.compressedFraction)

            ZStack(alignment: .leading) {
                Capsule()
                    .fill(theme.well)

                HStack(spacing: 1.5) {
                    if activeW > 1 {
                        Rectangle().fill(theme.slate).frame(width: activeW)
                    }
                    if wiredW > 1 {
                        Rectangle().fill(theme.ochre).frame(width: wiredW)
                    }
                    if compW > 1 {
                        Rectangle().fill(theme.terracotta).frame(width: compW)
                    }
                }
                .clipShape(Capsule())
                .animation(.spring(response: 0.4, dampingFraction: 0.88), value: memory.usedGB)
            }
        }
        .frame(height: height)
    }
}

// MARK: - 4. ENGINE / RUNTIME WORKSPACE

struct RuntimeView: View {
    @ObservedObject var store: EngineStore
    let theme: InstrumentTheme

    @State private var showOpenAISnippet: Bool = false
    @State private var showMCPSnippet: Bool = false

    var body: some View {
        SnapshotSafeScrollContainer {
            VStack(alignment: .leading, spacing: 24) {
                engineHeroHeader
                residentServicePanel
                modelsAndDownloadsPanel
                developerIntegrationPanel
            }
            .frame(maxWidth: DS.Space.maxDocumentWidth, alignment: .leading)
            .padding(.horizontal, DS.Space.xxl)
            .padding(.vertical, 28)
            .frame(maxWidth: .infinity, alignment: .center)
        }
        .background(theme.canvas)
    }

    private var engineHeroHeader: some View {
        HStack(alignment: .bottom) {
            VStack(alignment: .leading, spacing: 6) {
                Text(store.L("推理引擎与模型库", "Engine & Models"))
                    .font(.system(size: 26, weight: .semibold))
                    .tracking(-0.5)
                    .foregroundStyle(theme.inkPrimary)
                Text(store.L("管理本机常驻推理服务、下载或切换模型权重，并接入外部客户端。", "Manage the local resident engine, download model weights, and connect external tools."))
                    .font(.system(size: 12.5))
                    .foregroundStyle(theme.inkSecondary)
            }
            Spacer()
        }
    }

    private var residentServicePanel: some View {
        AtelierPanel(theme: theme) {
            ViewThatFits(in: .horizontal) {
                HStack(alignment: .center, spacing: 16) {
                    serviceStatusSummary
                    Spacer()
                    serviceActionButtons
                }

                VStack(alignment: .leading, spacing: 14) {
                    serviceStatusSummary
                    serviceActionButtons
                }
            }
        }
    }

    private var serviceStatusSummary: some View {
        HStack(spacing: 14) {
            ZStack {
                Circle()
                    .fill((store.isServerOnline ? theme.sage : theme.inkTertiary).opacity(0.14))
                    .frame(width: 40, height: 40)
                Circle()
                    .fill(store.isServerOnline ? theme.sage : theme.inkTertiary)
                    .frame(width: 10, height: 10)
            }

            VStack(alignment: .leading, spacing: 3) {
                HStack(spacing: 8) {
                    Text(store.engineStateLabel)
                        .font(.system(size: 15, weight: .semibold))
                        .foregroundStyle(theme.inkPrimary)
                    Text("127.0.0.1:8088")
                        .font(.system(size: 12, design: .monospaced))
                        .foregroundStyle(theme.inkTertiary)
                }
                Text(store.localizedServerDetail)
                    .font(.system(size: 12.5))
                    .foregroundStyle(theme.inkSecondary)
                    .lineLimit(1)
            }
        }
    }

    private var serviceActionButtons: some View {
        HStack(spacing: 8) {
            if store.isServerOnline {
                if store.serverStatus.activeModel != nil {
                    AtelierSecondaryButton(
                        title: store.L("释放常驻权重", "Free Memory"),
                        symbol: "memorychip",
                        theme: theme,
                        disabled: store.isMutatingModel
                    ) {
                        store.unloadModel()
                    }
                }

                AtelierSecondaryButton(
                    title: store.L("网页端", "Web UI"),
                    symbol: "arrow.up.right",
                    theme: theme
                ) {
                    store.openWebStudio()
                }

                AtelierSecondaryButton(
                    title: store.isStoppingServer ? store.L("停止中…", "Stopping...") : store.L("停止引擎", "Stop"),
                    symbol: "stop.fill",
                    theme: theme,
                    isDestructive: true,
                    disabled: store.isStoppingServer
                ) {
                    store.stopServer()
                }
            } else if store.isBootstrappingRuntime {
                AtelierPrimaryButton(
                    title: store.L("正在配置 \(Int(round(store.bootstrapProgress * 100)))%…", "Setting up \(Int(round(store.bootstrapProgress * 100)))%..."),
                    symbol: "wand.and.stars",
                    theme: theme,
                    isBusy: true
                ) {}
            } else if store.needsRuntimeBootstrap {
                AtelierPrimaryButton(
                    title: store.L("一键配置本机环境", "One-Click Setup"),
                    symbol: "wand.and.stars",
                    theme: theme
                ) {
                    store.bootstrapLocalRuntime()
                }
            } else {
                AtelierPrimaryButton(
                    title: store.isStartingServer ? store.L("正在启动…", "Starting...") : store.L("启动本地引擎", "Start Engine"),
                    symbol: "play.fill",
                    theme: theme,
                    isBusy: store.isStartingServer
                ) {
                    store.startServer()
                }
            }
        }
    }

    private var modelsAndDownloadsPanel: some View {
        AtelierPanel(theme: theme, padding: 0) {
            VStack(alignment: .leading, spacing: 0) {
                HStack {
                    VStack(alignment: .leading, spacing: 2) {
                        Text(store.L("模型库", "Model Library"))
                            .font(.system(size: 14, weight: .semibold))
                            .foregroundStyle(theme.inkPrimary)
                        Text(
                            store.customModelsDir != nil
                                ? store.L("自定义目录：\(store.customModelsDir!)", "Custom folder: \(store.customModelsDir!)")
                                : store.L("自动复用本地 models/ 与 Hugging Face 缓存，支持断点续传下载。", "Reuses local models/ and Hugging Face cache with resumable downloads.")
                        )
                        .font(.system(size: 11.5))
                        .foregroundStyle(theme.inkSecondary)
                        .lineLimit(1)
                        .truncationMode(.middle)
                    }

                    Spacer()

                    AtelierSecondaryButton(
                        title: store.L("权重目录…", "Folder..."),
                        symbol: "folder",
                        theme: theme,
                        compact: true
                    ) {
                        store.chooseCustomModelsFolder()
                    }
                }
                .padding(.horizontal, 22)
                .padding(.vertical, 16)

                ForEach(store.models) { model in
                    Rectangle().fill(theme.hairline).frame(height: 1)
                    modelRow(model)
                }
            }
        }
    }

    private func modelRow(_ model: ModelRecord) -> some View {
        let dl = store.modelDownloads[model.id]
        let isResident = model.active && store.isServerOnline

        return VStack(alignment: .leading, spacing: 12) {
            HStack(alignment: .center, spacing: 14) {
                Circle()
                    .fill(isResident ? theme.sage : (model.downloaded ? theme.inkSecondary.opacity(0.6) : Color.clear))
                    .overlay(
                        Circle()
                            .strokeBorder(
                                isResident ? theme.sage : theme.inkTertiary,
                                lineWidth: model.downloaded ? 0 : 1.25
                            )
                    )
                    .frame(width: 8, height: 8)

                VStack(alignment: .leading, spacing: 3) {
                    HStack(alignment: .firstTextBaseline, spacing: 8) {
                        Text(model.name)
                            .font(.system(size: 13.5, weight: .semibold))
                            .foregroundStyle(theme.inkPrimary)

                        Text(model.parameters)
                            .font(.system(size: 11, design: .monospaced))
                            .foregroundStyle(theme.inkTertiary)
                            .lineLimit(1)
                    }

                    Text(model.localizedTagline(in: store.language))
                        .font(.system(size: 12))
                        .foregroundStyle(theme.inkSecondary)
                        .lineLimit(1)
                }

                Spacer(minLength: 12)

                HStack(spacing: 12) {
                    Text(calmModelStatusText(model, isResident: isResident, isDownloading: dl != nil))
                        .font(.system(size: 11.5, weight: .medium))
                        .foregroundStyle(isResident ? theme.sage : theme.inkSecondary)
                        .lineLimit(1)

                    if dl != nil {
                        AtelierSecondaryButton(
                            title: store.L("暂停", "Pause"),
                            symbol: "pause.fill",
                            theme: theme,
                            compact: true
                        ) {
                            store.cancelModelDownload(model.id)
                        }
                    } else if !model.downloaded {
                        AtelierSecondaryButton(
                            title: store.L("下载权重", "Download"),
                            symbol: "arrow.down.to.line",
                            theme: theme,
                            compact: true
                        ) {
                            store.downloadModel(model.id)
                        }
                    } else if isResident {
                        AtelierSecondaryButton(
                            title: store.L("卸载", "Unload"),
                            theme: theme,
                            disabled: store.isMutatingModel,
                            compact: true
                        ) {
                            store.unloadModel()
                        }
                    } else {
                        AtelierSecondaryButton(
                            title: store.L("加载", "Load"),
                            theme: theme,
                            disabled: !store.isServerOnline || store.isMutatingModel,
                            compact: true
                        ) {
                            store.loadModel(model.id)
                        }
                    }
                }
            }

            if let dl {
                VStack(alignment: .leading, spacing: 7) {
                    ProgressTrackBar(fraction: dl.fraction, tint: theme.terracotta, theme: theme, height: 5.5)

                    HStack(spacing: 10) {
                        Text(dl.currentFile.isEmpty ? store.L("正在拉取权重分片…", "Fetching weights...") : dl.currentFile)
                            .font(.system(size: 10.5, design: .monospaced))
                            .foregroundStyle(theme.inkTertiary)
                            .lineLimit(1)
                            .truncationMode(.middle)

                        Spacer()

                        HStack(spacing: 10) {
                            if !dl.formattedBytes.isEmpty {
                                Text(dl.formattedBytes)
                                    .font(.system(size: 11, design: .monospaced))
                                    .monospacedDigit()
                                    .foregroundStyle(theme.inkSecondary)
                            }
                            if !dl.formattedSpeed.isEmpty {
                                Text(dl.formattedSpeed)
                                    .font(.system(size: 11, design: .monospaced))
                                    .monospacedDigit()
                                    .foregroundStyle(theme.inkSecondary)
                            }
                            Text(String(format: "%.1f%%", dl.percent))
                                .font(.system(size: 11, weight: .semibold, design: .monospaced))
                                .monospacedDigit()
                                .foregroundStyle(theme.terracotta)
                        }
                    }
                }
                .padding(.leading, 22)
                .transition(.opacity.combined(with: .move(edge: .top)))
            }
        }
        .padding(.horizontal, 22)
        .padding(.vertical, 15)
        .animation(DS.Motion.quickSpring, value: dl != nil)
    }

    private func calmModelStatusText(_ model: ModelRecord, isResident: Bool, isDownloading: Bool) -> String {
        if isDownloading {
            return store.L("下载中", "Downloading")
        }
        if isResident {
            return store.L("已常驻内存", "Resident")
        }
        if !model.downloaded {
            return store.L("未下载", "Not Downloaded")
        }
        if model.aneCacheStatus.isReady {
            return store.L("已就绪 · ANE 加速", "Ready · ANE")
        }
        return store.L("已就绪", "Ready")
    }

    private var developerIntegrationPanel: some View {
        AtelierPanel(theme: theme, padding: 0) {
            VStack(alignment: .leading, spacing: 0) {
                VStack(alignment: .leading, spacing: 12) {
                    HStack(spacing: 12) {
                        VStack(alignment: .leading, spacing: 2) {
                            Text(store.L("OpenAI 兼容生图接口", "OpenAI Compatible Endpoint"))
                                .font(.system(size: 13, weight: .semibold))
                                .foregroundStyle(theme.inkPrimary)
                            Text(store.openAIBaseURLString)
                                .font(.system(size: 11.5, design: .monospaced))
                                .foregroundStyle(theme.inkSecondary)
                        }

                        Spacer()

                        AtelierSecondaryButton(
                            title: showOpenAISnippet ? store.L("收起示例", "Hide curl") : store.L("查看示例", "Show curl"),
                            theme: theme,
                            compact: true
                        ) {
                            withAnimation(DS.Motion.quickSpring) {
                                showOpenAISnippet.toggle()
                            }
                        }

                        AtelierSecondaryButton(
                            title: store.L("复制地址", "Copy URL"),
                            symbol: "doc.on.doc",
                            theme: theme,
                            compact: true
                        ) {
                            store.copyText(store.openAIBaseURLString, label: store.L("接口地址", "API URL"))
                        }
                    }

                    if showOpenAISnippet {
                        codePreviewBlock(store.openAICurlSnippet) {
                            store.copyText(store.openAICurlSnippet, label: "curl")
                        }
                    }
                }
                .padding(.horizontal, 22)
                .padding(.vertical, 16)

                Rectangle().fill(theme.hairline).frame(height: 1)

                VStack(alignment: .leading, spacing: 12) {
                    HStack(spacing: 12) {
                        VStack(alignment: .leading, spacing: 2) {
                            Text(store.L("MCP 客户端接入", "MCP Server Integration"))
                                .font(.system(size: 13, weight: .semibold))
                                .foregroundStyle(theme.inkPrimary)
                            Text(store.L("适用于 Claude Desktop、Cursor 与 Antigravity", "For Claude Desktop, Cursor, and Antigravity"))
                                .font(.system(size: 11.5))
                                .foregroundStyle(theme.inkSecondary)
                        }

                        Spacer()

                        AtelierSecondaryButton(
                            title: showMCPSnippet ? store.L("收起配置", "Hide JSON") : store.L("查看配置", "Show JSON"),
                            theme: theme,
                            compact: true
                        ) {
                            withAnimation(DS.Motion.quickSpring) {
                                showMCPSnippet.toggle()
                            }
                        }

                        AtelierSecondaryButton(
                            title: store.L("复制配置", "Copy JSON"),
                            symbol: "doc.on.doc",
                            theme: theme,
                            compact: true
                        ) {
                            store.copyText(store.mcpConfigJSON, label: store.L("MCP 配置", "MCP JSON"))
                        }
                    }

                    if showMCPSnippet {
                        codePreviewBlock(store.mcpConfigJSON) {
                            store.copyText(store.mcpConfigJSON, label: "JSON")
                        }
                    }
                }
                .padding(.horizontal, 22)
                .padding(.vertical, 16)
            }
        }
    }

    private func codePreviewBlock(_ code: String, onCopy: @escaping () -> Void) -> some View {
        ZStack(alignment: .topTrailing) {
            Text(code)
                .font(.system(size: 11, design: .monospaced))
                .foregroundStyle(theme.inkSecondary)
                .textSelection(.enabled)
                .padding(14)
                .frame(maxWidth: .infinity, alignment: .topLeading)
                .background(theme.well)
                .clipShape(RoundedRectangle(cornerRadius: 10, style: .continuous))
                .overlay(
                    RoundedRectangle(cornerRadius: 10, style: .continuous)
                        .strokeBorder(theme.hairline, lineWidth: 0.75)
                )

            Button(store.L("复制", "Copy"), action: onCopy)
                .buttonStyle(.plain)
                .font(.system(size: 11, weight: .semibold))
                .foregroundStyle(theme.terracotta)
                .padding(10)
                .pointingHandCursor()
        }
        .transition(.opacity.combined(with: .move(edge: .top)))
    }
}
