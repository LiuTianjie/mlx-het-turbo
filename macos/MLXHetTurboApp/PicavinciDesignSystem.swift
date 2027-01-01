import AppKit
import CoreText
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

// MARK: - Trackpad Haptics Helper (macOS Native Tactile Detents)

@MainActor
enum PicavinciHaptics {
    static func alignment() {
        NSHapticFeedbackManager.defaultPerformer.perform(.alignment, performanceTime: .default)
    }

    static func levelChange() {
        NSHapticFeedbackManager.defaultPerformer.perform(.levelChange, performanceTime: .default)
    }

    static func generic() {
        NSHapticFeedbackManager.defaultPerformer.perform(.generic, performanceTime: .default)
    }
}

// MARK: - AppKit Window Minimum Size & Seamless Full-Content Chrome Enforcer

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
        var targetMinSize: CGSize = CGSize(width: 980, height: 660)
        private var didClearInitialFocus = false

        override func viewDidMoveToWindow() {
            super.viewDidMoveToWindow()
            applyWindowConfiguration()
            if !didClearInitialFocus, let win = window {
                didClearInitialFocus = true
                DispatchQueue.main.async {
                    win.makeFirstResponder(nil)
                }
            }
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
            window.titlebarSeparatorStyle = .none
            window.toolbarStyle = .unified
            if window.toolbar == nil {
                let unifiedBar = NSToolbar(identifier: NSToolbar.Identifier("PicavinciUnifiedToolbar"))
                unifiedBar.showsBaselineSeparator = false
                window.toolbar = unifiedBar
            }
            window.isMovableByWindowBackground = false
            window.backgroundColor = .clear
        }
    }
}

// MARK: - Dedicated Titlebar-Only Window Drag Region (Never Intercepts Canvas Brush / Box-Select!)

struct WindowTitlebarDragArea: NSViewRepresentable {
    func makeNSView(context: Context) -> NSView {
        TitlebarDragNSView()
    }

    func updateNSView(_ nsView: NSView, context: Context) {}

    private final class TitlebarDragNSView: NSView {
        override var mouseDownCanMoveWindow: Bool { false }

        override func mouseDown(with event: NSEvent) {
            if event.clickCount == 2 {
                window?.performZoom(nil)
            } else {
                window?.performDrag(with: event)
            }
        }
    }
}

// MARK: - Native Pointing-Hand Cursor Modifier (macOS 15+ .pointerStyle(.link) — 100% Reliable Inside ScrollView & Glass!)

@MainActor
private enum LegacyCursorStack {
    private static var hoverDepth: Int = 0

    static func enter() {
        hoverDepth += 1
        NSCursor.pointingHand.set()
    }

    static func exit() {
        hoverDepth = max(0, hoverDepth - 1)
        if hoverDepth == 0 {
            NSCursor.arrow.set()
        }
    }
}

private struct InteractiveCursorModifier: ViewModifier {
    @Environment(\.isSnapshotRendering) private var isSnapshotRendering
    let enabled: Bool
    @State private var isInside: Bool = false

    func body(content: Content) -> some View {
        if isSnapshotRendering || !enabled {
            content
        } else if #available(macOS 15.0, *) {
            content.pointerStyle(.link)
        } else {
            content
                .onHover { hovering in
                    if hovering && !isInside {
                        isInside = true
                        LegacyCursorStack.enter()
                    } else if !hovering && isInside {
                        isInside = false
                        LegacyCursorStack.exit()
                    }
                }
                .onDisappear {
                    if isInside {
                        isInside = false
                        LegacyCursorStack.exit()
                    }
                }
        }
    }
}

extension View {
    func pointingHandCursor(_ enabled: Bool = true) -> some View {
        modifier(InteractiveCursorModifier(enabled: enabled))
    }

    /// Crisp, fast-appearing (~180ms) native-styled hover tooltip for icon-only controls.
    func picavinciTooltip(_ text: String, edge: PicavinciTooltipEdge = .top) -> some View {
        modifier(PicavinciTooltipModifier(text: text, edge: edge))
    }
}

enum PicavinciTooltipEdge: Sendable {
    case top
    case bottom
    case leading
    case trailing
}

private struct PicavinciTooltipBubbleView: View {
    let text: String
    let isDark: Bool

    static let shadowPad: CGFloat = 10

    var body: some View {
        Text(text)
            .font(.system(size: 11, weight: .medium))
            .foregroundStyle(isDark ? Color(hex: 0xF8FAFC) : Color(hex: 0x0F172A))
            .lineLimit(1)
            .fixedSize()
            .padding(.horizontal, 9.5)
            .padding(.vertical, 5)
            .background(
                Capsule()
                    .fill(isDark ? Color(hex: 0x161A23).opacity(0.96) : Color.white.opacity(0.97))
            )
            .overlay(
                Capsule()
                    .strokeBorder(
                        isDark ? Color.white.opacity(0.15) : Color(hex: 0x0F172A, alpha: 0.12),
                        lineWidth: 0.75
                    )
            )
            .shadow(
                color: .black.opacity(isDark ? 0.34 : 0.14),
                radius: 7,
                y: 3
            )
            .padding(Self.shadowPad)
    }
}

@MainActor
private final class PicavinciTooltipPanelController {
    static let shared = PicavinciTooltipPanelController()

    private var panel: NSPanel?
    private var currentToken: UUID?
    private var eventMonitor: Any?
    private var resignObserver: NSObjectProtocol?

    private init() {
        eventMonitor = NSEvent.addLocalMonitorForEvents(matching: [.leftMouseDown, .rightMouseDown, .scrollWheel]) { event in
            Task { @MainActor in
                PicavinciTooltipPanelController.shared.hideAll()
            }
            return event
        }
        resignObserver = NotificationCenter.default.addObserver(
            forName: NSApplication.didResignActiveNotification,
            object: nil,
            queue: .main
        ) { _ in
            Task { @MainActor in
                PicavinciTooltipPanelController.shared.hideAll()
            }
        }
    }

    func show(token: UUID, text: String, anchorView: NSView, preferredEdge: PicavinciTooltipEdge, isDark: Bool) {
        guard !text.isEmpty, let parentWindow = anchorView.window, parentWindow.isVisible else { return }

        let rectInWindow = anchorView.convert(anchorView.bounds, to: nil)
        let anchorRect = parentWindow.convertToScreen(rectInWindow)
        guard anchorRect.width > 0, anchorRect.height > 0 else { return }

        let hosting = NSHostingView(rootView: PicavinciTooltipBubbleView(text: text, isDark: isDark))
        hosting.layoutSubtreeIfNeeded()
        let fullSize = hosting.fittingSize
        let pad = PicavinciTooltipBubbleView.shadowPad
        let visualSize = NSSize(
            width: max(20, fullSize.width - pad * 2),
            height: max(18, fullSize.height - pad * 2)
        )

        let screenSafe = ((parentWindow.screen ?? NSScreen.main)?.visibleFrame
            ?? NSRect(x: 0, y: 0, width: 1440, height: 900)).insetBy(dx: 8, dy: 8)
        let windowOverlap = parentWindow.frame.intersection(screenSafe)
        let windowSafe: NSRect = (
            windowOverlap.width >= visualSize.width + 16 && windowOverlap.height >= visualSize.height + 16
        ) ? windowOverlap.insetBy(dx: 8, dy: 8) : screenSafe

        // Strictly place tooltip OUTSIDE anchorRect along its primary axis; only clamp the perpendicular axis.
        let gap: CGFloat = 10
        let candidateEdges: [PicavinciTooltipEdge] = {
            switch preferredEdge {
            case .top: return [.top, .bottom, .leading, .trailing]
            case .bottom: return [.bottom, .top, .leading, .trailing]
            case .leading: return [.leading, .trailing, .top, .bottom]
            case .trailing: return [.trailing, .leading, .top, .bottom]
            }
        }()

        func clampedRect(for edge: PicavinciTooltipEdge, within bounds: NSRect) -> NSRect {
            let x: CGFloat
            let y: CGFloat
            switch edge {
            case .top:
                let rawX = anchorRect.midX - visualSize.width / 2
                x = min(max(rawX, bounds.minX), max(bounds.minX, bounds.maxX - visualSize.width))
                y = anchorRect.maxY + gap
            case .bottom:
                let rawX = anchorRect.midX - visualSize.width / 2
                x = min(max(rawX, bounds.minX), max(bounds.minX, bounds.maxX - visualSize.width))
                y = anchorRect.minY - gap - visualSize.height
            case .leading:
                x = anchorRect.minX - gap - visualSize.width
                let rawY = anchorRect.midY - visualSize.height / 2
                y = min(max(rawY, bounds.minY), max(bounds.minY, bounds.maxY - visualSize.height))
            case .trailing:
                x = anchorRect.maxX + gap
                let rawY = anchorRect.midY - visualSize.height / 2
                y = min(max(rawY, bounds.minY), max(bounds.minY, bounds.maxY - visualSize.height))
            }
            return NSRect(origin: NSPoint(x: x, y: y), size: visualSize)
        }

        // 1. Prefer an edge that fits inside the window AND never touches the anchor button
        // 2. Otherwise allow floating outside the window edge (still inside screenSafe) — NEVER overlap the button!
        var chosenRect: NSRect?
        for bounds in [windowSafe, screenSafe] {
            for edge in candidateEdges {
                let candidate = clampedRect(for: edge, within: bounds)
                if bounds.contains(candidate) && !candidate.intersects(anchorRect) {
                    chosenRect = candidate
                    break
                }
            }
            if chosenRect != nil { break }
        }
        let finalVisualRect = chosenRect ?? clampedRect(for: candidateEdges[0], within: screenSafe)
        let pt = finalVisualRect.origin

        let panelFrame = NSRect(
            x: round(pt.x - pad),
            y: round(pt.y - pad),
            width: ceil(fullSize.width),
            height: ceil(fullSize.height)
        )

        let p: NSPanel
        if let existing = panel {
            p = existing
        } else {
            let created = NSPanel(
                contentRect: panelFrame,
                styleMask: [.borderless, .nonactivatingPanel],
                backing: .buffered,
                defer: false
            )
            created.isOpaque = false
            created.backgroundColor = .clear
            created.hasShadow = false
            created.ignoresMouseEvents = true
            created.level = .popUpMenu
            created.collectionBehavior = [.transient, .ignoresCycle, .fullScreenAuxiliary]
            created.animationBehavior = .none
            panel = created
            p = created
        }

        currentToken = token
        p.contentView = hosting
        p.setFrame(panelFrame, display: true)
        p.alphaValue = 0
        p.orderFront(nil)

        NSAnimationContext.runAnimationGroup { ctx in
            ctx.duration = 0.13
            ctx.timingFunction = CAMediaTimingFunction(name: .easeOut)
            p.animator().alphaValue = 1
        }
    }

    func hide(token: UUID) {
        guard currentToken == token else { return }
        hideAll()
    }

    func hideAll() {
        currentToken = nil
        guard let p = panel, p.isVisible else { return }
        p.orderOut(nil)
    }
}

private final class TooltipAnchorBox {
    weak var view: NSView?
}

private struct TooltipAnchorBridge: NSViewRepresentable {
    let box: TooltipAnchorBox

    func makeNSView(context: Context) -> NSView {
        let view = PassiveAnchorNSView()
        box.view = view
        return view
    }

    func updateNSView(_ nsView: NSView, context: Context) {
        box.view = nsView
    }

    private final class PassiveAnchorNSView: NSView {
        override func hitTest(_ point: NSPoint) -> NSView? { nil }
    }
}

private struct PicavinciTooltipModifier: ViewModifier {
    @Environment(\.isSnapshotRendering) private var isSnapshotRendering
    @Environment(\.colorScheme) private var colorScheme
    let text: String
    let edge: PicavinciTooltipEdge

    @State private var token = UUID()
    @State private var anchorBox = TooltipAnchorBox()
    @State private var hoverTask: Task<Void, Never>?

    func body(content: Content) -> some View {
        if isSnapshotRendering || text.isEmpty {
            content
        } else {
            content
                .accessibilityLabel(text)
                .background(TooltipAnchorBridge(box: anchorBox))
                .onHover { hovering in
                    hoverTask?.cancel()
                    if hovering {
                        let capturedToken = token
                        let capturedText = text
                        let capturedEdge = edge
                        let capturedDark = (colorScheme == .dark)
                        hoverTask = Task { @MainActor in
                            try? await Task.sleep(for: .milliseconds(180))
                            guard !Task.isCancelled, let view = anchorBox.view else { return }
                            PicavinciTooltipPanelController.shared.show(
                                token: capturedToken,
                                text: capturedText,
                                anchorView: view,
                                preferredEdge: capturedEdge,
                                isDark: capturedDark
                            )
                        }
                    } else {
                        PicavinciTooltipPanelController.shared.hide(token: token)
                    }
                }
                .onDisappear {
                    hoverTask?.cancel()
                    PicavinciTooltipPanelController.shared.hide(token: token)
                }
        }
    }
}

// MARK: - Native NSVisualEffectView Bridge (Snapshot-Safe Vibrancy)

struct NativeVisualEffectBackdrop: NSViewRepresentable {
    let material: NSVisualEffectView.Material
    let blendingMode: NSVisualEffectView.BlendingMode
    let isDark: Bool

    func makeNSView(context: Context) -> NSVisualEffectView {
        let view = NSVisualEffectView()
        view.material = material
        view.blendingMode = blendingMode
        view.state = .active
        view.appearance = NSAppearance(named: isDark ? .darkAqua : .aqua)
        return view
    }

    func updateNSView(_ nsView: NSVisualEffectView, context: Context) {
        nsView.material = material
        nsView.blendingMode = blendingMode
        nsView.appearance = NSAppearance(named: isDark ? .darkAqua : .aqua)
    }
}

// MARK: - Unified macOS 14–26 Liquid Glass & Frosted HUD Modifier

struct PicavinciGlassBackground<S: InsettableShape>: View {
    @Environment(\.isSnapshotRendering) private var isSnapshotRendering
    let shape: S
    let theme: InstrumentTheme
    var elevated: Bool = false
    var interactive: Bool = false
    var forceDark: Bool = false

    private var darkLook: Bool { forceDark || theme.isDark }

    var body: some View {
        ZStack {
            if isSnapshotRendering {
                shape.fill(fallbackFill)
            } else {
                #if compiler(>=6.2)
                if #available(macOS 26.0, *) {
                    if interactive {
                        shape
                            .fill(glassTint)
                            .glassEffect(.regular.interactive(), in: shape)
                    } else {
                        shape
                            .fill(glassTint)
                            .glassEffect(.regular, in: shape)
                    }
                } else {
                    vibrancyFallback
                }
                #else
                vibrancyFallback
                #endif
            }
        }
        .overlay(
            shape.strokeBorder(
                LinearGradient(
                    colors: [
                        darkLook ? Color.white.opacity(elevated ? 0.20 : 0.14) : Color.white.opacity(0.92),
                        darkLook ? Color.white.opacity(0.05) : Color(hex: 0x0F172A, alpha: 0.08)
                    ],
                    startPoint: .top,
                    endPoint: .bottom
                ),
                lineWidth: 0.85
            )
            .allowsHitTesting(false)
        )
        .shadow(
            color: .black.opacity(darkLook ? (elevated ? 0.44 : 0.30) : (elevated ? 0.11 : 0.06)),
            radius: elevated ? 26 : 14,
            y: elevated ? 10 : 4
        )
    }

    private var vibrancyFallback: some View {
        ZStack {
            NativeVisualEffectBackdrop(
                material: elevated ? .hudWindow : .popover,
                blendingMode: .withinWindow,
                isDark: darkLook
            )
            shape.fill(glassTint)
        }
        .clipShape(shape)
    }

    private var glassTint: Color {
        if darkLook {
            return elevated
                ? Color(hex: 0x131720, alpha: 0.72)
                : Color(hex: 0x161B26, alpha: 0.62)
        } else {
            return elevated
                ? Color.white.opacity(0.76)
                : Color.white.opacity(0.64)
        }
    }

    private var fallbackFill: Color {
        if darkLook {
            return elevated ? Color(hex: 0x171C26, alpha: 0.94) : Color(hex: 0x141821, alpha: 0.90)
        } else {
            return elevated ? Color.white.opacity(0.95) : Color.white.opacity(0.88)
        }
    }
}

extension View {
    func picavinciGlass<S: InsettableShape>(
        in shape: S,
        theme: InstrumentTheme,
        elevated: Bool = false,
        interactive: Bool = false,
        forceDark: Bool = false
    ) -> some View {
        background(
            PicavinciGlassBackground(
                shape: shape,
                theme: theme,
                elevated: elevated,
                interactive: interactive,
                forceDark: forceDark
            )
        )
    }
}

// MARK: - Tactile Spring Button Style

struct TactilePressButtonStyle: ButtonStyle {
    var pressedScale: CGFloat = 0.968

    func makeBody(configuration: Configuration) -> some View {
        configuration.label
            .scaleEffect(configuration.isPressed ? pressedScale : 1.0)
            .opacity(configuration.isPressed ? 0.90 : 1.0)
            .animation(.spring(response: 0.20, dampingFraction: 0.76), value: configuration.isPressed)
    }
}

// MARK: - Design Tokens & Picavinci Aerospace Obsidian / Anodized Titanium Theme

enum DS {
    static let minWindowWidth: CGFloat = 980
    static let minWindowHeight: CGFloat = 660
    static let topBarHeight: CGFloat = 52

    enum Space {
        static let xs: CGFloat = 4
        static let sm: CGFloat = 8
        static let md: CGFloat = 12
        static let lg: CGFloat = 16
        static let xl: CGFloat = 24
        static let xxl: CGFloat = 32
        static let maxDocumentWidth: CGFloat = 1040
    }

    enum Motion {
        static let tabSpring = Animation.spring(response: 0.30, dampingFraction: 0.84)
        static let panelSpring = Animation.spring(response: 0.36, dampingFraction: 0.86)
        static let quickSpring = Animation.spring(response: 0.22, dampingFraction: 0.80)
        static let revealSpring = Animation.spring(response: 0.44, dampingFraction: 0.85)
    }
}

struct InstrumentTheme: Sendable {
    let isDark: Bool
    let accentPreference: AccentThemePreference

    init(colorScheme: ColorScheme, accent: AccentThemePreference = .platinumSilver) {
        self.isDark = (colorScheme == .dark)
        self.accentPreference = accent
    }

    // Aerospace Obsidian (Dark) / Anodized Titanium Light (Light)
    var canvas: Color {
        isDark ? Color(hex: 0x0B0D11) : Color(hex: 0xF1F4F8)
    }

    var canvasDeep: Color {
        isDark ? Color(hex: 0x07090D) : Color(hex: 0xE7ECF2)
    }

    var cinemaCanvas: Color {
        Color(hex: 0x080A0E)
    }

    var rail: Color {
        isDark ? Color(hex: 0x10131A) : Color(hex: 0xE8EDF4)
    }

    var surface: Color {
        isDark ? Color(hex: 0x141821) : Color(hex: 0xFFFFFF)
    }

    var surfaceElevated: Color {
        isDark ? Color(hex: 0x1C2230) : Color(hex: 0xFFFFFF)
    }

    var bezelTray: Color {
        isDark ? Color(hex: 0x0F1219) : Color(hex: 0xE5EAF1)
    }

    var well: Color {
        isDark ? Color(hex: 0x191E2A) : Color(hex: 0xE4E9F1)
    }

    var hoverFill: Color {
        isDark
            ? Color.white.opacity(0.075)
            : Color(hex: 0x0F172A, alpha: 0.055)
    }

    var hoverFillStrong: Color {
        isDark
            ? Color.white.opacity(0.125)
            : Color(hex: 0x0F172A, alpha: 0.095)
    }

    var inkPrimary: Color {
        isDark ? Color(hex: 0xF1F5F9) : Color(hex: 0x0F172A)
    }

    var inkSecondary: Color {
        isDark ? Color(hex: 0x94A3B8) : Color(hex: 0x475569)
    }

    var inkTertiary: Color {
        isDark ? Color(hex: 0x64748B) : Color(hex: 0x94A3B8)
    }

    var hairline: Color {
        isDark
            ? Color(hex: 0xCBD5E1, alpha: 0.09)
            : Color(hex: 0x0F172A, alpha: 0.08)
    }

    var hairlineStrong: Color {
        isDark
            ? Color(hex: 0xE2E8F0, alpha: 0.16)
            : Color(hex: 0x0F172A, alpha: 0.14)
    }

    // Dynamic Swappable Focal Accent (default: Pure Monochrome Titanium / Obsidian — Zero Web Blue!)
    var accent: Color {
        switch accentPreference {
        case .platinumSilver:
            return isDark ? Color(hex: 0xECEFF4) : Color(hex: 0x181C24)
        case .leicaVermilion:
            return isDark ? Color(hex: 0xDC5B3F) : Color(hex: 0xC84B31)
        case .auroraCyan:
            return isDark ? Color(hex: 0x38BDF8) : Color(hex: 0x0E7490)
        case .opticalBlue:
            return isDark ? Color(hex: 0x3B82F6) : Color(hex: 0x2563EB)
        }
    }

    var accentForeground: Color {
        if accentPreference == .platinumSilver && isDark {
            return Color(hex: 0x0B0D11)
        }
        return .white
    }

    func effectiveAccent(forceDark: Bool) -> Color {
        let dark = forceDark || isDark
        switch accentPreference {
        case .platinumSilver:
            return dark ? Color(hex: 0xECEFF4) : Color(hex: 0x181C24)
        case .leicaVermilion:
            return dark ? Color(hex: 0xDC5B3F) : Color(hex: 0xC84B31)
        case .auroraCyan:
            return dark ? Color(hex: 0x38BDF8) : Color(hex: 0x0E7490)
        case .opticalBlue:
            return dark ? Color(hex: 0x3B82F6) : Color(hex: 0x2563EB)
        }
    }

    func effectiveAccentForeground(forceDark: Bool) -> Color {
        let dark = forceDark || isDark
        if accentPreference == .platinumSilver && dark {
            return Color(hex: 0x0B0D11)
        }
        return .white
    }

    var accentRGB: (r: Double, g: Double, b: Double) {
        switch accentPreference {
        case .platinumSilver:
            return isDark ? (212, 224, 240) : (64, 74, 92)
        case .leicaVermilion:
            return isDark ? (220, 91, 63) : (200, 75, 49)
        case .auroraCyan:
            return isDark ? (56, 189, 248) : (14, 116, 144)
        case .opticalBlue:
            return isDark ? (59, 130, 246) : (37, 99, 235)
        }
    }

    // Legacy compatibility alias so existing views compile seamlessly
    var terracotta: Color { accent }

    // Restrained Precision Hardware Telemetry Tints (Calm Anodized Metals — No Loud Neon Web Blue)
    var neuralCyan: Color {
        isDark ? Color(hex: 0x94A3B8) : Color(hex: 0x475569)
    }

    var sage: Color {
        isDark ? Color(hex: 0x34D399) : Color(hex: 0x059669)
    }

    var slate: Color {
        isDark ? Color(hex: 0x94A3B8) : Color(hex: 0x475569)
    }

    var ochre: Color {
        isDark ? Color(hex: 0xF59E0B) : Color(hex: 0xD97706)
    }

    var crimson: Color {
        isDark ? Color(hex: 0xF87171) : Color(hex: 0xDC2626)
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

// MARK: - Official Picavinci Brand Assets (picavinci.iseeu.work Official Portrait Icon + Ysabeau SC Wordmark)

@MainActor
enum PicavinciBrandAssets {
    private static var didRegisterFonts = false
    private static var cachedLogo: NSImage?

    static func registerCustomFontsIfNeeded() {
        guard !didRegisterFonts else { return }
        didRegisterFonts = true

        var candidateURLs: [URL] = []
        if let bundleURL = Bundle.main.url(forResource: "YsabeauSC-Medium", withExtension: "ttf") {
            candidateURLs.append(bundleURL)
        }
        if let repo = LocalRepoDiscovery.resolveRepoRoot() {
            candidateURLs.append(repo.appendingPathComponent("macos/MLXHetTurboApp/Resources/YsabeauSC-Medium.ttf"))
        }
        for url in candidateURLs where FileManager.default.fileExists(atPath: url.path) {
            CTFontManagerRegisterFontsForURL(url as CFURL, .process, nil)
            break
        }
    }

    static var logoImage: NSImage? {
        if let cachedLogo { return cachedLogo }
        var candidateURLs: [URL] = []
        if let bundleURL = Bundle.main.url(forResource: "PicavinciLogo", withExtension: "png") {
            candidateURLs.append(bundleURL)
        }
        if let repo = LocalRepoDiscovery.resolveRepoRoot() {
            candidateURLs.append(repo.appendingPathComponent("macos/MLXHetTurboApp/Resources/PicavinciLogo.png"))
        }
        for url in candidateURLs where FileManager.default.fileExists(atPath: url.path) {
            if let img = NSImage(contentsOf: url) {
                cachedLogo = img
                return img
            }
        }
        return nil
    }
}

struct PicavinciPrismMarkView: View {
    let theme: InstrumentTheme
    var size: CGFloat = 24
    var forceDarkPlate: Bool = false

    var body: some View {
        let darkLook = forceDarkPlate || theme.isDark
        Group {
            if let logo = PicavinciBrandAssets.logoImage {
                Image(nsImage: logo)
                    .resizable()
                    .interpolation(.high)
                    .aspectRatio(contentMode: .fill)
                    .frame(width: size, height: size)
                    .clipShape(Circle())
                    .overlay(
                        Circle()
                            .strokeBorder(
                                darkLook ? Color.white.opacity(0.16) : Color.black.opacity(0.10),
                                lineWidth: 0.65
                            )
                    )
                    .shadow(color: .black.opacity(darkLook ? 0.35 : 0.12), radius: 3, y: 1)
            } else {
                Circle()
                    .fill(darkLook ? Color(hex: 0x222834) : Color(hex: 0x181C24))
                    .frame(width: size, height: size)
            }
        }
    }
}

struct PicavinciWordmarkView: View {
    let theme: InstrumentTheme
    var size: CGFloat = 20
    var forceDark: Bool = false

    var body: some View {
        let darkLook = forceDark || theme.isDark
        Text("Picavinci")
            .font(.custom("YsabeauSC-Medium", size: size))
            .foregroundStyle(darkLook ? Color(hex: 0xF8FAFC) : Color(hex: 0x11141B))
            .shadow(color: darkLook ? .black.opacity(0.28) : .clear, radius: 2, y: 1)
    }
}

// MARK: - Ambient Artwork Optical Aura (Samples Dominant Color Once per Image)

@MainActor
enum ArtworkAuraColorCache {
    private static var cache: [String: Color] = [:]

    static func auraColor(forKey key: String, image: NSImage?, fallback: Color) -> Color {
        if let cached = cache[key] {
            return cached
        }
        guard let image, let cg = image.cgImage(forProposedRect: nil, context: nil, hints: nil) else {
            return fallback
        }
        let sampleW = 8
        let sampleH = 8
        var rgba = [UInt8](repeating: 0, count: sampleW * sampleH * 4)
        let cs = CGColorSpaceCreateDeviceRGB()
        guard let ctx = CGContext(
            data: &rgba,
            width: sampleW,
            height: sampleH,
            bitsPerComponent: 8,
            bytesPerRow: sampleW * 4,
            space: cs,
            bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
        ) else {
            return fallback
        }
        ctx.interpolationQuality = .low
        ctx.draw(cg, in: CGRect(x: 0, y: 0, width: sampleW, height: sampleH))

        var rSum: Double = 0
        var gSum: Double = 0
        var bSum: Double = 0
        var weightSum: Double = 0
        for i in 0..<(sampleW * sampleH) {
            let r = Double(rgba[i * 4]) / 255.0
            let g = Double(rgba[i * 4 + 1]) / 255.0
            let b = Double(rgba[i * 4 + 2]) / 255.0
            let maxC = max(r, g, b)
            let minC = min(r, g, b)
            let sat = maxC > 0.01 ? (maxC - minC) / maxC : 0
            let w = 0.35 + sat * 1.65
            rSum += r * w
            gSum += g * w
            bSum += b * w
            weightSum += w
        }
        guard weightSum > 0 else { return fallback }
        let color = Color(
            red: min(1.0, (rSum / weightSum) * 1.08),
            green: min(1.0, (gSum / weightSum) * 1.08),
            blue: min(1.0, (bSum / weightSum) * 1.08)
        )
        cache[key] = color
        if cache.count > 96 {
            cache.removeAll(keepingCapacity: true)
            cache[key] = color
        }
        return color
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

// MARK: - Spring-Animated Sliding Pill Control

struct SlidingSegmentedControl<Option: Hashable>: View {
    struct Item: Identifiable {
        let value: Option
        let title: String
        var symbol: String? = nil
        var badgeCount: Int? = nil
        var dotColor: Color? = nil
        var id: Option { value }
    }

    let items: [Item]
    @Binding var selection: Option
    let theme: InstrumentTheme
    var monospaced: Bool = false
    var expandEqually: Bool = false
    var itemPaddingH: CGFloat = 12
    var height: CGFloat = 28
    var forceDark: Bool = false
    var glassContainer: Bool = false
    var trackColor: Color? = nil

    @Namespace private var thumbNamespace
    @State private var hoveredID: Option?

    private var darkLook: Bool { forceDark || theme.isDark }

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
                            PicavinciGlyph(name: symbol, size: 12.5, strokeWidth: 1.7)
                        }
                        Text(item.title)
                            .font(
                                monospaced
                                    ? .system(size: 11.5, weight: isSelected ? .semibold : .medium, design: .monospaced)
                                    : .system(size: 12, weight: isSelected ? .semibold : .medium)
                            )
                            .monospacedDigit()
                            .lineLimit(1)
                        if let count = item.badgeCount, count > 0 {
                            Text("\(count)")
                                .font(.system(size: 10, weight: .medium, design: .monospaced))
                                .monospacedDigit()
                                .opacity(isSelected ? 0.72 : 0.52)
                        }
                        if let dotColor = item.dotColor {
                            Circle()
                                .fill(dotColor)
                                .frame(width: 5.5, height: 5.5)
                        }
                    }
                    .foregroundStyle(foregroundColor(isSelected: isSelected, isHovered: isHovered))
                    .frame(maxWidth: expandEqually ? .infinity : nil)
                    .padding(.horizontal, itemPaddingH)
                    .frame(height: height)
                    .contentShape(Capsule())
                    .background {
                        if isSelected {
                            Capsule()
                                .fill(darkLook ? Color.white.opacity(0.14) : Color.white)
                                .overlay(
                                    Capsule()
                                        .strokeBorder(
                                            darkLook ? Color.white.opacity(0.18) : Color(hex: 0x0F172A, alpha: 0.08),
                                            lineWidth: 0.7
                                        )
                                )
                                .shadow(
                                    color: .black.opacity(darkLook ? 0.24 : 0.06),
                                    radius: 4,
                                    y: 1
                                )
                                .matchedGeometryEffect(id: "SegmentThumb", in: thumbNamespace)
                        } else if isHovered {
                            Capsule()
                                .fill(darkLook ? Color.white.opacity(0.06) : Color(hex: 0x0F172A, alpha: 0.045))
                        }
                    }
                }
                .buttonStyle(TactilePressButtonStyle(pressedScale: 0.96))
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
        .padding(3.5)
        .background {
            if glassContainer {
                PicavinciGlassBackground(shape: Capsule(), theme: theme, elevated: false, interactive: true, forceDark: forceDark)
            } else {
                Capsule()
                    .fill(trackColor ?? (darkLook ? Color.white.opacity(0.06) : theme.well))
                    .overlay(
                        Capsule()
                            .strokeBorder(darkLook ? Color.white.opacity(0.09) : theme.hairline, lineWidth: 0.75)
                            .allowsHitTesting(false)
                    )
            }
        }
    }

    private func foregroundColor(isSelected: Bool, isHovered: Bool) -> Color {
        if darkLook {
            if isSelected { return Color(hex: 0xF8FAFC) }
            return isHovered ? Color(hex: 0xE2E8F0) : Color(hex: 0x94A3B8)
        } else {
            if isSelected { return theme.inkPrimary }
            return isHovered ? theme.inkPrimary.opacity(0.85) : theme.inkSecondary
        }
    }
}

// MARK: - Native Collapsible Dropdown Parameter Pill (Clean Uncluttered Composer Controls)

struct PicavinciMenuPill<MenuContent: View>: View {
    let value: String
    var prefix: String? = nil
    var tooltip: String? = nil
    let theme: InstrumentTheme
    var monospaced: Bool = false
    var forceDark: Bool = false
    var height: CGFloat = 26
    @ViewBuilder let menuContent: () -> MenuContent

    @Environment(\.isSnapshotRendering) private var isSnapshotRendering
    @State private var isHovered: Bool = false

    private var darkLook: Bool { forceDark || theme.isDark }

    var body: some View {
        Group {
            if isSnapshotRendering {
                pillLabel
            } else {
                Menu {
                    menuContent()
                } label: {
                    pillLabel
                }
                .menuStyle(.borderlessButton)
                .menuIndicator(.hidden)
                .fixedSize()
                .pointingHandCursor()
                .onHover { hovering in
                    withAnimation(.easeOut(duration: 0.12)) {
                        isHovered = hovering
                    }
                }
                .picavinciTooltip(tooltip ?? "", edge: .top)
            }
        }
    }

    private var pillLabel: some View {
        HStack(spacing: 5) {
            if let prefix, !prefix.isEmpty {
                Text(prefix)
                    .font(.system(size: 10.5, weight: .medium))
                    .foregroundStyle(darkLook ? Color(hex: 0x94A3B8) : theme.inkTertiary)
            }
            Text(value)
                .font(
                    monospaced
                        ? .system(size: 11, weight: .semibold, design: .monospaced)
                        : .system(size: 11.5, weight: .semibold)
                )
                .foregroundStyle(darkLook ? Color(hex: 0xF1F5F9) : theme.inkPrimary)
                .lineLimit(1)
            PicavinciIcon(symbol: .chevronDown, size: 9.5, strokeWidth: 2.0)
                .foregroundStyle(darkLook ? Color(hex: 0x94A3B8) : theme.inkTertiary)
        }
        .padding(.horizontal, 10)
        .frame(height: height)
        .background {
            Capsule()
                .fill(
                    darkLook
                        ? Color.white.opacity(isHovered ? 0.12 : 0.07)
                        : (isHovered ? Color(hex: 0x0F172A, alpha: 0.075) : theme.well)
                )
        }
        .overlay(
            Capsule()
                .strokeBorder(
                    darkLook
                        ? Color.white.opacity(isHovered ? 0.18 : 0.10)
                        : Color(hex: 0x0F172A, alpha: isHovered ? 0.13 : 0.07),
                    lineWidth: 0.75
                )
                .allowsHitTesting(false)
        )
        .contentShape(Capsule())
    }
}

// MARK: - Circular Floating Glass Tool Orb (Signature Apple Pro Darkroom Primitive)

struct PicavinciGlassOrbButton: View {
    let symbol: String
    let tooltip: String
    let theme: InstrumentTheme
    var isActive: Bool = false
    var isDestructive: Bool = false
    var disabled: Bool = false
    var forceDark: Bool = false
    var size: CGFloat = 36
    var tooltipEdge: PicavinciTooltipEdge = .bottom
    let action: () -> Void

    @State private var isHovered: Bool = false

    private var darkLook: Bool { forceDark || theme.isDark }

    var body: some View {
        Button(action: action) {
            PicavinciGlyph(name: symbol, size: size * 0.46, strokeWidth: isActive ? 1.8 : 1.6)
                .foregroundStyle(foregroundColor)
                .frame(width: size, height: size)
                .contentShape(Circle())
                .picavinciGlass(in: Circle(), theme: theme, elevated: isHovered, interactive: true, forceDark: forceDark)
                .overlay(
                    Circle()
                        .fill(overlayTint)
                )
                .overlay(
                    Circle()
                        .strokeBorder(activeBorder, lineWidth: isActive ? 1.2 : 0)
                )
                .scaleEffect(isHovered && !disabled ? 1.055 : 1.0)
        }
        .buttonStyle(TactilePressButtonStyle(pressedScale: 0.93))
        .disabled(disabled)
        .pointingHandCursor(!disabled)
        .onHover { hovering in
            withAnimation(DS.Motion.quickSpring) {
                isHovered = hovering
            }
        }
        .picavinciTooltip(tooltip, edge: tooltipEdge)
    }

    private var foregroundColor: Color {
        if disabled { return (darkLook ? Color.white : theme.inkTertiary).opacity(0.32) }
        if isDestructive { return isHovered ? theme.crimson : (darkLook ? Color(hex: 0xCBD5E1) : theme.inkSecondary) }
        if isActive { return theme.accent }
        return isHovered
            ? (darkLook ? .white : theme.inkPrimary)
            : (darkLook ? Color(hex: 0xCBD5E1) : theme.inkSecondary)
    }

    private var overlayTint: Color {
        if disabled { return .clear }
        if isDestructive && isHovered { return theme.crimson.opacity(0.14) }
        if isActive { return theme.accent.opacity(0.16) }
        return .clear
    }

    private var activeBorder: Color {
        isActive ? theme.accent.opacity(0.55) : .clear
    }
}

// MARK: - Compact Interactive Buttons (Capsule-First Native Craft)

struct AtelierIconButton: View {
    let symbol: String
    let tooltip: String
    let theme: InstrumentTheme
    var isActive: Bool = false
    var isDestructive: Bool = false
    var disabled: Bool = false
    var forceDark: Bool = false
    var size: CGFloat = 30
    var tooltipEdge: PicavinciTooltipEdge = .top
    let action: () -> Void

    @State private var isHovered: Bool = false
    private var darkLook: Bool { forceDark || theme.isDark }

    var body: some View {
        Button(action: action) {
            PicavinciGlyph(name: symbol, size: size * 0.48, strokeWidth: isActive ? 1.85 : 1.65)
                .foregroundStyle(foregroundColor)
                .frame(width: size, height: size)
                .contentShape(Circle())
                .background(backgroundFill, in: Circle())
                .overlay(Circle().strokeBorder(borderColor, lineWidth: 0.75))
        }
        .buttonStyle(TactilePressButtonStyle(pressedScale: 0.93))
        .disabled(disabled)
        .pointingHandCursor(!disabled)
        .onHover { hovering in
            withAnimation(.easeOut(duration: 0.12)) {
                isHovered = hovering
            }
        }
        .picavinciTooltip(tooltip, edge: tooltipEdge)
    }

    private var foregroundColor: Color {
        if disabled { return (darkLook ? Color.white : theme.inkTertiary).opacity(0.36) }
        if isDestructive { return isHovered ? theme.crimson : (darkLook ? Color(hex: 0x94A3B8) : theme.inkSecondary) }
        if isActive { return theme.accent }
        return isHovered
            ? (darkLook ? .white : theme.inkPrimary)
            : (darkLook ? Color(hex: 0x94A3B8) : theme.inkSecondary)
    }

    private var backgroundFill: Color {
        if disabled { return .clear }
        if isDestructive && isHovered { return theme.crimson.opacity(0.16) }
        if isActive { return theme.accent.opacity(0.18) }
        if isHovered { return darkLook ? Color.white.opacity(0.11) : theme.hoverFillStrong }
        return .clear
    }

    private var borderColor: Color {
        if disabled { return .clear }
        if isDestructive && isHovered { return theme.crimson.opacity(0.32) }
        if isActive { return theme.accent.opacity(0.38) }
        return .clear
    }
}

struct AtelierSecondaryButton: View {
    let title: String
    var symbol: String? = nil
    let theme: InstrumentTheme
    var isDestructive: Bool = false
    var isActive: Bool = false
    var isBusy: Bool = false
    var disabled: Bool = false
    var fullWidth: Bool = false
    var compact: Bool = false
    var forceDark: Bool = false
    let action: () -> Void

    @State private var isHovered: Bool = false
    private var darkLook: Bool { forceDark || theme.isDark }

    var body: some View {
        let inactive = disabled || isBusy
        Button(action: action) {
            HStack(spacing: 5.5) {
                if isBusy {
                    PicavinciSpinner(
                        size: compact ? 11.5 : 12.5,
                        lineWidth: 1.65,
                        color: foregroundColor
                    )
                } else if let symbol {
                    PicavinciGlyph(name: symbol, size: compact ? 12 : 13, strokeWidth: 1.65)
                }
                Text(title)
                    .font(.system(size: compact ? 11.5 : 12.5, weight: .medium))
                    .lineLimit(1)
                    .fixedSize(horizontal: true, vertical: false)
            }
            .foregroundStyle(foregroundColor)
            .frame(maxWidth: fullWidth ? .infinity : nil)
            .padding(.horizontal, compact ? 11 : 14)
            .frame(height: compact ? 28 : 32)
            .contentShape(Capsule())
            .background(backgroundFill, in: Capsule())
            .overlay(Capsule().strokeBorder(borderColor, lineWidth: 0.8))
            .scaleEffect(isHovered && !inactive ? 1.025 : 1.0)
        }
        .buttonStyle(TactilePressButtonStyle())
        .disabled(inactive)
        .pointingHandCursor(!inactive)
        .onHover { hovering in
            withAnimation(.easeOut(duration: 0.13)) {
                isHovered = hovering
            }
        }
    }

    private var foregroundColor: Color {
        if disabled && !isBusy { return (darkLook ? Color.white : theme.inkTertiary).opacity(0.38) }
        if isDestructive { return theme.crimson }
        if isActive { return theme.effectiveAccent(forceDark: forceDark) }
        return darkLook ? Color(hex: 0xF1F5F9) : theme.inkPrimary
    }

    private var backgroundFill: Color {
        if disabled && !isBusy { return (darkLook ? Color.white : Color.black).opacity(0.05) }
        if isDestructive { return isHovered ? theme.crimson.opacity(0.24) : theme.crimson.opacity(0.10) }
        if isActive { return theme.effectiveAccent(forceDark: forceDark).opacity(isHovered ? 0.24 : 0.16) }
        if darkLook {
            return isHovered ? Color.white.opacity(0.22) : Color.white.opacity(0.09)
        }
        return isHovered ? Color.black.opacity(0.075) : Color.white.opacity(0.86)
    }

    private var borderColor: Color {
        if disabled && !isBusy { return (darkLook ? Color.white : Color.black).opacity(0.06) }
        if isDestructive { return theme.crimson.opacity(isHovered ? 0.56 : 0.34) }
        if isActive { return theme.effectiveAccent(forceDark: forceDark).opacity(isHovered ? 0.60 : 0.42) }
        return darkLook ? Color.white.opacity(isHovered ? 0.38 : 0.14) : (isHovered ? Color.black.opacity(0.22) : theme.hairlineStrong)
    }
}

struct AtelierPrimaryButton: View {
    let title: String
    var symbol: String? = nil
    var shortcutHint: String? = nil
    let theme: InstrumentTheme
    var isBusy: Bool = false
    var disabled: Bool = false
    var fullWidth: Bool = false
    var forceDark: Bool = false
    var height: CGFloat = 34
    let action: () -> Void

    @State private var isHovered: Bool = false

    private var darkLook: Bool { forceDark || theme.isDark }

    private var effectiveFillTop: Color {
        if theme.accentPreference == .platinumSilver {
            return darkLook ? Color(hex: 0xF4F6FA) : Color(hex: 0x252A35)
        }
        return theme.effectiveAccent(forceDark: forceDark)
    }

    private var effectiveFillBottom: Color {
        if theme.accentPreference == .platinumSilver {
            return darkLook ? Color(hex: 0xDCE2EC) : Color(hex: 0x13161D)
        }
        return theme.effectiveAccent(forceDark: forceDark).opacity(0.90)
    }

    private var effectiveForeground: Color {
        theme.effectiveAccentForeground(forceDark: forceDark)
    }

    var body: some View {
        let inactive = disabled || isBusy
        let faded = disabled && !isBusy
        Button(action: action) {
            HStack(spacing: 6) {
                if isBusy {
                    PicavinciSpinner(
                        size: 12.5,
                        lineWidth: 1.8,
                        color: effectiveForeground
                    )
                } else if let symbol {
                    PicavinciGlyph(name: symbol, size: 13, strokeWidth: 1.75)
                }
                Text(title)
                    .font(.system(size: 12.5, weight: .semibold))
                    .lineLimit(1)
                    .fixedSize(horizontal: true, vertical: false)
                if let hint = shortcutHint, !isBusy {
                    Text(hint)
                        .font(.system(size: 10, weight: .medium, design: .monospaced))
                        .opacity(0.64)
                }
            }
            .foregroundStyle(effectiveForeground)
            .frame(maxWidth: fullWidth ? .infinity : nil)
            .padding(.horizontal, 16)
            .frame(height: height)
            .contentShape(Capsule())
            .background(
                Capsule()
                    .fill(
                        LinearGradient(
                            colors: [
                                faded ? effectiveFillTop.opacity(0.40) : (isHovered ? effectiveFillTop.opacity(0.92) : effectiveFillTop),
                                faded ? effectiveFillBottom.opacity(0.40) : (isHovered ? effectiveFillBottom.opacity(0.92) : effectiveFillBottom)
                            ],
                            startPoint: .top,
                            endPoint: .bottom
                        )
                    )
            )
            .overlay(
                Capsule()
                    .strokeBorder(
                        darkLook ? Color.white.opacity(faded ? 0.08 : 0.34) : Color.white.opacity(faded ? 0.06 : 0.16),
                        lineWidth: 0.75
                    )
            )
            .shadow(
                color: faded ? .clear : Color.black.opacity(darkLook ? 0.34 : 0.18),
                radius: isHovered ? 10 : 5,
                y: 2
            )
        }
        .buttonStyle(TactilePressButtonStyle())
        .disabled(inactive)
        .pointingHandCursor(!inactive)
        .onHover { hovering in
            withAnimation(.easeOut(duration: 0.14)) {
                isHovered = hovering
            }
        }
    }
}

// MARK: - Precision Pure-SwiftUI Optical Spinner (Zero macOS NSProgressIndicator Tint Bugs!)

struct PicavinciSpinner: View {
    var size: CGFloat = 14
    var lineWidth: CGFloat = 1.75
    let color: Color

    @Environment(\.isSnapshotRendering) private var isSnapshotRendering

    var body: some View {
        if isSnapshotRendering {
            spinnerRing(angle: .degrees(-45))
        } else {
            TimelineView(.animation(minimumInterval: 1.0 / 60.0)) { timeline in
                let t = timeline.date.timeIntervalSinceReferenceDate
                let deg = (t * 330.0).truncatingRemainder(dividingBy: 360.0)
                spinnerRing(angle: .degrees(deg))
            }
        }
    }

    private func spinnerRing(angle: Angle) -> some View {
        ZStack {
            Circle()
                .stroke(color.opacity(0.20), lineWidth: lineWidth)
            Circle()
                .trim(from: 0.0, to: 0.70)
                .stroke(
                    color,
                    style: StrokeStyle(lineWidth: lineWidth, lineCap: .round)
                )
                .rotationEffect(angle)
        }
        .frame(width: size, height: size)
        .accessibilityHidden(true)
    }
}

// MARK: - Smooth Animated Progress Track Bar

struct ProgressTrackBar: View {
    let fraction: Double
    let tint: Color
    let trackColor: Color
    var height: CGFloat = 5

    var body: some View {
        GeometryReader { geo in
            let clamped = min(max(fraction, 0.0), 1.0)
            ZStack(alignment: .leading) {
                Capsule()
                    .fill(trackColor)
                Capsule()
                    .fill(tint)
                    .frame(width: max(clamped > 0 ? height : 0, geo.size.width * clamped))
                    .animation(.spring(response: 0.34, dampingFraction: 0.86), value: clamped)
            }
        }
        .frame(height: height)
    }
}
