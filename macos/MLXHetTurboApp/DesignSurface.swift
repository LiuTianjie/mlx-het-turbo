import AppKit
import SwiftUI
import UniformTypeIdentifiers

private extension CGRect {
    var midpoint: CGPoint { CGPoint(x: midX, y: midY) }
    func positioned(in viewport: CGPoint, center: CGPoint, scale: CGFloat) -> CGRect {
        CGRect(x: viewport.x + (minX - center.x) * scale, y: viewport.y + (minY - center.y) * scale,
               width: width * scale, height: height * scale)
    }
}

private extension CGPoint {
    func turned(_ degrees: CGFloat, about center: CGPoint = .zero) -> CGPoint {
        guard degrees != 0 else { return self }
        let radians = degrees * .pi / 180
        let dx = x - center.x, dy = y - center.y
        return CGPoint(x: center.x + dx * cos(radians) - dy * sin(radians),
                       y: center.y + dx * sin(radians) + dy * cos(radians))
    }
}

// All drawing uses a flipped context with an upper-left origin. Inverse rotation
// allows hit tests and transforms to use the exact same unrotated local box.
@MainActor
enum FramePainter {
    static func rotated(_ rect: CGRect, by degrees: CGFloat, draw: () -> Void) {
        guard degrees != 0, let cg = NSGraphicsContext.current?.cgContext else { draw(); return }
        cg.saveGState()
        cg.translateBy(x: rect.midX, y: rect.midY)
        cg.rotate(by: degrees * .pi / 180)
        cg.translateBy(x: -rect.midX, y: -rect.midY)
        draw()
        cg.restoreGState()
    }

    static func paint(_ frame: DesignFrame, image: NSImage?, in rect: CGRect,
                      selected: UUID? = nil, offset: CGSize = .zero) -> [UUID: CGRect] {
        NSGraphicsContext.saveGraphicsState()
        defer { NSGraphicsContext.restoreGraphicsState() }
        NSBezierPath(rect: rect).addClip()
        if let image {
            let crop = frame.crop
            let w = rect.width / crop.width, h = rect.height / crop.height
            let original = CGRect(x: rect.minX - crop.minX * w, y: rect.minY - crop.minY * h, width: w, height: h)
            image.draw(in: original, from: .zero, operation: .sourceOver, fraction: 1, respectFlipped: true, hints: nil)
        } else {
            NSColor.white.setFill()
            rect.fill()
        }
        var boxes: [UUID: CGRect] = [:]
        for layer in frame.layers {
            let fontSize = max(0.1, rect.width * layer.size)
            let font = NSFont.systemFont(ofSize: fontSize, weight: layer.bold ? .bold : .regular)
            let descriptor = font.fontDescriptor.withDesign(layer.serif ? .serif : .default) ?? font.fontDescriptor
            let attrs: [NSAttributedString.Key: Any] = [
                .font: NSFont(descriptor: descriptor, size: fontSize) ?? font,
                .foregroundColor: NSColor(Color(hex: layer.color))
            ]
            let str = layer.text as NSString
            let active = selected == layer.id
            let point = CGPoint(x: rect.minX + layer.x * rect.width + (active ? offset.width : 0),
                                y: rect.minY + layer.y * rect.height + (active ? offset.height : 0))
            str.draw(at: point, withAttributes: attrs)
            let box = CGRect(origin: point, size: str.size(withAttributes: attrs)).insetBy(dx: -3, dy: -3)
            boxes[layer.id] = box.intersection(rect)
            if active {
                NSColor.controlAccentColor.setStroke()
                NSBezierPath(rect: box).stroke()
            }
        }
        return boxes
    }

    static func render(_ frames: [DesignFrame], board: DesignBoard, maxPixelSize: CGFloat? = nil) throws -> CGImage {
        let area = frames.reduce(CGRect.null) { $0.union($1.bounds) }
        guard !area.isEmpty else { throw CocoaError(.fileReadUnknown) }
        let density = frames.map { max($0.exportSize.width, $0.exportSize.height) / $0.extent }.max() ?? 1
        let limit = min(16_384, maxPixelSize ?? 16_384)
        let scale = min(density, limit / max(area.width, area.height), sqrt(64_000_000 / area.width / area.height))
        guard scale.isFinite, scale > 0 else { throw CocoaError(.fileWriteUnknown) }
        // A single axis-aligned crop should exactly fill the output, with no
        // translucent fringe. Arbitrary angles need room for fractional corners.
        let aligned = frames.count == 1 && frames[0].rotation.truncatingRemainder(dividingBy: 90) == 0
        let rounding: FloatingPointRoundingRule = aligned ? .toNearestOrAwayFromZero : .up
        let w = max(1, Int((area.width * scale).rounded(rounding)))
        let h = max(1, Int((area.height * scale).rounded(rounding)))
        guard let ctx = CGContext(data: nil, width: w, height: h, bitsPerComponent: 8, bytesPerRow: 0,
                                  space: CGColorSpace(name: CGColorSpace.sRGB)!,
                                  bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue) else {
            throw CocoaError(.fileWriteUnknown)
        }
        ctx.translateBy(x: 0, y: CGFloat(h))
        ctx.scaleBy(x: 1, y: -1)
        ctx.interpolationQuality = .high
        NSGraphicsContext.saveGraphicsState()
        defer { NSGraphicsContext.restoreGraphicsState() }
        NSGraphicsContext.current = NSGraphicsContext(cgContext: ctx, flipped: true)
        let mid = CGPoint(x: CGFloat(w) / 2, y: CGFloat(h) / 2)
        for frame in frames {
            try autoreleasepool {
                var image: NSImage?
                if let asset = frame.asset {
                    if maxPixelSize != nil { image = board.precisePreview(asset) }
                    else { image = NSImage(contentsOf: board.assetURL(asset)) }
                    guard image != nil else { throw CocoaError(.fileReadUnknown) }
                }
                var rect = frame.rect.positioned(in: mid, center: area.midpoint, scale: scale)
                if aligned {
                    let swap = frame.rotation.truncatingRemainder(dividingBy: 180) != 0
                    let width = CGFloat(swap ? h : w), height = CGFloat(swap ? w : h)
                    rect = CGRect(x: mid.x - width / 2, y: mid.y - height / 2, width: width, height: height)
                }
                rotated(rect, by: frame.rotation) { _ = paint(frame, image: image, in: rect) }
            }
        }
        guard let cg = ctx.makeImage() else { throw CocoaError(.fileWriteUnknown) }
        return cg
    }
}

extension DesignBoard {
    func exportPNG(store: EngineStore) {
        let ids = selectionIDs
        let output = frames.filter { ids.contains($0.id) && !$0.isHidden }
        guard let first = output.first else { return }
        let panel = NSSavePanel()
        panel.allowedContentTypes = [.png]
        let composite = project.name.isEmpty ? store.L("合成图", "Composition") : project.name
        panel.nameFieldStringValue = (output.count == 1 ? first.title : composite) + ".png"
        guard panel.runModal() == .OK, let url = panel.url else { return }
        do {
            let cg = try FramePainter.render(output, board: self)
            guard let png = NSBitmapImageRep(cgImage: cg).representation(using: .png, properties: [:]) else {
                throw CocoaError(.fileWriteUnknown)
            }
            try png.write(to: url, options: .atomic)
            store.showNotice(store.L("已导出", "Exported") + " · " + url.lastPathComponent, isError: false)
        } catch {
            store.showNotice(error.localizedDescription, isError: true)
        }
    }
}

// Handle vectors are relative to the center. Opposite edges stay anchored when resizing.
private enum Grip: CaseIterable {
    case nw, north, ne, east, se, south, sw, west, rotate
    var direction: CGPoint {
        switch self {
        case .nw: CGPoint(x: -1, y: -1)
        case .north: CGPoint(x: 0, y: -1)
        case .ne: CGPoint(x: 1, y: -1)
        case .east: CGPoint(x: 1, y: 0)
        case .se: CGPoint(x: 1, y: 1)
        case .south, .rotate: CGPoint(x: 0, y: 1)
        case .sw: CGPoint(x: -1, y: 1)
        case .west: CGPoint(x: -1, y: 0)
        }
    }
    func point(in r: CGRect) -> CGPoint {
        CGPoint(x: r.midX + direction.x * r.width / 2,
                y: r.midY + direction.y * r.height / 2 + (self == .rotate ? 24 : 0))
    }
    func visible(in r: CGRect) -> Bool {
        if self == .rotate { return min(r.width, r.height) >= 18 }
        return (direction.x != 0 || r.width >= 34) && (direction.y != 0 || r.height >= 34)
    }
}

@MainActor
final class CanvasControls: ObservableObject {
    weak var surface: DesignSurface?
    @Published var percent = 100
    @Published var selectionRect: CGRect?
}

struct NativeDesignSurface: NSViewRepresentable {
    @ObservedObject var board: DesignBoard
    let controls: CanvasControls
    let theme: InstrumentTheme
    let language: AppLanguage
    let importFiles: ([URL], CGPoint?) -> Void
    let quickEdit: () -> Void
    let addText: () -> Void
    let addFrame: () -> Void
    let export: () -> Void
    let retouch: () -> Void
    let crop: () -> Void
    let compare: () -> Void
    let pasteImage: () -> Void

    func makeNSView(context: Context) -> DesignSurface {
        let view = DesignSurface(config: self)
        controls.surface = view
        return view
    }

    func updateNSView(_ view: DesignSurface, context: Context) {
        view.update(self)
    }
}

// Camera changes and transient drag offsets stay in AppKit. Commit a single change on mouse-up.
@MainActor
final class DesignSurface: NSView {
    private var config: NativeDesignSurface
    private var board: DesignBoard { config.board }
    private var revision = -1
    private var fittedSize = CGSize.zero
    private var followsWindow = true
    private var boxes: [UUID: [UUID: CGRect]] = [:]
    private var center = CGPoint.zero
    var visibleCenter: CGPoint { center }
    private var scale: CGFloat = 1
    private var spaceDown = false
    private var lastHand = false

    // Typing into the composer and engine polling shouldn't invalidate a whole drawing.
    private struct Drawing: Equatable {
        let frames: [DesignFrame]
        let selection: Set<UUID>
        let layer: UUID?
        let previews: Int
        let dark: Bool
        let language: AppLanguage
    }
    private var drawing: Drawing?
    private var receivingFiles = false {
        didSet { if receivingFiles != oldValue { needsDisplay = true } }
    }
    private var start = CGPoint.zero
    private var delta = CGSize.zero
    private var guideX: CGFloat?
    private var guideY: CGFloat?
    private enum Drag {
        case pan(CGPoint), move(Set<UUID>, copy: Bool), transform(DesignFrame, Grip)
        case text(DesignFrame, DesignText), marquee(Set<UUID>)
    }
    private var drag: Drag? {
        didSet { board.isInteracting = drag != nil }
    }
    private var transformed: DesignFrame?
    private var transformedMembers: [UUID: DesignFrame] = [:]
    private var measurements: [(CGPoint, CGPoint)] = []
    private var isMoving: Bool { drag != nil || transition != nil }
    private var pendingControls = false
    private var selectionBounds: CGRect? {
        guard !isMoving, !board.hand, !spaceDown else { return nil }
        let ids = board.selectionIDs
        guard !ids.isEmpty else { return nil }
        var area = CGRect.null
        for f in board.frames where ids.contains(f.id) && !f.isHidden {
            area = area.union(screen(f.bounds))
        }
        return area.intersects(bounds) ? area : nil
    }

    // Coalesce AppKit camera ticks before crossing back into SwiftUI.
    private func synchronizeControls() {
        guard !pendingControls else { return }
        pendingControls = true
        DispatchQueue.main.async { [weak self] in
            guard let self else { return }
            pendingControls = false
            let target = config.controls
            let percent = Int((scale * 100).rounded())
            if target.percent != percent { target.percent = percent }
            let selection = selectionBounds
            if target.selectionRect != selection { target.selectionRect = selection }
        }
    }
    private var displayLink: CADisplayLink?
    private var transition: (time: CFTimeInterval, from: CGPoint, to: CGPoint, initial: CGFloat, final: CGFloat)?
    override var isFlipped: Bool { true }
    override var acceptsFirstResponder: Bool { true }

    init(config: NativeDesignSurface) {
        self.config = config
        super.init(frame: .zero)
        wantsLayer = true
        registerForDraggedTypes([.fileURL])
    }
    required init?(coder: NSCoder) { nil }

    override func viewWillMove(toWindow newWindow: NSWindow?) {
        if newWindow == nil { stopAnimation(); endDrag() }
        super.viewWillMove(toWindow: newWindow)
    }

    func update(_ config: NativeDesignSurface) {
        let handChanged = lastHand != config.board.hand
        lastHand = config.board.hand
        self.config = config
        if handChanged { window?.invalidateCursorRects(for: self); synchronizeControls() }
        refreshFit()
        let next = Drawing(frames: board.frames, selection: board.selectionIDs,
                           layer: board.layerID, previews: board.previewRevision,
                           dark: config.theme.isDark, language: config.language)
        if drawing != next {
            drawing = next
            synchronizeControls()
            window?.invalidateCursorRects(for: self)
            needsDisplay = true
        }
    }

    override func layout() {
        super.layout()
        refreshFit()
        synchronizeControls()
    }

    private func refreshFit() {
        guard bounds.width > 200, bounds.height > 200 else { return }
        board.viewport = CGSize(width: bounds.width - 156, height: bounds.height - 214)
        let changed = revision != board.fitRevision
        if changed || (followsWindow && fittedSize != bounds.size) {
            if drag != nil { endDrag() }
            let animated = changed && revision != -1
            revision = board.fitRevision
            fittedSize = bounds.size
            fit(animated: animated)
        }
    }

    private var mid: CGPoint { CGPoint(x: bounds.midX + 18, y: bounds.midY + 4) }
    private func screen(_ world: CGRect) -> CGRect {
        world.positioned(in: mid, center: center, scale: scale)
    }

    private func stopAnimation() {
        displayLink?.invalidate()
        displayLink = nil
        transition = nil
    }

    private func camera(_ target: CGPoint, _ zoom: CGFloat, animated: Bool) {
        stopAnimation()
        let final = min(6, max(0.025, zoom))
        if animated && window?.isVisible == true && !NSWorkspace.shared.accessibilityDisplayShouldReduceMotion {
            transition = (CACurrentMediaTime(), center, target, scale, final)
            let link = displayLink(target: self, selector: #selector(tick(_:)))
            self.displayLink = link
            link.add(to: .main, forMode: .common)
        } else {
            center = target
            scale = final
            redraw()
        }
    }

    @objc private func tick(_ link: CADisplayLink) {
        guard let t = transition else { return }
        let elapsed = min(1, max(0, (CACurrentMediaTime() - t.time) / 0.24))
        let p = 1 - pow(1 - elapsed, 3)
        center = CGPoint(x: t.from.x + (t.to.x - t.from.x) * p, y: t.from.y + (t.to.y - t.from.y) * p)
        scale = t.initial + (t.final - t.initial) * p
        redraw()
        if elapsed >= 1 { stopAnimation() }
    }

    private func redraw() {
        needsDisplay = true
        synchronizeControls()
        window?.invalidateCursorRects(for: self)
    }

    func fit(_ frame: DesignFrame? = nil, animated: Bool = true) {
        followsWindow = frame == nil
        let union = frame?.bounds ?? board.frames.reduce(CGRect.null) { $1.isHidden ? $0 : $0.union($1.bounds) }
        guard !union.isNull else { camera(.zero, 1, animated: false); return }
        let zoom = min((bounds.width - 156) / union.width, (bounds.height - 214) / union.height)
        camera(CGPoint(x: union.midX, y: union.midY), min(1.65, zoom), animated: animated)
    }

    func zoom(_ factor: CGFloat, at point: CGPoint? = nil) {
        followsWindow = false
        let next = min(6, max(0.025, scale * factor))
        let anchor = point ?? mid
        let shift = 1 / scale - 1 / next
        camera(CGPoint(x: center.x + (anchor.x - mid.x) * shift, y: center.y + (anchor.y - mid.y) * shift),
               next, animated: point == nil)
    }

    override func magnify(with event: NSEvent) {
        guard drag == nil else { return }
        zoom(1 + event.magnification, at: convert(event.locationInWindow, from: nil))
    }

    override func scrollWheel(with event: NSEvent) {
        guard drag == nil else { return }
        if event.modifierFlags.contains(.command) || !event.hasPreciseScrollingDeltas {
            zoom(exp(event.scrollingDeltaY * (event.hasPreciseScrollingDeltas ? 0.008 : 0.08)),
                 at: convert(event.locationInWindow, from: nil))
        } else {
            stopAnimation()
            followsWindow = false
            center.x -= event.scrollingDeltaX / scale
            center.y -= event.scrollingDeltaY / scale
            redraw()
        }
    }

    override func draw(_ dirtyRect: NSRect) {
        let theme = config.theme
        NSColor(theme.boardDesk).setFill()
        dirtyRect.fill()
        let grid = 22 * pow(2, log2(scale) - floor(log2(scale)))
        let dots = NSBezierPath()
        let x0 = (mid.x - center.x * scale).truncatingRemainder(dividingBy: grid)
        let y0 = (mid.y - center.y * scale).truncatingRemainder(dividingBy: grid)
        for x in stride(from: x0, through: bounds.maxX, by: grid) {
            for y in stride(from: y0, through: bounds.maxY, by: grid) {
                dots.appendOval(in: CGRect(x: x, y: y, width: 1.45, height: 1.45))
            }
        }
        NSColor(theme.boardMuted).withAlphaComponent(theme.isDark ? 0.24 : 0.21).setFill()
        dots.fill()
        boxes.removeAll(keepingCapacity: true)
        let ids = board.selectionIDs
        var overlays: [(DesignFrame, CGRect)] = []
        var occupied: [CGRect] = []
        let frames = board.frames
        let copying: Bool
        if case .move(_, true) = drag, delta != .zero { copying = true } else { copying = false }
        for original in frames where !original.isHidden {
            let active = ids.contains(original.id)
            if copying && active {
                drawFrame(original, active: false, offset: .zero, occupied: &occupied)
                continue
            }
            let frame = transformedMembers[original.id] ?? original
            var offset = CGSize.zero
            switch drag {
            case .move(let group, _) where group.contains(frame.id): offset = delta
            default: break
            }
            drawFrame(frame, active: active, offset: offset, occupied: &occupied)
            if active { overlays.append((frame, screen(frame.rect).offsetBy(dx: offset.width, dy: offset.height))) }
        }
        if copying {
            for frame in frames where ids.contains(frame.id) && !frame.isHidden {
                drawFrame(frame, active: true, offset: delta, occupied: &occupied)
                overlays.append((frame, screen(frame.rect).offsetBy(dx: delta.width, dy: delta.height)))
            }
        }
        let multiple = ids.count > 1
        if multiple, let box = transformed ?? transformBox {
            var rect = screen(box.rect)
            if case .move = drag { rect = rect.offsetBy(dx: delta.width, dy: delta.height) }
            overlays.append((box, rect))
        }
        for (frame, rect) in overlays {
            let member = multiple && ids.contains(frame.id)
            FramePainter.rotated(rect, by: frame.rotation) {
                let ink = frame.isLocked ? NSColor.secondaryLabelColor : NSColor.controlAccentColor
                (member ? ink.withAlphaComponent(0.62) : ink).setStroke()
                let outline = NSBezierPath(rect: rect.insetBy(dx: -0.75, dy: -0.75))
                outline.lineWidth = member ? 1 : 1.5
                outline.stroke()
                guard !member, !frame.isLocked, board.layerID == nil else { return }
                for grip in grips where grip.visible(in: rect) {
                    let p = grip.point(in: rect)
                    let rotation = grip == .rotate
                    if rotation {
                        NSBezierPath.strokeLine(from: Grip.south.point(in: rect), to: p)
                    }
                    let d: CGFloat = rotation ? 4.5 : 3.5
                    let box = CGRect(x: p.x - d, y: p.y - d, width: 2 * d, height: 2 * d)
                    let handle = rotation ? NSBezierPath(ovalIn: box) : NSBezierPath(roundedRect: box, xRadius: 1, yRadius: 1)
                    NSColor.white.setFill()
                    handle.fill()
                    handle.lineWidth = 1.25
                    handle.stroke()
                }
            }
        }
        if let transformed {
            let size = transformed.rect.size
            let text: String
            if case .transform(_, .rotate) = drag {
                text = String(format: "%.1f°", transformed.rotation)
            } else {
                text = "\(Int(size.width.rounded())) × \(Int(size.height.rounded()))"
            }
            let area = screen(transformed.bounds)
            badge(text, at: CGPoint(x: area.midX, y: area.minY - 36))
        }
        NSColor.controlAccentColor.setStroke()
        if let guideX { NSBezierPath.strokeLine(from: CGPoint(x: guideX, y: 0), to: CGPoint(x: guideX, y: bounds.height)) }
        if let guideY { NSBezierPath.strokeLine(from: CGPoint(x: 0, y: guideY), to: CGPoint(x: bounds.width, y: guideY)) }
        for (a, b) in measurements {
            NSColor.systemPink.setStroke()
            NSBezierPath.strokeLine(from: a, to: b)
            let distance = hypot(a.x - b.x, a.y - b.y) / scale
            let center = CGPoint(x: (a.x + b.x) / 2, y: (a.y + b.y) / 2)
            badge(String(format: "%.0f", distance), at: center, color: .systemPink)
        }
        if case .marquee = drag {
            NSColor.controlAccentColor.withAlphaComponent(0.10).setFill()
            marquee.fill()
            NSBezierPath(rect: marquee).stroke()
        }
        if receivingFiles {
            let target = NSBezierPath(roundedRect: bounds.insetBy(dx: 7, dy: 7), xRadius: 18, yRadius: 18)
            NSColor.controlAccentColor.withAlphaComponent(0.05).setFill()
            target.fill()
            NSColor.controlAccentColor.withAlphaComponent(0.65).setStroke()
            target.lineWidth = 1.5
            target.stroke()
        }
    }

    private var marquee: CGRect {
        CGRect(x: start.x, y: start.y, width: delta.width, height: delta.height).standardized
    }

    private func badge(_ string: String, at p: CGPoint, color: NSColor = .controlAccentColor) {
        let attrs: [NSAttributedString.Key: Any] = [
            .foregroundColor: NSColor.white,
            .font: NSFont.monospacedDigitSystemFont(ofSize: 11, weight: .medium)
        ]
        let label = string as NSString
        let size = label.size(withAttributes: attrs)
        let r = CGRect(x: max(8, min(bounds.width - size.width - 8, p.x - size.width / 2)),
                       y: max(8, min(bounds.height - size.height - 8, p.y - size.height / 2)),
                       width: size.width, height: size.height)
        color.setFill()
        NSBezierPath(roundedRect: r.insetBy(dx: -5, dy: -3), xRadius: 5, yRadius: 5).fill()
        label.draw(at: r.origin, withAttributes: attrs)
    }

    private func drawFrame(_ frame: DesignFrame, active: Bool, offset: CGSize, occupied: inout [CGRect]) {
        let area = screen(frame.bounds).offsetBy(dx: offset.width, dy: offset.height)
        guard bounds.intersects(area.insetBy(dx: -12, dy: -30)) else { return }
        let rect = screen(frame.rect).offsetBy(dx: offset.width, dy: offset.height)
        let pixels = max(rect.width / frame.crop.width, rect.height / frame.crop.height) * (window?.backingScaleFactor ?? 2)
        let limit: CGFloat = scale < 0.35 && board.frames.count > 64 ? 160 : 1280
        let image = frame.asset.flatMap { board.preview($0, pixels: min(limit, pixels)) }
        var textOffset = CGSize.zero
        if case .text(let f, _) = drag, f.id == frame.id { textOffset = delta }
        FramePainter.rotated(rect, by: frame.rotation) {
            boxes[frame.id] = FramePainter.paint(frame, image: image, in: rect,
                selected: active ? board.layerID : nil, offset: textOffset)
        }
        let label = CGRect(x: area.minX, y: area.minY - 21, width: area.width, height: 17)
        if area.width > 60 && scale >= 0.425 && !occupied.contains(where: { $0.intersects(label) }) {
            let style = NSMutableParagraphStyle()
            style.lineBreakMode = .byTruncatingTail
            let l = config.language
            var title = frame.asset.map { board.missingAssets.contains($0) } == true ? l.tr("素材丢失", "Missing asset") : frame.title
            if frame.isLocked { title = l.tr("已锁定", "Locked") + "  ·  " + title }
            let theme = config.theme
            (title as NSString).draw(in: label,
                withAttributes: [.font: NSFont.systemFont(ofSize: 11, weight: .medium),
                                 .foregroundColor: NSColor(active ? theme.boardInk : theme.boardMuted),
                                 .paragraphStyle: style])
        }
        occupied.append(area)
    }

    private var editableFrame: DesignFrame? {
        guard board.additional.isEmpty, let f = board.selected, !f.isHidden, !f.isLocked else { return nil }
        return f
    }

    // Group handles operate on a temporary bounding box. A shared rotation and
    // uniform scale preserve relative geometry even for mixed-angle selections.
    private var grips: [Grip] {
        board.additional.isEmpty ? Grip.allCases : [.nw, .ne, .se, .sw, .rotate]
    }

    private var transformBox: DesignFrame? {
        if board.additional.isEmpty { return editableFrame }
        let ids = board.selectionIDs
        var bounds = CGRect.null
        for frame in board.frames where ids.contains(frame.id) {
            guard !frame.isHidden, !frame.isLocked else { return nil }
            bounds = bounds.union(frame.bounds)
        }
        guard !bounds.isEmpty else { return nil }
        var box = DesignFrame(title: "", width: 1, height: 1, origin: bounds.origin,
                              extent: max(bounds.width, bounds.height))
        box.aspect = bounds.width / bounds.height
        return box
    }

    private func hit(_ p: CGPoint, locked: Bool = false) -> DesignFrame? {
        board.frames.last { frame in
            guard !frame.isHidden, locked || !frame.isLocked else { return false }
            let r = screen(frame.rect)
            return r.contains(p.turned(-frame.rotation, about: r.midpoint))
        }
    }

    override func resetCursorRects() {
        if board.hand || spaceDown { addCursorRect(bounds, cursor: .openHand); return }
        guard !isMoving, board.layerID == nil, let frame = transformBox else { return }
        let r = screen(frame.rect)
        for grip in grips where grip.visible(in: r) {
            let p = grip.point(in: r).turned(frame.rotation, about: r.midpoint)
            let box = CGRect(x: p.x - 8, y: p.y - 8, width: 16, height: 16)
            let direction = grip.direction.turned(frame.rotation)
            let cursor: NSCursor
            if grip == .rotate { cursor = .openHand }
            else if abs(direction.x) < 0.35 { cursor = .resizeUpDown }
            else if abs(direction.y) < 0.35 { cursor = .resizeLeftRight }
            else { cursor = .crosshair }
            if box.intersects(bounds) { addCursorRect(box.intersection(bounds), cursor: cursor) }
        }
    }

    override func mouseDown(with event: NSEvent) {
        guard !board.readOnly else { return }
        window?.makeFirstResponder(self)
        stopAnimation()
        start = convert(event.locationInWindow, from: nil)
        defer { synchronizeControls(); needsDisplay = true }
        if board.hand || spaceDown {
            drag = .pan(center)
            NSCursor.closedHand.set()
            return
        }
        let shift = event.modifierFlags.contains(.shift)
        if let frame = transformBox, board.layerID == nil {
            let r = screen(frame.rect)
            let local = start.turned(-frame.rotation, about: r.midpoint)
            if let grip = grips.first(where: {
                let p = $0.point(in: r)
                return $0.visible(in: r) && abs(local.x - p.x) <= 8 && abs(local.y - p.y) <= 8
            }) {
                drag = .transform(frame, grip)
                return
            }
        }
        guard let frame = hit(start) else {
            if !shift { board.select(nil) }
            drag = .marquee(board.selectionIDs)
            return
        }
        let ids = board.idsInGroup(frame.id)
        if shift {
            board.selectMany(board.selectionIDs.isSuperset(of: ids) ?
                board.selectionIDs.subtracting(ids) : board.selectionIDs.union(ids))
            return
        }
        let copy = event.modifierFlags.contains(.option)
        let local = start.turned(-frame.rotation, about: screen(frame.rect).midpoint)
        if !copy, (ids.count == 1 || event.clickCount == 2),
           let text = frame.layers.last(where: { boxes[frame.id]?[$0.id]?.contains(local) == true }) {
            board.select(frame.id, layer: text.id)
            drag = .text(frame, text)
        } else {
            if !board.selectionIDs.isSuperset(of: ids) || board.layerID != nil {
                board.selectMany(ids)
            }
            if event.clickCount == 2 { fit(frame); return }
            drag = .move(board.selectionIDs, copy: copy)
        }
    }

    private func transform(_ frame: DesignFrame, grip: Grip, point: CGPoint, shift: Bool) -> DesignFrame {
        var next = frame
        let rect = screen(frame.rect)
        if grip == .rotate {
            let initial = atan2(start.y - rect.midY, start.x - rect.midX)
            let final = atan2(point.y - rect.midY, point.x - rect.midX)
            var angle = frame.rotation + (final - initial) * 180 / .pi
            if shift { angle = (angle / 15).rounded() * 15 }
            else if abs(angle - (angle / 90).rounded() * 90) < 2 { angle = (angle / 90).rounded() * 90 }
            next.rotation = angle - 360 * (angle / 360).rounded()
            return next
        }
        let d = grip.direction
        let local = CGPoint(x: delta.width / scale, y: delta.height / scale).turned(-frame.rotation)
        let w = frame.rect.width, h = frame.rect.height
        let dw = d.x * local.x, dh = d.y * local.y
        let width: CGFloat, height: CGFloat
        let multiple = !board.additional.isEmpty
        if multiple || (d.x != 0 && d.y != 0) != shift {
            let weight = d.x * d.x * w * w + d.y * d.y * h * h
            var lower = 24 / frame.extent, upper = 3200 / frame.extent
            if multiple {
                let ids = board.selectionIDs
                upper = .greatestFiniteMagnitude
                for f in board.frames where ids.contains(f.id) {
                    lower = max(lower, 24 / f.extent)
                    upper = min(upper, 3200 / f.extent)
                }
            }
            let factor = min(max(1, upper), max(min(1, lower), 1 + (dw * w + dh * h) / weight))
            width = w * factor
            height = h * factor
        } else {
            width = min(3200, max(min(12, w), w + dw))
            height = min(3200, max(min(12, h), h + dh))
        }
        next.extent = max(width, height)
        next.aspect = width / height
        let shift = CGPoint(x: d.x * (width - w) / 2, y: d.y * (height - h) / 2).turned(frame.rotation)
        next.origin = CGPoint(x: frame.rect.midX + shift.x - width / 2,
                              y: frame.rect.midY + shift.y - height / 2)
        return next
    }

    private func previewTransform(_ basis: DesignFrame, to next: DesignFrame) {
        transformed = next
        if board.additional.isEmpty { transformedMembers = [basis.id: next]; return }
        let ids = board.selectionIDs
        let ratio = next.extent / basis.extent
        let pivot = basis.rect.midpoint
        transformedMembers.removeAll(keepingCapacity: true)
        for var member in board.frames where ids.contains(member.id) {
            let center = member.rect.midpoint.turned(next.rotation, about: pivot)
            member.extent *= ratio
            member.rotation += next.rotation
            member.origin = CGPoint(x: next.rect.midX + (center.x - pivot.x) * ratio - member.rect.width / 2,
                                    y: next.rect.midY + (center.y - pivot.y) * ratio - member.rect.height / 2)
            transformedMembers[member.id] = member
        }
    }

    override func mouseDragged(with event: NSEvent) {
        let point = convert(event.locationInWindow, from: nil)
        delta = CGSize(width: point.x - start.x, height: point.y - start.y)
        guideX = nil
        guideY = nil
        measurements.removeAll(keepingCapacity: true)
        let shift = event.modifierFlags.contains(.shift)
        switch drag {
        case .pan(let initial):
            followsWindow = false
            center = CGPoint(x: initial.x - delta.width / scale, y: initial.y - delta.height / scale)
        case .move(let ids, let copy):
            if !copy && event.modifierFlags.contains(.option) { drag = .move(ids, copy: true) }
            if shift {
                if abs(delta.width) > abs(delta.height) { delta.height = 0 } else { delta.width = 0 }
            }
            if !event.modifierFlags.contains(.command) { snap(ids, constrain: shift) }
        case .transform(let f, let grip):
            previewTransform(f, to: transform(f, grip: grip, point: point, shift: shift))
        case .text(let frame, let layer):
            let r = screen(frame.rect)
            let local = CGPoint(x: delta.width, y: delta.height).turned(-frame.rotation)
            delta.width = min((0.98 - layer.x) * r.width, max(-layer.x * r.width, local.x))
            delta.height = min((0.98 - layer.y) * r.height, max(-layer.y * r.height, local.y))
        default: break
        }
        needsDisplay = true
    }

    private func snap(_ ids: Set<UUID>, constrain: Bool) {
        let area = board.frames.reduce(CGRect.null) { ids.contains($1.id) ? $0.union(screen($1.bounds)) : $0 }
        let moving = area.offsetBy(dx: delta.width, dy: delta.height)
        var dx: CGFloat = 5, dy: CGFloat = 5
        var left: CGFloat?, right: CGFloat?, top: CGFloat?, bottom: CGFloat?
        for other in board.frames where !other.isHidden && !ids.contains(other.id) {
            let r = screen(other.bounds)
            guard r.intersects(bounds) else { continue }
            if !constrain || delta.width != 0 {
                for x in [r.minX, r.midX, r.maxX] {
                    for value in [moving.minX, moving.midX, moving.maxX] where abs(x - value) < abs(dx) {
                        dx = x - value
                        guideX = x
                    }
                }
            }
            if !constrain || delta.height != 0 {
                for y in [r.minY, r.midY, r.maxY] {
                    for value in [moving.minY, moving.midY, moving.maxY] where abs(y - value) < abs(dy) {
                        dy = y - value
                        guideY = y
                    }
                }
            }
            if r.minY <= moving.midY && r.maxY >= moving.midY {
                if r.maxX < moving.minX { left = max(left ?? r.maxX, r.maxX) }
                if r.minX > moving.maxX { right = min(right ?? r.minX, r.minX) }
            }
            if r.minX <= moving.midX && r.maxX >= moving.midX {
                if r.maxY < moving.minY { top = max(top ?? r.maxY, r.maxY) }
                if r.minY > moving.maxY { bottom = min(bottom ?? r.minY, r.minY) }
            }
        }
        if guideX != nil { delta.width += dx }
        else if let left, let right, !constrain || delta.width != 0 {
            let offset = (left + right) / 2 - moving.midX
            if abs(offset) < 5 { delta.width += offset }
        }
        if guideY != nil { delta.height += dy }
        else if let top, let bottom, !constrain || delta.height != 0 {
            let offset = (top + bottom) / 2 - moving.midY
            if abs(offset) < 5 { delta.height += offset }
        }
        let r = area.offsetBy(dx: delta.width, dy: delta.height)
        if let left, r.minX - left > 2 {
            measurements.append((CGPoint(x: left, y: r.midY), CGPoint(x: r.minX, y: r.midY)))
        }
        if let right, right - r.maxX > 2 {
            measurements.append((CGPoint(x: r.maxX, y: r.midY), CGPoint(x: right, y: r.midY)))
        }
        if let top, r.minY - top > 2 {
            measurements.append((CGPoint(x: r.midX, y: top), CGPoint(x: r.midX, y: r.minY)))
        }
        if let bottom, bottom - r.maxY > 2 {
            measurements.append((CGPoint(x: r.midX, y: r.maxY), CGPoint(x: r.midX, y: bottom)))
        }
    }

    private func intersectsMarquee(_ f: DesignFrame) -> Bool {
        // Separating axes of a rotated frame and a screen-aligned marquee.
        guard screen(f.bounds).intersects(marquee) else { return false }
        let r = screen(f.rect)
        let p = marquee.midpoint.turned(-f.rotation, about: r.midpoint)
        let angle = f.rotation * .pi / 180
        let c = abs(cos(angle)), s = abs(sin(angle))
        return abs(p.x - r.midX) * 2 < r.width + c * marquee.width + s * marquee.height &&
               abs(p.y - r.midY) * 2 < r.height + s * marquee.width + c * marquee.height
    }

    override func mouseUp(with event: NSEvent) {
        defer { endDrag() }
        guard delta != .zero else { return }
        switch drag {
        case .move(let ids, let copy):
            guard ids == board.selectionIDs else { return }
            let offset = CGSize(width: delta.width / scale, height: delta.height / scale)
            if copy { board.duplicate(by: offset) }
            else { board.move(ids, by: offset) }
        case .transform:
            board.transformSelection(transformedMembers)
        case .text(let frame, let text):
            let r = screen(frame.rect)
            board.editText(text.id) {
                $0.x += delta.width / r.width
                $0.y += delta.height / r.height
            }
        case .marquee(let ids):
            var next = ids
            for f in board.frames where !f.isLocked && !f.isHidden && !next.contains(f.id) && intersectsMarquee(f) {
                next.insert(f.id)
            }
            board.selectMany(board.expandedSelection(next))
        default: break
        }
    }

    private func endDrag() {
        drag = nil
        delta = .zero
        transformed = nil
        transformedMembers.removeAll(keepingCapacity: true)
        guideX = nil
        guideY = nil
        measurements.removeAll(keepingCapacity: true)
        redraw()
    }
    override func performKeyEquivalent(with event: NSEvent) -> Bool {
        if window?.firstResponder === self, event.modifierFlags.contains(.command),
           !event.modifierFlags.contains(.control), !event.modifierFlags.contains(.option),
           !board.readOnly, drag == nil {
            let shift = event.modifierFlags.contains(.shift)
            switch event.charactersIgnoringModifiers?.lowercased() {
            case "z": board.undo(redo: shift)
            case "d" where !shift: board.duplicate()
            case "g": if shift { board.ungroupSelection() } else { board.groupSelection() }
            case "a" where !shift:
                board.selectMany(Set(board.frames.lazy.filter { !$0.isLocked && !$0.isHidden }.map(\.id)))
            case "v" where !shift: config.pasteImage()
            case "0": fit()
            case "=", "+": zoom(1.25)
            case "-": zoom(0.8)
            case "[", "{": board.reorder(shift ? .back : .backward)
            case "]", "}": board.reorder(shift ? .front : .forward)
            default: return super.performKeyEquivalent(with: event)
            }
            return true
        }
        return super.performKeyEquivalent(with: event)
    }

    override func keyDown(with event: NSEvent) {
        guard !board.readOnly else { return }
        let cmd = event.modifierFlags.contains(.command)
        if event.keyCode == 53 {
            if drag != nil { endDrag() }
            else if board.layerID != nil { board.layerID = nil }
            else { board.hand = false; board.select(nil) }
            return
        }
        guard drag == nil else { return }
        if !cmd, (123...126).contains(event.keyCode), board.selection != nil {
            let step: CGFloat = event.modifierFlags.contains(.shift) ? 10 : 1
            let dx: CGFloat = event.keyCode == 123 ? -step : (event.keyCode == 124 ? step : 0)
            let dy: CGFloat = event.keyCode == 126 ? -step : (event.keyCode == 125 ? step : 0)
            if let f = editableFrame, let layer = board.layerID {
                let v = CGPoint(x: dx, y: dy).turned(-f.rotation)
                board.editText(layer, group: "nudge") {
                    $0.x = min(0.98, max(0, $0.x + v.x / f.rect.width))
                    $0.y = min(0.98, max(0, $0.y + v.y / f.rect.height))
                }
            } else {
                board.move(board.selectionIDs, by: CGSize(width: dx, height: dy), group: "nudge")
            }
            return
        }
        switch event.charactersIgnoringModifiers?.lowercased() {
        case " " where !cmd:
            spaceDown = true
            synchronizeControls()
            window?.invalidateCursorRects(for: self)
        case "v" where !cmd: board.hand = false
        case "h" where !cmd: board.hand = true
        case "t" where !cmd: config.addText()
        case "f" where !cmd: config.addFrame()
        case "\t" where editableFrame?.asset != nil: config.quickEdit()
        case "\u{7f}", "\u{f728}": board.remove()
        default: super.keyDown(with: event)
        }
    }

    override func keyUp(with event: NSEvent) {
        if event.keyCode == 49 {
            spaceDown = false
            synchronizeControls()
            window?.invalidateCursorRects(for: self)
        } else { super.keyUp(with: event) }
    }

    override func resignFirstResponder() -> Bool {
        spaceDown = false
        endDrag()
        return super.resignFirstResponder()
    }

    private enum Action: Int {
        case edit, retouch, crop, compare, text, duplicate, export, remove, group, ungroup
        case front, forward, backward, back, lock, hide, paste, blank, fit
    }

    override func menu(for event: NSEvent) -> NSMenu? {
        guard !board.readOnly else { return nil }
        window?.makeFirstResponder(self)
        let p = convert(event.locationInWindow, from: nil)
        let menu = NSMenu()
        let l = config.language
        func add(_ zh: String, _ en: String, _ action: Action, key: String = "", shift: Bool = false) {
            let item = menu.addItem(withTitle: l.tr(zh, en), action: #selector(performAction(_:)), keyEquivalent: key)
            item.keyEquivalentModifierMask = shift ? [.command, .shift] : [.command]
            item.tag = action.rawValue
            item.target = self
        }
        guard let frame = hit(p, locked: true) else {
            add("新建画板", "New Frame", .blank)
            add("粘贴图片", "Paste Image", .paste, key: "v")
            add("适应全部画板", "Fit All", .fit, key: "0")
            return menu
        }
        if frame.isLocked { board.select(frame.id) }
        else if !board.selectionIDs.contains(frame.id) || board.layerID != nil {
            board.selectMany(board.idsInGroup(frame.id))
        }
        let ids = board.selectionIDs
        let frames = board.frames.filter { ids.contains($0.id) }
        if frame.isLocked {
            add("解锁", "Unlock", .lock)
            add("导出 PNG…", "Export PNG…", .export)
            return menu
        }
        if ids.count == 1 {
            if frame.asset != nil {
                add("快速改图", "Quick Edit", .edit)
                add("局部修改…", "Retouch…", .retouch)
                add("裁剪…", "Crop…", .crop)
                if board.frames.contains(where: { $0.id == frame.sourceID && $0.asset != nil }) {
                    add("与原图对比…", "Compare with Original…", .compare)
                }
            }
            add("添加文字", "Add Text", .text)
            menu.addItem(.separator())
        } else if frames.count == 2 && frames.allSatisfy({ $0.asset != nil }) {
            add("对比两张图片…", "Compare Images…", .compare)
        }
        add("复制画板", "Duplicate", .duplicate, key: "d")
        if ids.count > 1 { add("编组", "Group", .group, key: "g") }
        if frames.contains(where: { $0.groupID != nil }) { add("取消编组", "Ungroup", .ungroup, key: "g", shift: true) }
        menu.addItem(.separator())
        add("置于顶层", "Bring to Front", .front, key: "]", shift: true)
        add("上移一层", "Bring Forward", .forward, key: "]")
        add("下移一层", "Send Backward", .backward, key: "[")
        add("置于底层", "Send to Back", .back, key: "[", shift: true)
        menu.addItem(.separator())
        add("锁定", "Lock", .lock)
        add("隐藏", "Hide", .hide)
        if ids.count > 1 { add("合并导出 PNG…", "Export Composition…", .export) }
        else { add("导出 PNG…", "Export PNG…", .export) }
        menu.addItem(.separator())
        add("从画布移除", "Remove from Canvas", .remove)
        return menu
    }

    @objc private func performAction(_ sender: NSMenuItem) {
        guard let action = Action(rawValue: sender.tag) else { return }
        switch action {
        case .edit: config.quickEdit()
        case .retouch: config.retouch()
        case .crop: config.crop()
        case .compare: config.compare()
        case .text: config.addText()
        case .duplicate: board.duplicate()
        case .export: config.export()
        case .remove: board.remove()
        case .group: board.groupSelection()
        case .ungroup: board.ungroupSelection()
        case .front: board.reorder(.front)
        case .forward: board.reorder(.forward)
        case .backward: board.reorder(.backward)
        case .back: board.reorder(.back)
        case .lock: board.setLocked(board.selected?.isLocked != true, ids: board.selectionIDs)
        case .hide: board.setHidden(true, ids: board.selectionIDs)
        case .paste: config.pasteImage()
        case .blank: config.addFrame()
        case .fit: fit()
        }
    }

    override func draggingEntered(_ sender: NSDraggingInfo) -> NSDragOperation {
        let options: [NSPasteboard.ReadingOptionKey: Any] = [
            .urlReadingFileURLsOnly: true,
            .urlReadingContentsConformToTypes: [UTType.image.identifier]
        ]
        receivingFiles = !board.readOnly && sender.draggingPasteboard.canReadObject(forClasses: [NSURL.self], options: options)
        return receivingFiles ? .copy : []
    }

    override func draggingExited(_ sender: NSDraggingInfo?) { receivingFiles = false }
    override func draggingEnded(_ sender: NSDraggingInfo) { receivingFiles = false }

    override func performDragOperation(_ sender: NSDraggingInfo) -> Bool {
        receivingFiles = false
        guard let urls = sender.draggingPasteboard.readObjects(forClasses: [NSURL.self],
                options: [.urlReadingFileURLsOnly: true]) as? [URL], !urls.isEmpty else { return false }
        let p = convert(sender.draggingLocation, from: nil)
        let world = CGPoint(x: center.x + (p.x - mid.x) / scale, y: center.y + (p.y - mid.y) / scale)
        config.importFiles(urls, world)
        return true
    }
}
