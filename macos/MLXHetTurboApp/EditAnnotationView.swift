import AppKit
import CoreImage
import SwiftUI
import UniformTypeIdentifiers

// MARK: - Cached Luminous Optical Mask Renderer (Eliminates 60Hz MainActor Pixel Loops!)

@MainActor
private enum LuminousMaskOverlayCache {
    struct Key: Hashable {
        let revision: Int
        let width: Int
        let height: Int
        let isDark: Bool
        let accent: AccentThemePreference
        let feather: Int
    }

    private static var lastKey: Key?
    private static var lastImage: CGImage?
    private static let ciContext = CIContext(options: [.useSoftwareRenderer: false])

    static func overlayImage(
        store: EngineStore,
        width: Int,
        height: Int,
        theme: InstrumentTheme
    ) -> CGImage? {
        let key = Key(
            revision: store.maskRevision,
            width: width,
            height: height,
            isDark: theme.isDark,
            accent: theme.accentPreference,
            feather: store.editMaskFeather
        )
        if key == lastKey, let cached = lastImage {
            return cached
        }
        guard let rawMask = store.renderCompositeMaskCGImage(width: width, height: height) else {
            lastKey = nil
            lastImage = nil
            return nil
        }

        // Apply optional smooth CoreImage Gaussian feathering for luminous optical halo
        let featheredMask: CGImage = {
            let radius = max(1.0, Double(store.editMaskFeather) * 0.45)
            let ciInput = CIImage(cgImage: rawMask)
            let clamped = ciInput.clampedToExtent()
            guard let blur = CIFilter(name: "CIGaussianBlur") else { return rawMask }
            blur.setValue(clamped, forKey: kCIInputImageKey)
            blur.setValue(radius, forKey: kCIInputRadiusKey)
            guard let output = blur.outputImage?.cropped(to: ciInput.extent),
                  let cg = ciContext.createCGImage(output, from: ciInput.extent) else {
                return rawMask
            }
            return cg
        }()

        let rendered = makeLuminousOpticalOverlay(
            from: featheredMask,
            rawMask: rawMask,
            rgb: theme.accentRGB
        )
        lastKey = key
        lastImage = rendered
        return rendered
    }

    private static func makeLuminousOpticalOverlay(
        from softMask: CGImage,
        rawMask: CGImage,
        rgb: (r: Double, g: Double, b: Double)
    ) -> CGImage? {
        let w = softMask.width
        let h = softMask.height
        guard w > 0, h > 0 else { return nil }
        let graySpace = CGColorSpaceCreateDeviceGray()
        var softBytes = [UInt8](repeating: 0, count: w * h)
        var rawBytes = [UInt8](repeating: 0, count: w * h)

        guard let sCtx = CGContext(
            data: &softBytes,
            width: w, height: h,
            bitsPerComponent: 8, bytesPerRow: w,
            space: graySpace,
            bitmapInfo: CGImageAlphaInfo.none.rawValue
        ),
        let rCtx = CGContext(
            data: &rawBytes,
            width: w, height: h,
            bitsPerComponent: 8, bytesPerRow: w,
            space: graySpace,
            bitmapInfo: CGImageAlphaInfo.none.rawValue
        ) else { return nil }

        sCtx.draw(softMask, in: CGRect(x: 0, y: 0, width: w, height: h))
        rCtx.draw(rawMask, in: CGRect(x: 0, y: 0, width: w, height: h))

        var rgba = [UInt8](repeating: 0, count: w * h * 4)
        let interiorAlpha: Double = 0.28

        for y in 0..<h {
            let rowOff = y * w
            for x in 0..<w {
                let i = rowOff + x
                let softV = softBytes[i]
                let rawV = rawBytes[i]
                if softV <= 2 && rawV <= 2 { continue }

                // Detect crisp luminous boundary halo around selection contour
                var isEdge = false
                if rawV > 120 {
                    let left = x > 0 ? rawBytes[i - 1] : 0
                    let right = x + 1 < w ? rawBytes[i + 1] : 0
                    let up = y > 0 ? rawBytes[i - w] : 0
                    let down = y + 1 < h ? rawBytes[i + w] : 0
                    if left < 120 || right < 120 || up < 120 || down < 120 {
                        isEdge = true
                    }
                }

                let base = i * 4
                if isEdge {
                    // Crisp luminous optical white-tinted contour rim
                    let edgeA: Double = 0.84
                    let er = min(255.0, rgb.r * 0.45 + 255.0 * 0.55)
                    let eg = min(255.0, rgb.g * 0.45 + 255.0 * 0.55)
                    let eb = min(255.0, rgb.b * 0.45 + 255.0 * 0.55)
                    rgba[base] = UInt8(min(255, Int(er * edgeA)))
                    rgba[base + 1] = UInt8(min(255, Int(eg * edgeA)))
                    rgba[base + 2] = UInt8(min(255, Int(eb * edgeA)))
                    rgba[base + 3] = UInt8(min(255, Int(edgeA * 255.0)))
                } else {
                    let a = (Double(softV) / 255.0) * interiorAlpha
                    rgba[base] = UInt8(min(255, Int(rgb.r * a)))
                    rgba[base + 1] = UInt8(min(255, Int(rgb.g * a)))
                    rgba[base + 2] = UInt8(min(255, Int(rgb.b * a)))
                    rgba[base + 3] = UInt8(min(255, Int(a * 255.0)))
                }
            }
        }

        let rgbSpace = CGColorSpaceCreateDeviceRGB()
        guard let outCtx = CGContext(
            data: &rgba,
            width: w, height: h,
            bitsPerComponent: 8, bytesPerRow: w * 4,
            space: rgbSpace,
            bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
        ) else { return nil }
        return outCtx.makeImage()
    }
}

// MARK: - Interactive Darkroom Annotation Canvas (Zero-Lag Cached Luminous Retouch)

struct AtelierAnnotationCanvasView: View {
    @ObservedObject var store: EngineStore
    let sourceImage: NSImage
    let displayWidth: CGFloat
    let displayHeight: CGFloat
    let theme: InstrumentTheme

    @Environment(\.isSnapshotRendering) private var isSnapshotRendering
    @State private var activeStrokePoints: [NormalizedPoint] = []
    @State private var activeBoxStart: NormalizedPoint?
    @State private var activeBoxCurrent: NormalizedPoint?
    @State private var hoverPoint: CGPoint?
    @State private var isDropTargeted: Bool = false

    private var brushDiameterFraction: Double {
        store.brushDiameterPx / 768.0
    }

    private var scaledBrushDiameter: CGFloat {
        max(6.0, CGFloat(brushDiameterFraction) * max(displayWidth, displayHeight))
    }

    var body: some View {
        let maskW = max(256, min(768, Int(displayWidth * 1.25)))
        let maskH = max(256, min(768, Int(displayHeight * 1.25)))
        let cachedOverlay: CGImage? = (store.hasActiveMask && store.isMaskVisible)
            ? LuminousMaskOverlayCache.overlayImage(store: store, width: maskW, height: maskH, theme: theme)
            : nil

        ZStack {
            Image(nsImage: sourceImage)
                .resizable()
                .interpolation(.high)
                .aspectRatio(contentMode: .fit)
                .frame(width: displayWidth, height: displayHeight)

            // Cached Feathered Luminous Optical Selection Mask (Zero CPU Lag on Hover!)
            if let cachedOverlay {
                Image(decorative: cachedOverlay, scale: 1.0, orientation: .up)
                    .resizable()
                    .interpolation(.medium)
                    .frame(width: displayWidth, height: displayHeight)
                    .allowsHitTesting(false)
                    .transition(.opacity)
            }

            // Live stroke / box preview while dragging
            if !activeStrokePoints.isEmpty || (activeBoxStart != nil && activeBoxCurrent != nil) {
                liveDragOverlay
                    .frame(width: displayWidth, height: displayHeight)
                    .allowsHitTesting(false)
            }

            // Live precision optical reticle following pointer
            if let pt = hoverPoint, !isSnapshotRendering, !store.isBusyGenerating {
                hoverReticle(at: pt)
                    .frame(width: displayWidth, height: displayHeight)
                    .allowsHitTesting(false)
            }

            // Scanning glass capsule while AI Auto-Mask runs (Theme-Consistent High Contrast Spinner!)
            if store.isRunningAutoMask {
                ZStack {
                    (theme.isDark ? Color.black.opacity(0.30) : Color.white.opacity(0.30))
                    HStack(spacing: 8) {
                        PicavinciSpinner(size: 13.5, lineWidth: 1.8, color: theme.inkPrimary)
                        Text(store.L("正在用 Qwen3-VL 光学定位选区…", "Locating region with Qwen3-VL..."))
                            .font(.system(size: 12, weight: .medium))
                            .foregroundStyle(theme.inkPrimary)
                    }
                    .padding(.horizontal, 16)
                    .padding(.vertical, 9)
                    .picavinciGlass(in: Capsule(), theme: theme, elevated: true)
                }
                .frame(width: displayWidth, height: displayHeight)
                .transition(.opacity)
            }

            // Drop target optical ring
            if isDropTargeted {
                RoundedRectangle(cornerRadius: 16, style: .continuous)
                    .strokeBorder(theme.accent, style: StrokeStyle(lineWidth: 2, dash: [7, 5]))
                    .background(theme.accent.opacity(0.10))
                    .frame(width: displayWidth, height: displayHeight)
                    .allowsHitTesting(false)
            }
        }
        .frame(width: displayWidth, height: displayHeight)
        .clipShape(RoundedRectangle(cornerRadius: 16, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: 16, style: .continuous)
                .strokeBorder(
                    isDropTargeted ? theme.accent : Color.white.opacity(theme.isDark ? 0.10 : 0.35),
                    lineWidth: isDropTargeted ? 1.5 : 0.8
                )
        )
        .contentShape(Rectangle())
        .gesture(annotationDragGesture)
        .onContinuousHover { phase in
            switch phase {
            case .active(let loc):
                hoverPoint = loc
            case .ended:
                hoverPoint = nil
            }
        }
        .modifier(
            SnapshotSafeFileDropModifier(isTargeted: $isDropTargeted) { providers in
                handleImageDrop(providers)
            }
        )
        .shadow(
            color: .black.opacity(theme.isDark ? 0.56 : 0.14),
            radius: 34,
            y: 14
        )
    }

    private var liveDragOverlay: some View {
        Canvas { ctx, size in
            if !activeStrokePoints.isEmpty {
                let isEraser = (store.annotationTool == .eraser)
                let strokeColor = isEraser
                    ? Color.white.opacity(0.55)
                    : theme.accent.opacity(0.45)
                var path = Path()
                let first = CGPoint(
                    x: CGFloat(activeStrokePoints[0].x) * size.width,
                    y: CGFloat(activeStrokePoints[0].y) * size.height
                )
                if activeStrokePoints.count == 1 {
                    let r = scaledBrushDiameter / 2.0
                    path.addEllipse(in: CGRect(x: first.x - r, y: first.y - r, width: scaledBrushDiameter, height: scaledBrushDiameter))
                    ctx.fill(path, with: .color(strokeColor))
                } else {
                    path.move(to: first)
                    for pt in activeStrokePoints.dropFirst() {
                        path.addLine(to: CGPoint(x: CGFloat(pt.x) * size.width, y: CGFloat(pt.y) * size.height))
                    }
                    ctx.stroke(
                        path,
                        with: .color(strokeColor),
                        style: StrokeStyle(lineWidth: scaledBrushDiameter, lineCap: .round, lineJoin: .round)
                    )
                }
            } else if let p0 = activeBoxStart, let p1 = activeBoxCurrent {
                let x = min(p0.x, p1.x) * size.width
                let y = min(p0.y, p1.y) * size.height
                let w = abs(p1.x - p0.x) * size.width
                let h = abs(p1.y - p0.y) * size.height
                let rect = CGRect(x: x, y: y, width: w, height: h)
                let rr = RoundedRectangle(cornerRadius: 6, style: .continuous).path(in: rect)
                ctx.fill(rr, with: .color(theme.accent.opacity(0.22)))
                ctx.stroke(
                    rr,
                    with: .color(.white.opacity(0.85)),
                    style: StrokeStyle(lineWidth: 1.4, dash: [6, 4])
                )
            }
        }
    }

    private func hoverReticle(at pt: CGPoint) -> some View {
        Canvas { ctx, _ in
            switch store.annotationTool {
            case .brush:
                let r = scaledBrushDiameter / 2.0
                let rect = CGRect(x: pt.x - r, y: pt.y - r, width: scaledBrushDiameter, height: scaledBrushDiameter)
                ctx.stroke(Path(ellipseIn: rect.insetBy(dx: -0.75, dy: -0.75)), with: .color(.black.opacity(0.45)), lineWidth: 1.0)
                ctx.stroke(Path(ellipseIn: rect), with: .color(.white.opacity(0.90)), lineWidth: 1.25)
                ctx.fill(Path(ellipseIn: CGRect(x: pt.x - 1.5, y: pt.y - 1.5, width: 3, height: 3)), with: .color(theme.accent))
            case .eraser:
                let r = scaledBrushDiameter / 2.0
                let rect = CGRect(x: pt.x - r, y: pt.y - r, width: scaledBrushDiameter, height: scaledBrushDiameter)
                ctx.stroke(Path(ellipseIn: rect.insetBy(dx: -0.75, dy: -0.75)), with: .color(.black.opacity(0.45)), lineWidth: 1.0)
                ctx.stroke(
                    Path(ellipseIn: rect),
                    with: .color(.white.opacity(0.92)),
                    style: StrokeStyle(lineWidth: 1.3, dash: [4, 3])
                )
            case .box:
                var cross = Path()
                cross.move(to: CGPoint(x: pt.x - 8, y: pt.y))
                cross.addLine(to: CGPoint(x: pt.x + 8, y: pt.y))
                cross.move(to: CGPoint(x: pt.x, y: pt.y - 8))
                cross.addLine(to: CGPoint(x: pt.x, y: pt.y + 8))
                ctx.stroke(cross, with: .color(.black.opacity(0.55)), lineWidth: 2.2)
                ctx.stroke(cross, with: .color(.white.opacity(0.92)), lineWidth: 1.1)
            }
        }
    }

    private var annotationDragGesture: some Gesture {
        DragGesture(minimumDistance: 0, coordinateSpace: .local)
            .onChanged { value in
                guard !store.isBusyGenerating, displayWidth > 1, displayHeight > 1 else { return }
                hoverPoint = value.location
                let nx = min(max(Double(value.location.x / displayWidth), 0.0), 1.0)
                let ny = min(max(Double(value.location.y / displayHeight), 0.0), 1.0)
                let normPt = NormalizedPoint(x: nx, y: ny)

                if store.annotationTool == .box {
                    if activeBoxStart == nil { activeBoxStart = normPt }
                    activeBoxCurrent = normPt
                } else {
                    if let prev = activeStrokePoints.last {
                        let dx = prev.x - normPt.x
                        let dy = prev.y - normPt.y
                        if (dx * dx + dy * dy) < 0.000008 { return }
                    }
                    activeStrokePoints.append(normPt)
                }
            }
            .onEnded { _ in
                guard !store.isBusyGenerating else {
                    activeStrokePoints.removeAll()
                    activeBoxStart = nil
                    activeBoxCurrent = nil
                    return
                }
                if store.annotationTool == .box {
                    if let p0 = activeBoxStart, let p1 = activeBoxCurrent {
                        let w = abs(p1.x - p0.x)
                        let h = abs(p1.y - p0.y)
                        if w > 0.008 && h > 0.008 {
                            store.pushMaskUndoSnapshot()
                            store.isMaskVisible = true
                            let rect = NormalizedRect(
                                x: min(p0.x, p1.x),
                                y: min(p0.y, p1.y),
                                width: w,
                                height: h
                            )
                            store.appendMaskOp(MaskAnnotationOp(kind: .box(rect: rect, isEraser: false)))
                        }
                    }
                    activeBoxStart = nil
                    activeBoxCurrent = nil
                } else if !activeStrokePoints.isEmpty {
                    store.pushMaskUndoSnapshot()
                    store.isMaskVisible = true
                    let isEraser = (store.annotationTool == .eraser)
                    store.appendMaskOp(
                        MaskAnnotationOp(
                            kind: .stroke(
                                points: activeStrokePoints,
                                diameterFraction: brushDiameterFraction,
                                isEraser: isEraser
                            )
                        )
                    )
                    activeStrokePoints.removeAll()
                }
            }
    }

    private func handleImageDrop(_ providers: [NSItemProvider]) -> Bool {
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
}

// MARK: - Real Draggable Vertical Split-Curtain Before/After Wiper (Photomator Signature)

struct SplitCurtainCompareView: View {
    let beforeImage: NSImage
    let afterImage: NSImage
    let displayWidth: CGFloat
    let displayHeight: CGFloat
    @Binding var splitFraction: Double
    let language: AppLanguage
    let theme: InstrumentTheme

    @State private var crossedMidpoint: Bool = false

    var body: some View {
        let clamped = min(max(splitFraction, 0.04), 0.96)
        let splitX = displayWidth * CGFloat(clamped)

        ZStack(alignment: .leading) {
            // Right / Full Layer: Retouched After Result
            Image(nsImage: afterImage)
                .resizable()
                .interpolation(.high)
                .aspectRatio(contentMode: .fit)
                .frame(width: displayWidth, height: displayHeight)

            // Left Layer: Original Before Image (Clipped smoothly at splitX)
            Image(nsImage: beforeImage)
                .resizable()
                .interpolation(.high)
                .aspectRatio(contentMode: .fit)
                .frame(width: displayWidth, height: displayHeight)
                .mask(
                    HStack(spacing: 0) {
                        Rectangle().frame(width: splitX)
                        Spacer(minLength: 0)
                    }
                )

            // Corner Labels
            VStack {
                HStack {
                    Text(language.tr("原图", "Original"))
                        .font(.system(size: 11, weight: .semibold))
                        .foregroundStyle(.white.opacity(0.92))
                        .padding(.horizontal, 10)
                        .padding(.vertical, 4)
                        .background(Color(hex: 0x0B0D11, alpha: 0.58), in: Capsule())
                        .opacity(clamped > 0.16 ? 1.0 : 0.0)
                    Spacer()
                    Text(language.tr("局部重绘", "Retouched"))
                        .font(.system(size: 11, weight: .semibold))
                        .foregroundStyle(.white.opacity(0.92))
                        .padding(.horizontal, 10)
                        .padding(.vertical, 4)
                        .background(Color(hex: 0x0B0D11, alpha: 0.58), in: Capsule())
                        .opacity(clamped < 0.84 ? 1.0 : 0.0)
                }
                .padding(14)
                Spacer()
            }
            .allowsHitTesting(false)

            // Luminous Vertical Optical Divider + Frosted Circular Drag Handle
            ZStack {
                Rectangle()
                    .fill(
                        LinearGradient(
                            colors: [.white.opacity(0.22), .white.opacity(0.96), .white.opacity(0.22)],
                            startPoint: .top,
                            endPoint: .bottom
                        )
                    )
                    .frame(width: 1.5, height: displayHeight)
                    .shadow(color: .black.opacity(0.55), radius: 6)

                HStack(spacing: 2) {
                    PicavinciIcon(symbol: .chevronLeft, size: 10.5, strokeWidth: 2.1)
                    PicavinciIcon(symbol: .chevronRight, size: 10.5, strokeWidth: 2.1)
                }
                .foregroundStyle(.white)
                .frame(width: 34, height: 34)
                .picavinciGlass(in: Circle(), theme: theme, elevated: true, interactive: true, forceDark: true)
                .overlay(Circle().strokeBorder(.white.opacity(0.55), lineWidth: 1))
            }
            .frame(width: 38, height: displayHeight)
            .contentShape(Rectangle())
            .position(x: splitX, y: displayHeight * 0.5)
            .pointingHandCursor()
            .gesture(
                DragGesture(minimumDistance: 0, coordinateSpace: .named("SplitCurtainSpace"))
                    .onChanged { val in
                        let raw = min(max(Double(val.location.x / max(displayWidth, 1)), 0.04), 0.96)
                        if abs(raw - 0.5) < 0.015 {
                            if !crossedMidpoint {
                                PicavinciHaptics.alignment()
                                crossedMidpoint = true
                            }
                            splitFraction = 0.5
                        } else {
                            crossedMidpoint = false
                            splitFraction = raw
                        }
                    }
            )
            .onTapGesture(count: 2) {
                PicavinciHaptics.alignment()
                withAnimation(DS.Motion.quickSpring) {
                    splitFraction = 0.5
                }
            }
        }
        .frame(width: displayWidth, height: displayHeight)
        .coordinateSpace(name: "SplitCurtainSpace")
        .clipShape(RoundedRectangle(cornerRadius: 16, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: 16, style: .continuous)
                .strokeBorder(.white.opacity(theme.isDark ? 0.12 : 0.35), lineWidth: 0.85)
        )
        .shadow(
            color: .black.opacity(theme.isDark ? 0.56 : 0.14),
            radius: 34,
            y: 14
        )
    }
}

// MARK: - Photomator-Style Floating Smoked-Glass Right Retouch HUD

struct FloatingRetouchHUD: View {
    @ObservedObject var store: EngineStore
    let theme: InstrumentTheme

    @Namespace private var toolNamespace

    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            if store.canToggleEditCompare {
                RetouchModePillSwitch(store: store, theme: theme)
                Rectangle().fill(theme.hairline).frame(height: 0.75)
            }

            // Header + Mask Visibility Pill
            HStack {
                Text(store.L("局部精修", "Retouch HUD"))
                    .font(.system(size: 12.5, weight: .semibold))
                    .foregroundStyle(theme.inkPrimary)
                Spacer()
                Button {
                    withAnimation(DS.Motion.quickSpring) {
                        store.isMaskVisible.toggle()
                    }
                } label: {
                    HStack(spacing: 4) {
                        PicavinciIcon(symbol: store.isMaskVisible ? .eyeOn : .eyeOff, size: 12.5, strokeWidth: 1.7)
                        Text(store.isMaskVisible ? store.L("显示遮罩", "Mask On") : store.L("隐藏遮罩", "Hidden"))
                            .font(.system(size: 10.5, weight: .medium))
                    }
                    .foregroundStyle(store.isMaskVisible ? theme.accent : theme.inkTertiary)
                    .padding(.horizontal, 8)
                    .padding(.vertical, 3.5)
                    .background(
                        Capsule().fill(store.isMaskVisible ? theme.accent.opacity(0.15) : theme.hoverFill)
                    )
                }
                .buttonStyle(TactilePressButtonStyle())
                .disabled(!store.hasActiveMask)
                .pointingHandCursor(store.hasActiveMask)
            }

            // 3-Tool Sliding Pill (Brush / Box / Eraser) with matchedGeometryEffect
            HStack(spacing: 2) {
                ForEach(AnnotationTool.allCases) { tool in
                    let isSelected = (store.annotationTool == tool)
                    Button {
                        withAnimation(DS.Motion.quickSpring) {
                            store.annotationTool = tool
                        }
                        PicavinciHaptics.generic()
                    } label: {
                        HStack(spacing: 4) {
                            PicavinciGlyph(name: tool.symbolName, size: 12.5, strokeWidth: 1.75)
                            Text(tool.title(in: store.language))
                                .font(.system(size: 11, weight: isSelected ? .semibold : .medium))
                                .lineLimit(1)
                        }
                        .foregroundStyle(isSelected ? theme.accentForeground : theme.inkSecondary)
                        .frame(maxWidth: .infinity)
                        .frame(height: 27)
                        .contentShape(Capsule())
                        .background {
                            if isSelected {
                                Capsule()
                                    .fill(theme.accent)
                                    .matchedGeometryEffect(id: "RetouchToolThumb", in: toolNamespace)
                            }
                        }
                    }
                    .buttonStyle(TactilePressButtonStyle(pressedScale: 0.96))
                    .pointingHandCursor()
                }
            }
            .padding(3)
            .background(theme.well, in: Capsule())

            // AI Auto-Mask & Local Import Row
            HStack(spacing: 6) {
                AtelierSecondaryButton(
                    title: store.L("AI 智能选区", "AI Select"),
                    symbol: "viewfinder",
                    theme: theme,
                    isActive: store.showAutoMaskPopover || store.isRunningAutoMask,
                    disabled: store.editSourceImage == nil || store.isBusyGenerating,
                    fullWidth: true,
                    compact: true
                ) {
                    store.showAutoMaskPopover.toggle()
                }
                .popover(isPresented: $store.showAutoMaskPopover, arrowEdge: .leading) {
                    AutoMaskPopoverView(store: store, theme: theme)
                }

                AtelierIconButton(
                    symbol: "photo.badge.plus",
                    tooltip: store.L("从本地导入图片…", "Import Image..."),
                    theme: theme,
                    disabled: store.isBusyGenerating,
                    size: 28
                ) {
                    store.importEditSourceFromDisk()
                }
            }

            Rectangle().fill(theme.hairline).frame(height: 0.75)

            // Precision Scrubbable Sliders (Brush Radius + Feather + Strength)
            VStack(alignment: .leading, spacing: 12) {
                // Brush Size with Live Proportional Ring Indicator
                VStack(alignment: .leading, spacing: 6) {
                    HStack {
                        Text(store.L("笔刷半径", "Brush Size"))
                            .font(.system(size: 11.5, weight: .medium))
                            .foregroundStyle(theme.inkSecondary)
                        Spacer()
                        HStack(spacing: 6) {
                            let previewD = max(6, min(16, CGFloat(store.brushDiameterPx / 7.5)))
                            Circle()
                                .fill(theme.accent.opacity(0.22))
                                .overlay(Circle().strokeBorder(theme.accent, lineWidth: 1.2))
                                .frame(width: previewD, height: previewD)
                                .frame(width: 16, height: 16)
                            Text("\(Int(store.brushDiameterPx))px")
                                .font(.system(size: 11, weight: .semibold, design: .monospaced))
                                .monospacedDigit()
                                .foregroundStyle(theme.inkPrimary)
                        }
                    }
                    AtelierPrecisionSlider(
                        value: $store.brushDiameterPx,
                        range: 12...120,
                        step: 2,
                        accentColor: store.annotationTool == .eraser ? theme.inkSecondary : theme.accent,
                        theme: theme
                    )
                }
                .opacity(store.annotationTool == .box ? 0.45 : 1.0)

                // Mask Edge Feather
                VStack(alignment: .leading, spacing: 6) {
                    HStack {
                        Text(store.L("羽化柔边", "Feather"))
                            .font(.system(size: 11.5, weight: .medium))
                            .foregroundStyle(theme.inkSecondary)
                        Spacer()
                        Text("\(store.editMaskFeather)px")
                            .font(.system(size: 11, weight: .semibold, design: .monospaced))
                            .monospacedDigit()
                            .foregroundStyle(theme.inkPrimary)
                    }
                    AtelierPrecisionSlider(
                        value: Binding(
                            get: { Double(store.editMaskFeather) },
                            set: { store.editMaskFeather = Int($0.rounded()) }
                        ),
                        range: 0...24,
                        step: 2,
                        accentColor: theme.accent,
                        theme: theme
                    )
                }

                // Denoise Strength
                VStack(alignment: .leading, spacing: 6) {
                    HStack {
                        Text(store.L("重绘强度", "Strength"))
                            .font(.system(size: 11.5, weight: .medium))
                            .foregroundStyle(theme.inkSecondary)
                        Spacer()
                        Text(String(format: "%.2f", store.editStrength))
                            .font(.system(size: 11, weight: .semibold, design: .monospaced))
                            .monospacedDigit()
                            .foregroundStyle(theme.accent)
                    }
                    AtelierPrecisionSlider(
                        value: $store.editStrength,
                        range: 0.25...1.00,
                        step: 0.05,
                        accentColor: theme.accent,
                        theme: theme
                    )
                }
            }

            Rectangle().fill(theme.hairline).frame(height: 0.75)

            // Mask History & Ops (Undo / Redo / Invert / Clear)
            HStack(spacing: 4) {
                AtelierIconButton(
                    symbol: "arrow.uturn.backward",
                    tooltip: store.L("撤销 (⌘Z)", "Undo (⌘Z)"),
                    theme: theme,
                    disabled: !store.canUndoMask,
                    size: 28
                ) { store.undoMask() }

                AtelierIconButton(
                    symbol: "arrow.uturn.forward",
                    tooltip: store.L("重做 (⇧⌘Z)", "Redo (⇧⌘Z)"),
                    theme: theme,
                    disabled: !store.canRedoMask,
                    size: 28
                ) { store.redoMask() }

                AtelierIconButton(
                    symbol: "circle.lefthalf.filled",
                    tooltip: store.L("反选遮罩", "Invert Mask"),
                    theme: theme,
                    disabled: store.editSourceImage == nil,
                    size: 28
                ) { store.invertMask() }

                Spacer()

                AtelierIconButton(
                    symbol: "trash",
                    tooltip: store.L("清空全部标注", "Clear Mask"),
                    theme: theme,
                    isDestructive: true,
                    disabled: !store.hasActiveMask,
                    size: 28
                ) { store.clearMask() }
            }

            // Photomator Tonal Luminance Micro-Histogram
            if let sourceImg = store.editSourceImage {
                TonalLuminanceHistogramView(image: sourceImg, theme: theme)
                    .frame(height: 36)
            }
        }
        .padding(15)
        .frame(width: 236)
        .picavinciGlass(in: RoundedRectangle(cornerRadius: 20, style: .continuous), theme: theme, elevated: true)
    }
}

// MARK: - Photomator Tonal Luminance Micro-Histogram (Cached per Source Image)

private struct TonalLuminanceHistogramView: View {
    let image: NSImage
    let theme: InstrumentTheme

    private var bins: [Double] {
        HistogramCache.bins(for: image)
    }

    var body: some View {
        Canvas { ctx, size in
            let values = bins
            guard values.count > 1 else { return }
            var path = Path()
            path.move(to: CGPoint(x: 0, y: size.height))
            for (i, v) in values.enumerated() {
                let x = CGFloat(i) / CGFloat(values.count - 1) * size.width
                let y = size.height - CGFloat(v) * (size.height - 4) - 2
                path.addLine(to: CGPoint(x: x, y: y))
            }
            path.addLine(to: CGPoint(x: size.width, y: size.height))
            path.closeSubpath()

            ctx.fill(
                path,
                with: .linearGradient(
                    Gradient(colors: [
                        theme.inkSecondary.opacity(theme.isDark ? 0.34 : 0.24),
                        theme.inkSecondary.opacity(0.04)
                    ]),
                    startPoint: CGPoint(x: 0, y: 0),
                    endPoint: CGPoint(x: 0, y: size.height)
                )
            )

            var stroke = Path()
            for (i, v) in values.enumerated() {
                let x = CGFloat(i) / CGFloat(values.count - 1) * size.width
                let y = size.height - CGFloat(v) * (size.height - 4) - 2
                if i == 0 { stroke.move(to: CGPoint(x: x, y: y)) }
                else { stroke.addLine(to: CGPoint(x: x, y: y)) }
            }
            ctx.stroke(stroke, with: .color(theme.inkSecondary.opacity(0.55)), lineWidth: 1.0)
        }
        .padding(.horizontal, 6)
        .padding(.vertical, 4)
        .background(theme.well.opacity(0.6), in: RoundedRectangle(cornerRadius: 9, style: .continuous))
    }
}

@MainActor
private enum HistogramCache {
    private static var lastID: ObjectIdentifier?
    private static var lastBins: [Double] = []

    static func bins(for image: NSImage) -> [Double] {
        let oid = ObjectIdentifier(image)
        if oid == lastID, !lastBins.isEmpty { return lastBins }
        guard let cg = image.cgImage(forProposedRect: nil, context: nil, hints: nil) else {
            return Array(repeating: 0.2, count: 32)
        }
        let s = 32
        var gray = [UInt8](repeating: 0, count: s * s)
        guard let ctx = CGContext(
            data: &gray,
            width: s, height: s,
            bitsPerComponent: 8, bytesPerRow: s,
            space: CGColorSpaceCreateDeviceGray(),
            bitmapInfo: CGImageAlphaInfo.none.rawValue
        ) else { return Array(repeating: 0.2, count: 32) }
        ctx.interpolationQuality = .low
        ctx.draw(cg, in: CGRect(x: 0, y: 0, width: s, height: s))

        var counts = [Double](repeating: 0, count: 32)
        for v in gray {
            let idx = min(31, Int(v) / 8)
            counts[idx] += 1
        }
        let maxVal = max(counts.max() ?? 1, 1)
        let normalized = counts.map { $0 / maxVal }
        lastID = oid
        lastBins = normalized
        return normalized
    }
}

// MARK: - Bidirectional Retouch Mode Switch (Compare ↔ Edit Mask)

struct RetouchModePillSwitch: View {
    @ObservedObject var store: EngineStore
    let theme: InstrumentTheme

    var body: some View {
        SlidingSegmentedControl(
            items: [
                .init(value: true, title: store.L("前后对比", "Compare")),
                .init(value: false, title: store.L("微调遮罩", "Edit Mask"))
            ],
            selection: Binding(
                get: { store.showEditResultPreview },
                set: { wantCompare in
                    if wantCompare {
                        store.showEditComparePreview()
                    } else {
                        store.returnToEditCanvas()
                    }
                }
            ),
            theme: theme,
            expandEqually: true,
            itemPaddingH: 8,
            height: 27
        )
    }
}

// MARK: - Right-Side Floating Split-Curtain Compare HUD (Zero Image Overlap)

struct FloatingRetouchCompareHUD: View {
    @ObservedObject var store: EngineStore
    let item: GalleryItem
    let theme: InstrumentTheme

    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            // Top Bidirectional Switch: Compare ↔ Edit Mask
            RetouchModePillSwitch(store: store, theme: theme)

            // Result Status & Elapsed Readout
            HStack(spacing: 6) {
                Circle()
                    .fill(theme.sage)
                    .frame(width: 6.5, height: 6.5)

                Text((item.maskUsed == true) ? store.L("局部重绘完成", "Masked Retouch") : store.L("精修完成", "Retouched"))
                    .font(.system(size: 12, weight: .semibold))
                    .foregroundStyle(theme.inkPrimary)
                    .lineLimit(1)

                Spacer()

                if item.telemetry.totalSeconds > 0 {
                    Text(String(format: "%.1fs", item.telemetry.totalSeconds))
                        .font(.system(size: 11, weight: .medium, design: .monospaced))
                        .monospacedDigit()
                        .foregroundStyle(theme.inkSecondary)
                }
            }

            Rectangle().fill(theme.hairline).frame(height: 0.75)

            // Split Curtain Precision Slider & Quick Snap Presets
            VStack(alignment: .leading, spacing: 8) {
                HStack {
                    Text(store.L("对比卷帘", "Split Curtain"))
                        .font(.system(size: 11.5, weight: .medium))
                        .foregroundStyle(theme.inkSecondary)
                    Spacer()
                    Text("\(Int((store.splitCompareFraction * 100).rounded()))%")
                        .font(.system(size: 11, weight: .semibold, design: .monospaced))
                        .monospacedDigit()
                        .foregroundStyle(theme.inkPrimary)
                }

                AtelierPrecisionSlider(
                    value: $store.splitCompareFraction,
                    range: 0.04...0.96,
                    step: 0.01,
                    accentColor: theme.accent,
                    theme: theme
                )

                HStack(spacing: 4) {
                    curtainSnapButton(title: store.L("原图", "Before"), target: 0.96, isSelected: store.splitCompareFraction > 0.88)
                    curtainSnapButton(title: store.L("中线", "50%"), target: 0.50, isSelected: abs(store.splitCompareFraction - 0.5) < 0.04)
                    curtainSnapButton(title: store.L("结果", "After"), target: 0.04, isSelected: store.splitCompareFraction < 0.12)
                }
                .padding(3)
                .background(theme.well, in: Capsule())
            }

            Rectangle().fill(theme.hairline).frame(height: 0.75)

            // Multi-Turn Iterative Promotion CTA
            AtelierPrimaryButton(
                title: store.L("继续精修此图", "Continue Retouch"),
                symbol: "arrow.right",
                theme: theme,
                fullWidth: true,
                height: 32
            ) {
                store.promoteActiveResultToEditSource()
            }

            // Quick Export & Inspector Actions
            HStack(spacing: 4) {
                AtelierIconButton(
                    symbol: "doc.on.doc",
                    tooltip: store.L("复制图像", "Copy Image"),
                    theme: theme,
                    size: 28
                ) { store.copyArtwork(item) }

                AtelierIconButton(
                    symbol: "square.and.arrow.down",
                    tooltip: store.L("导出 PNG…", "Export PNG..."),
                    theme: theme,
                    size: 28
                ) { store.saveArtwork(item) }

                AtelierIconButton(
                    symbol: "folder",
                    tooltip: store.L("在访达中显示", "Reveal in Finder"),
                    theme: theme,
                    size: 28
                ) { store.revealInFinder(item) }

                Spacer()

                AtelierIconButton(
                    symbol: "sidebar.right",
                    tooltip: store.L("作品规格与耗时 (⌘I)", "Inspector (⌘I)"),
                    theme: theme,
                    isActive: store.showInspector,
                    size: 28
                ) {
                    withAnimation(DS.Motion.panelSpring) {
                        store.showInspector.toggle()
                    }
                }
            }
        }
        .padding(15)
        .frame(width: 236)
        .picavinciGlass(in: RoundedRectangle(cornerRadius: 20, style: .continuous), theme: theme, elevated: true)
    }

    private func curtainSnapButton(title: String, target: Double, isSelected: Bool) -> some View {
        Button {
            PicavinciHaptics.alignment()
            withAnimation(DS.Motion.quickSpring) {
                store.splitCompareFraction = target
            }
        } label: {
            Text(title)
                .font(.system(size: 11, weight: isSelected ? .semibold : .medium))
                .foregroundStyle(isSelected ? theme.accentForeground : theme.inkSecondary)
                .frame(maxWidth: .infinity)
                .frame(height: 24)
                .background {
                    if isSelected {
                        Capsule().fill(theme.accent)
                    }
                }
                .contentShape(Capsule())
        }
        .buttonStyle(TactilePressButtonStyle(pressedScale: 0.96))
        .pointingHandCursor()
    }
}

// MARK: - AI Auto-Mask Popover (Qwen3-VL Object Grounding)

struct AutoMaskPopoverView: View {
    @ObservedObject var store: EngineStore
    let theme: InstrumentTheme

    private var quickChips: [(zh: String, en: String)] {
        [
            ("主体人物", "subject"),
            ("耳机", "headphones"),
            ("外套", "jacket"),
            ("背景", "background"),
            ("文字", "text")
        ]
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            VStack(alignment: .leading, spacing: 3) {
                Text(store.L("AI 智能选区", "AI Auto-Mask"))
                    .font(.system(size: 13.5, weight: .semibold))
                    .foregroundStyle(theme.inkPrimary)
                Text(store.L("输入想要修改的物体，Qwen3-VL 自动定位并生成羽化遮罩。", "Describe any object — Qwen3-VL locates it and creates a feathered mask."))
                    .font(.system(size: 11.5))
                    .foregroundStyle(theme.inkSecondary)
                    .fixedSize(horizontal: false, vertical: true)
            }

            TextField(
                store.L("例如：耳机、外套、背景光影…", "e.g., headphones, jacket, sky..."),
                text: $store.autoMaskQuery
            )
            .textFieldStyle(.plain)
            .focusEffectDisabled()
            .font(.system(size: 12.5))
            .foregroundStyle(theme.inkPrimary)
            .padding(.horizontal, 11)
            .frame(height: 34)
            .background(theme.well, in: RoundedRectangle(cornerRadius: 10, style: .continuous))
            .overlay(
                RoundedRectangle(cornerRadius: 10, style: .continuous)
                    .strokeBorder(theme.hairlineStrong, lineWidth: 0.8)
            )
            .onSubmit {
                store.runAutoMask()
            }

            HStack(spacing: 6) {
                ForEach(quickChips, id: \.en) { chip in
                    let label = store.L(chip.zh, chip.en)
                    Button(label) {
                        store.autoMaskQuery = label
                    }
                    .buttonStyle(.plain)
                    .font(.system(size: 11, weight: .medium))
                    .foregroundStyle(theme.inkSecondary)
                    .padding(.horizontal, 9)
                    .padding(.vertical, 4.5)
                    .background(theme.well, in: Capsule())
                    .overlay(Capsule().strokeBorder(theme.hairline, lineWidth: 0.7))
                    .pointingHandCursor()
                }
            }

            AtelierPrimaryButton(
                title: store.L("定位并生成选区", "Locate Region"),
                symbol: "viewfinder",
                theme: theme,
                isBusy: store.isRunningAutoMask,
                disabled: store.autoMaskQuery.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty,
                fullWidth: true,
                height: 33
            ) {
                store.runAutoMask()
            }
        }
        .padding(16)
        .frame(width: 308)
        .background(theme.surfaceElevated)
    }
}

// MARK: - Pure-SwiftUI Apple Precision Slider & Snapshot-Safe Drop Modifier

struct AtelierPrecisionSlider: View {
    @Binding var value: Double
    let range: ClosedRange<Double>
    let step: Double
    let accentColor: Color
    let theme: InstrumentTheme

    @State private var isHovering: Bool = false
    @State private var isDragging: Bool = false

    private var fraction: Double {
        let span = max(range.upperBound - range.lowerBound, 1e-6)
        return min(max((value - range.lowerBound) / span, 0.0), 1.0)
    }

    var body: some View {
        GeometryReader { geo in
            let trackW = max(geo.size.width, 1)
            let knobSize: CGFloat = isDragging ? 14 : (isHovering ? 13 : 11.5)
            let usableW = max(trackW - knobSize, 1)
            let fillW = knobSize * 0.5 + CGFloat(fraction) * usableW

            ZStack(alignment: .leading) {
                Capsule()
                    .fill(theme.well)
                    .frame(height: 4)

                Capsule()
                    .fill(accentColor)
                    .frame(width: max(fillW, 4), height: 4)

                Circle()
                    .fill(Color.white)
                    .frame(width: knobSize, height: knobSize)
                    .overlay(
                        Circle()
                            .strokeBorder(.black.opacity(0.14), lineWidth: 0.6)
                    )
                    .shadow(color: .black.opacity(0.28), radius: 3, y: 1)
                    .offset(x: CGFloat(fraction) * usableW)
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity)
            .contentShape(Rectangle())
            .gesture(
                DragGesture(minimumDistance: 0)
                    .onChanged { drag in
                        isDragging = true
                        let rawFrac = min(max(Double((drag.location.x - knobSize * 0.5) / usableW), 0.0), 1.0)
                        let rawVal = range.lowerBound + rawFrac * (range.upperBound - range.lowerBound)
                        let stepped = step > 0
                            ? (range.lowerBound + ((rawVal - range.lowerBound) / step).rounded() * step)
                            : rawVal
                        let clamped = min(max(stepped, range.lowerBound), range.upperBound)
                        if abs(clamped - value) > 1e-6 {
                            value = clamped
                        }
                    }
                    .onEnded { _ in
                        isDragging = false
                        PicavinciHaptics.generic()
                    }
            )
            .onHover { hovering in
                withAnimation(.easeOut(duration: 0.12)) {
                    isHovering = hovering
                }
            }
            .pointingHandCursor()
        }
        .frame(height: 18)
    }
}

struct SnapshotSafeFileDropModifier: ViewModifier {
    @Environment(\.isSnapshotRendering) private var isSnapshotRendering
    @Binding var isTargeted: Bool
    let perform: ([NSItemProvider]) -> Bool

    func body(content: Content) -> some View {
        if isSnapshotRendering {
            content
        } else {
            content.onDrop(of: [.fileURL], isTargeted: $isTargeted, perform: perform)
        }
    }
}
