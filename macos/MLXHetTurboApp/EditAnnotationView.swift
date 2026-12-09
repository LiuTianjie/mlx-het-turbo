import AppKit
import SwiftUI
import UniformTypeIdentifiers

// MARK: - Interactive Darkroom Annotation Canvas (Leica / Atelier Precision)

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
        let maskImage: CGImage? = store.hasActiveMask
            ? store.renderCompositeMaskCGImage(
                width: max(256, min(1024, Int(displayWidth * 1.5))),
                height: max(256, min(1024, Int(displayHeight * 1.5)))
            )
            : nil

        ZStack {
            Image(nsImage: sourceImage)
                .resizable()
                .interpolation(.high)
                .aspectRatio(contentMode: .fit)
                .frame(width: displayWidth, height: displayHeight)

            // Uniform-opacity Leica Vermilion mask overlay (never double-darkens overlapping strokes!)
            if let maskImage {
                maskTintOverlay(cgMask: maskImage)
                    .frame(width: displayWidth, height: displayHeight)
                    .allowsHitTesting(false)
            }

            // Live stroke / box preview while dragging
            if !activeStrokePoints.isEmpty || (activeBoxStart != nil && activeBoxCurrent != nil) {
                liveDragOverlay
                    .frame(width: displayWidth, height: displayHeight)
                    .allowsHitTesting(false)
            }

            // Live circular brush / eraser reticle following pointer
            if let pt = hoverPoint, !isSnapshotRendering, !store.isBusyGenerating {
                hoverReticle(at: pt)
                    .frame(width: displayWidth, height: displayHeight)
                    .allowsHitTesting(false)
            }

            // Subtle scanning pulse when AI Auto-Mask is locating object
            if store.isRunningAutoMask {
                ZStack {
                    Color.black.opacity(0.18)
                    HStack(spacing: 8) {
                        ProgressView()
                            .controlSize(.small)
                            .tint(.white)
                        Text(store.L("正在用 Qwen3-VL 视觉定位选区…", "Locating region with Qwen3-VL..."))
                            .font(.system(size: 12, weight: .medium))
                            .foregroundStyle(.white)
                    }
                    .padding(.horizontal, 14)
                    .padding(.vertical, 8)
                    .background(Color(hex: 0x181715).opacity(0.84))
                    .clipShape(Capsule())
                    .overlay(Capsule().strokeBorder(.white.opacity(0.16), lineWidth: 0.75))
                }
                .frame(width: displayWidth, height: displayHeight)
                .transition(.opacity)
            }

            // Drag & drop highlight ring for dropping a new local image
            if isDropTargeted {
                RoundedRectangle(cornerRadius: 8, style: .continuous)
                    .strokeBorder(theme.terracotta, style: StrokeStyle(lineWidth: 2, dash: [7, 5]))
                    .background(theme.terracotta.opacity(0.08))
                    .frame(width: displayWidth, height: displayHeight)
                    .allowsHitTesting(false)
            }
        }
        .id(store.maskRevision)
        .frame(width: displayWidth, height: displayHeight)
        .clipShape(RoundedRectangle(cornerRadius: 8, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: 8, style: .continuous)
                .strokeBorder(.black.opacity(0.06), lineWidth: 0.5)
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
        .padding(6)
        .background(theme.surface)
        .clipShape(RoundedRectangle(cornerRadius: 13, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: 13, style: .continuous)
                .strokeBorder(isDropTargeted ? theme.terracotta : theme.hairline, lineWidth: isDropTargeted ? 1.4 : 0.8)
        )
        .shadow(
            color: .black.opacity(theme.isDark ? 0.42 : 0.075),
            radius: 24,
            y: 9
        )
    }

    @ViewBuilder
    private func maskTintOverlay(cgMask: CGImage) -> some View {
        // Use CGImage luminance as alpha mask over solid Leica Vermilion wash
        if let tinted = Self.makeVermilionTintOverlay(from: cgMask, isDark: theme.isDark) {
            Image(decorative: tinted, scale: 1.0, orientation: .up)
                .resizable()
                .interpolation(.medium)
        }
    }

    private var liveDragOverlay: some View {
        Canvas { ctx, size in
            if !activeStrokePoints.isEmpty {
                let isEraser = (store.annotationTool == .eraser)
                let strokeColor = isEraser
                    ? Color.white.opacity(0.55)
                    : theme.terracotta.opacity(0.55)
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
                let rr = RoundedRectangle(cornerRadius: 3, style: .continuous).path(in: rect)
                ctx.fill(rr, with: .color(theme.terracotta.opacity(0.24)))
                ctx.stroke(
                    rr,
                    with: .color(theme.terracotta),
                    style: StrokeStyle(lineWidth: 1.5, dash: [6, 4])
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
                ctx.stroke(Path(ellipseIn: rect.insetBy(dx: -0.75, dy: -0.75)), with: .color(.white.opacity(0.65)), lineWidth: 1.0)
                ctx.stroke(Path(ellipseIn: rect), with: .color(theme.terracotta), lineWidth: 1.35)
                ctx.fill(Path(ellipseIn: CGRect(x: pt.x - 1.5, y: pt.y - 1.5, width: 3, height: 3)), with: .color(theme.terracotta))
            case .eraser:
                let r = scaledBrushDiameter / 2.0
                let rect = CGRect(x: pt.x - r, y: pt.y - r, width: scaledBrushDiameter, height: scaledBrushDiameter)
                ctx.stroke(Path(ellipseIn: rect.insetBy(dx: -0.75, dy: -0.75)), with: .color(.black.opacity(0.35)), lineWidth: 1.0)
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
                ctx.stroke(cross, with: .color(.white.opacity(0.75)), lineWidth: 2.2)
                ctx.stroke(cross, with: .color(theme.terracotta), lineWidth: 1.1)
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
                    if activeBoxStart == nil {
                        activeBoxStart = normPt
                    }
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

    private static func makeVermilionTintOverlay(from grayMask: CGImage, isDark: Bool) -> CGImage? {
        let w = grayMask.width
        let h = grayMask.height
        guard w > 0, h > 0 else { return nil }
        let graySpace = CGColorSpaceCreateDeviceGray()
        var grayBytes = [UInt8](repeating: 0, count: w * h)
        guard let gCtx = CGContext(
            data: &grayBytes,
            width: w,
            height: h,
            bitsPerComponent: 8,
            bytesPerRow: w,
            space: graySpace,
            bitmapInfo: CGImageAlphaInfo.none.rawValue
        ) else { return nil }
        gCtx.draw(grayMask, in: CGRect(x: 0, y: 0, width: w, height: h))

        // Leica / Braun Vermilion premultiplied RGBA wash (uniform max alpha ~0.44)
        let rCol: Double = isDark ? 217.0 : 201.0
        let gCol: Double = isDark ? 87.0 : 74.0
        let bCol: Double = isDark ? 60.0 : 48.0
        let maxAlpha: Double = 0.44

        var rgba = [UInt8](repeating: 0, count: w * h * 4)
        for i in 0..<(w * h) {
            let v = grayBytes[i]
            if v > 2 {
                let a = (Double(v) / 255.0) * maxAlpha
                let base = i * 4
                rgba[base] = UInt8(min(255, Int(rCol * a)))
                rgba[base + 1] = UInt8(min(255, Int(gCol * a)))
                rgba[base + 2] = UInt8(min(255, Int(bCol * a)))
                rgba[base + 3] = UInt8(min(255, Int(a * 255.0)))
            }
        }
        let rgbSpace = CGColorSpaceCreateDeviceRGB()
        guard let outCtx = CGContext(
            data: &rgba,
            width: w,
            height: h,
            bitsPerComponent: 8,
            bytesPerRow: w * 4,
            space: rgbSpace,
            bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
        ) else { return nil }
        return outCtx.makeImage()
    }
}

// MARK: - Floating Darkroom Retouch Instrument Bar

struct FloatingRetouchToolbar: View {
    @ObservedObject var store: EngineStore
    let theme: InstrumentTheme

    var body: some View {
        HStack(spacing: 8) {
            // 3-tool sliding pill (Brush / Box / Eraser)
            HStack(spacing: 2) {
                ForEach(AnnotationTool.allCases) { tool in
                    let isSelected = (store.annotationTool == tool)
                    Button {
                        withAnimation(DS.Motion.quickSpring) {
                            store.annotationTool = tool
                        }
                    } label: {
                        HStack(spacing: 5) {
                            Image(systemName: tool.symbolName)
                                .font(.system(size: 11, weight: isSelected ? .semibold : .medium))
                            Text(tool.title(in: store.language))
                                .font(.system(size: 11.5, weight: isSelected ? .semibold : .medium))
                                .lineLimit(1)
                        }
                        .foregroundStyle(isSelected ? theme.inkPrimary : theme.inkSecondary)
                        .padding(.horizontal, 9)
                        .frame(height: 26)
                        .contentShape(RoundedRectangle(cornerRadius: 6.5, style: .continuous))
                        .background(
                            RoundedRectangle(cornerRadius: 6.5, style: .continuous)
                                .fill(isSelected ? theme.surfaceElevated : .clear)
                                .overlay(
                                    RoundedRectangle(cornerRadius: 6.5, style: .continuous)
                                        .strokeBorder(isSelected ? theme.hairlineStrong : .clear, lineWidth: 0.65)
                                )
                                .shadow(
                                    color: isSelected ? .black.opacity(theme.isDark ? 0.24 : 0.05) : .clear,
                                    radius: 2,
                                    y: 1
                                )
                        )
                    }
                    .buttonStyle(TactilePressButtonStyle(pressedScale: 0.96))
                    .pointingHandCursor()
                }
            }
            .padding(2.5)
            .background(theme.well)
            .clipShape(RoundedRectangle(cornerRadius: 9, style: .continuous))
            .overlay(
                RoundedRectangle(cornerRadius: 9, style: .continuous)
                    .strokeBorder(theme.hairline, lineWidth: 0.75)
            )

            hairlineDivider

            // Compact Brush Size Dial
            HStack(spacing: 6) {
                Circle()
                    .fill(store.annotationTool == .eraser ? theme.inkSecondary : theme.terracotta)
                    .frame(
                        width: max(5, min(14, CGFloat(store.brushDiameterPx / 8.5))),
                        height: max(5, min(14, CGFloat(store.brushDiameterPx / 8.5)))
                    )
                    .frame(width: 15, height: 15)

                AtelierPrecisionSlider(
                    value: $store.brushDiameterPx,
                    range: 12...120,
                    step: 2,
                    accentColor: store.annotationTool == .eraser ? theme.inkSecondary : theme.terracotta,
                    theme: theme
                )
                .frame(width: 78)

                Text("\(Int(store.brushDiameterPx))")
                    .font(.system(size: 10.5, weight: .medium, design: .monospaced))
                    .monospacedDigit()
                    .foregroundStyle(theme.inkSecondary)
                    .frame(width: 24, alignment: .trailing)
            }
            .opacity(store.annotationTool == .box ? 0.42 : 1.0)
            .help(store.L("笔刷大小（快捷键 [ / ]）", "Brush Size ([ / ])"))

            hairlineDivider

            // Mask Operations: Undo, Invert, Clear
            HStack(spacing: 2) {
                AtelierIconButton(
                    symbol: "arrow.uturn.backward",
                    tooltip: store.L("撤销标注 (⌘Z)", "Undo Stroke (⌘Z)"),
                    theme: theme,
                    disabled: !store.canUndoMask,
                    size: 27
                ) {
                    store.undoMask()
                }

                AtelierIconButton(
                    symbol: "circle.lefthalf.filled",
                    tooltip: store.L("反选遮罩区域", "Invert Mask"),
                    theme: theme,
                    disabled: store.editSourceImage == nil,
                    size: 27
                ) {
                    store.invertMask()
                }

                AtelierIconButton(
                    symbol: "xmark.circle",
                    tooltip: store.L("清空全部标注", "Clear Mask"),
                    theme: theme,
                    isDestructive: true,
                    disabled: !store.hasActiveMask,
                    size: 27
                ) {
                    store.clearMask()
                }
            }

            hairlineDivider

            // AI Auto-Mask Popover Trigger
            AtelierSecondaryButton(
                title: store.L("AI 选区", "Auto-Mask"),
                symbol: "viewfinder",
                theme: theme,
                isActive: store.showAutoMaskPopover || store.isRunningAutoMask,
                disabled: store.editSourceImage == nil || store.isBusyGenerating,
                compact: true
            ) {
                store.showAutoMaskPopover.toggle()
            }
            .popover(isPresented: $store.showAutoMaskPopover, arrowEdge: .bottom) {
                AutoMaskPopoverView(store: store, theme: theme)
            }

            AtelierIconButton(
                symbol: "photo.badge.plus",
                tooltip: store.L("从本地导入其他图片…", "Import Local Image..."),
                theme: theme,
                disabled: store.isBusyGenerating,
                size: 27
            ) {
                store.importEditSourceFromDisk()
            }
        }
        .padding(.horizontal, 10)
        .padding(.vertical, 5)
        .background(theme.surfaceElevated)
        .clipShape(RoundedRectangle(cornerRadius: 12.5, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: 12.5, style: .continuous)
                .strokeBorder(theme.hairlineStrong, lineWidth: 0.8)
        )
        .shadow(
            color: .black.opacity(theme.isDark ? 0.34 : 0.06),
            radius: 12,
            y: 3
        )
    }

    private var hairlineDivider: some View {
        Rectangle()
            .fill(theme.hairline)
            .frame(width: 1, height: 17)
    }
}

// MARK: - Post-Edit Review & Multi-Turn Iteration Floating Bar

struct EditResultReviewBar: View {
    @ObservedObject var store: EngineStore
    let item: GalleryItem
    let theme: InstrumentTheme

    var body: some View {
        HStack(spacing: 10) {
            HStack(spacing: 6) {
                Circle()
                    .fill(theme.sage)
                    .frame(width: 6.5, height: 6.5)

                Text(
                    (item.maskUsed == true)
                        ? store.L("局部重绘完成", "Masked Edit")
                        : store.L("编辑完成", "Edited")
                )
                .font(.system(size: 11.5, weight: .semibold))
                .foregroundStyle(theme.inkPrimary)

                Text(String(format: "%.1fs", item.telemetry.totalSeconds))
                    .font(.system(size: 11, weight: .medium, design: .monospaced))
                    .monospacedDigit()
                    .foregroundStyle(theme.inkSecondary)

                if item.telemetry.prefixCacheHit {
                    Text("Prefix-KV")
                        .font(.system(size: 10, weight: .semibold, design: .monospaced))
                        .foregroundStyle(theme.sage)
                        .padding(.horizontal, 6)
                        .padding(.vertical, 2)
                        .background(theme.sage.opacity(0.12))
                        .clipShape(Capsule())
                }
            }

            Rectangle().fill(theme.hairline).frame(width: 1, height: 16)

            // Press-and-Hold Before/After Compare Pill
            if store.editBeforeCompareImage != nil {
                HStack(spacing: 5) {
                    Image(systemName: store.isComparingBefore ? "eye.fill" : "eye")
                        .font(.system(size: 11, weight: .medium))
                    Text(store.isComparingBefore ? store.L("原图", "Original") : store.L("按住对比原图", "Hold: Original"))
                        .font(.system(size: 11.5, weight: .medium))
                }
                .foregroundStyle(store.isComparingBefore ? theme.terracotta : theme.inkPrimary)
                .padding(.horizontal, 10)
                .frame(height: 27)
                .background(store.isComparingBefore ? theme.terracotta.opacity(0.12) : theme.well)
                .clipShape(RoundedRectangle(cornerRadius: 7.5, style: .continuous))
                .overlay(
                    RoundedRectangle(cornerRadius: 7.5, style: .continuous)
                        .strokeBorder(store.isComparingBefore ? theme.terracotta.opacity(0.32) : theme.hairline, lineWidth: 0.75)
                )
                .pointingHandCursor()
                .gesture(
                    DragGesture(minimumDistance: 0)
                        .onChanged { _ in
                            if !store.isComparingBefore {
                                store.isComparingBefore = true
                            }
                        }
                        .onEnded { _ in
                            store.isComparingBefore = false
                        }
                )
            }

            AtelierSecondaryButton(
                title: store.L("微调标注", "Refine Mask"),
                symbol: "paintbrush.pointed",
                theme: theme,
                compact: true
            ) {
                store.returnToEditCanvas()
            }

            AtelierPrimaryButton(
                title: store.L("继续编辑此图", "Edit Result"),
                symbol: "arrow.right",
                theme: theme,
                height: 28
            ) {
                store.promoteActiveResultToEditSource()
            }
        }
        .padding(.horizontal, 12)
        .padding(.vertical, 5)
        .background(theme.surfaceElevated)
        .clipShape(RoundedRectangle(cornerRadius: 12.5, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: 12.5, style: .continuous)
                .strokeBorder(theme.hairlineStrong, lineWidth: 0.8)
        )
        .shadow(
            color: .black.opacity(theme.isDark ? 0.34 : 0.06),
            radius: 12,
            y: 3
        )
    }
}

// MARK: - AI Auto-Mask Popover (Qwen3-VL Object Grounding)

struct AutoMaskPopoverView: View {
    @ObservedObject var store: EngineStore
    let theme: InstrumentTheme

    private var quickChips: [(zh: String, en: String)] {
        [
            ("主体人物", "main subject"),
            ("外套", "jacket"),
            ("背景", "background"),
            ("文字", "text"),
            ("天空", "sky")
        ]
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            VStack(alignment: .leading, spacing: 3) {
                Text(store.L("AI 智能选区", "AI Auto-Mask"))
                    .font(.system(size: 13.5, weight: .semibold))
                    .foregroundStyle(theme.inkPrimary)
                Text(store.L("输入想要修改的物体，Qwen3-VL 自动定位并生成可微调的遮罩。", "Describe an object — Qwen3-VL locates it and paints an editable mask."))
                    .font(.system(size: 11.5))
                    .foregroundStyle(theme.inkSecondary)
                    .fixedSize(horizontal: false, vertical: true)
            }

            TextField(
                store.L("例如：外套、茶杯、画面中央的光缝…", "e.g., leather jacket, coffee cup, sky..."),
                text: $store.autoMaskQuery
            )
            .textFieldStyle(.plain)
            .font(.system(size: 12.5))
            .foregroundStyle(theme.inkPrimary)
            .padding(.horizontal, 10)
            .frame(height: 33)
            .background(theme.well)
            .clipShape(RoundedRectangle(cornerRadius: 8.5, style: .continuous))
            .overlay(
                RoundedRectangle(cornerRadius: 8.5, style: .continuous)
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
                    .padding(.horizontal, 8)
                    .padding(.vertical, 4)
                    .background(theme.well)
                    .clipShape(Capsule())
                    .overlay(Capsule().strokeBorder(theme.hairline, lineWidth: 0.7))
                    .pointingHandCursor()
                }
            }

            HStack {
                Spacer()
                AtelierPrimaryButton(
                    title: store.L("定位并生成选区", "Locate Region"),
                    symbol: "viewfinder",
                    theme: theme,
                    isBusy: store.isRunningAutoMask,
                    disabled: store.autoMaskQuery.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty,
                    height: 31
                ) {
                    store.runAutoMask()
                }
            }
        }
        .padding(16)
        .frame(width: 300)
        .background(theme.surfaceElevated)
    }
}

// MARK: - Edit Fine-Tune Popover (Strength & Mask Feather)

struct EditFineTunePopoverView: View {
    @ObservedObject var store: EngineStore
    let theme: InstrumentTheme

    var body: some View {
        VStack(alignment: .leading, spacing: 16) {
            Text(store.L("编辑精调参数", "Edit Fine-Tuning"))
                .font(.system(size: 13.5, weight: .semibold))
                .foregroundStyle(theme.inkPrimary)

            VStack(alignment: .leading, spacing: 6) {
                HStack {
                    Text(store.L("重绘强度", "Denoise Strength"))
                        .font(.system(size: 12, weight: .medium))
                        .foregroundStyle(theme.inkPrimary)
                    Spacer()
                    Text(String(format: "%.2f", store.editStrength))
                        .font(.system(size: 11.5, weight: .semibold, design: .monospaced))
                        .monospacedDigit()
                        .foregroundStyle(theme.terracotta)
                }
                AtelierPrecisionSlider(
                    value: $store.editStrength,
                    range: 0.25...1.00,
                    step: 0.05,
                    accentColor: theme.terracotta,
                    theme: theme
                )
                Text(store.L("1.00 完全按指令重绘；调低可更贴近原图笔触与色调。", "1.00 full edit; lower values stay closer to source texture."))
                    .font(.system(size: 10.5))
                    .foregroundStyle(theme.inkTertiary)
            }

            Rectangle().fill(theme.hairline).frame(height: 1)

            VStack(alignment: .leading, spacing: 6) {
                HStack {
                    Text(store.L("遮罩边缘羽化", "Mask Edge Feather"))
                        .font(.system(size: 12, weight: .medium))
                        .foregroundStyle(theme.inkPrimary)
                    Spacer()
                    Text("\(store.editMaskFeather) px")
                        .font(.system(size: 11.5, weight: .semibold, design: .monospaced))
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
                    accentColor: theme.terracotta,
                    theme: theme
                )
                Text(store.L("柔化局部标注边界，使融合更自然无接缝。", "Softens mask boundaries for seamless local compositing."))
                    .font(.system(size: 10.5))
                    .foregroundStyle(theme.inkTertiary)
            }
        }
        .padding(16)
        .frame(width: 268)
        .background(theme.surfaceElevated)
    }
}

// MARK: - Pure-SwiftUI Leica / Braun Precision Slider & Snapshot-Safe Drop Modifier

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
            let knobSize: CGFloat = (isDragging || isHovering) ? 13 : 11.5
            let usableW = max(trackW - knobSize, 1)
            let fillW = knobSize * 0.5 + CGFloat(fraction) * usableW

            ZStack(alignment: .leading) {
                Capsule()
                    .fill(theme.well)
                    .frame(height: 3.5)
                    .overlay(
                        Capsule()
                            .strokeBorder(theme.hairlineStrong.opacity(0.75), lineWidth: 0.5)
                    )

                Capsule()
                    .fill(accentColor)
                    .frame(width: max(3.5, fillW), height: 3.5)

                Circle()
                    .fill(theme.surfaceElevated)
                    .frame(width: knobSize, height: knobSize)
                    .overlay(
                        Circle()
                            .strokeBorder(
                                isDragging ? accentColor : theme.hairlineStrong,
                                lineWidth: isDragging ? 1.4 : 0.9
                            )
                    )
                    .shadow(
                        color: .black.opacity(theme.isDark ? 0.36 : 0.14),
                        radius: isDragging ? 3.5 : 2.0,
                        y: 1
                    )
                    .offset(x: CGFloat(fraction) * usableW)
            }
            .frame(height: 18)
            .contentShape(Rectangle())
            .gesture(
                DragGesture(minimumDistance: 0)
                    .onChanged { drag in
                        isDragging = true
                        let rawFrac = min(max((drag.location.x - knobSize * 0.5) / usableW, 0.0), 1.0)
                        let rawVal = range.lowerBound + Double(rawFrac) * (range.upperBound - range.lowerBound)
                        let stepped: Double
                        if step > 0 {
                            stepped = (rawVal / step).rounded() * step
                        } else {
                            stepped = rawVal
                        }
                        value = min(max(stepped, range.lowerBound), range.upperBound)
                    }
                    .onEnded { _ in
                        isDragging = false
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
    let onDropProviders: ([NSItemProvider]) -> Bool

    func body(content: Content) -> some View {
        if isSnapshotRendering {
            content
        } else {
            content.onDrop(of: [.fileURL], isTargeted: $isTargeted, perform: onDropProviders)
        }
    }
}
