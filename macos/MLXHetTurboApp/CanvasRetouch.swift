import SwiftUI
import CoreImage
import ImageIO
import UniformTypeIdentifiers
import Vision

private struct RetouchGrade: Equatable, Sendable {
    var exposure = 0.0
    var hue = 0.0
    var saturation = 0.0
}

private struct RetouchMask: Sendable {
    var base: CGImage?
    var operations: [MaskAnnotationOp] = []

    func raster(width: Int, height: Int) -> CGImage? {
        EngineStore.compositeMask(width: width, height: height, base: base, operations: operations)
    }
}

// Decode and run Vision away from the UI thread. The editor and local model use a
// bounded preview. Final compositing always happens on the original pixel grid.
actor RetouchIO {
    static let shared = RetouchIO()
    private let context = CIContext(options: [.cacheIntermediates: false])

    func png(_ image: CGImage) throws -> String {
        let data = NSMutableData()
        guard let writer = CGImageDestinationCreateWithData(data, UTType.png.identifier as CFString, 1, nil)
        else { throw CocoaError(.fileWriteUnknown) }
        CGImageDestinationAddImage(writer, image, nil)
        guard CGImageDestinationFinalize(writer) else { throw CocoaError(.fileWriteUnknown) }
        return data.base64EncodedString()
    }

    func source(_ url: URL) throws -> CGImage {
        let options: [CFString: Any] = [kCGImageSourceCreateThumbnailFromImageAlways: true,
                                        kCGImageSourceThumbnailMaxPixelSize: 1536,
                                        kCGImageSourceShouldCacheImmediately: true]
        guard let src = CGImageSourceCreateWithURL(url as CFURL, nil),
              let image = CGImageSourceCreateThumbnailAtIndex(src, 0, options as CFDictionary)
        else { throw CocoaError(.fileReadCorruptFile) }
        return image
    }

    func selectSubject(_ image: CGImage, at point: NormalizedPoint?) throws -> CGImage? {
        let handler = VNImageRequestHandler(cgImage: image)
        let request = VNGenerateForegroundInstanceMaskRequest()
        try handler.perform([request])
        guard let result = request.results?.first else { return nil }
        var instances = result.allInstances
        guard !instances.isEmpty else { return nil }
        if let point {
            let buffer = result.instanceMask
            guard CVPixelBufferGetPixelFormatType(buffer) == kCVPixelFormatType_OneComponent8,
                  CVPixelBufferLockBaseAddress(buffer, .readOnly) == kCVReturnSuccess else { return nil }
            let label: Int
            do {
                defer { CVPixelBufferUnlockBaseAddress(buffer, .readOnly) }
                guard let data = CVPixelBufferGetBaseAddress(buffer) else { return nil }
                let w = CVPixelBufferGetWidth(buffer), h = CVPixelBufferGetHeight(buffer)
                let x = min(w - 1, Int(point.x * Double(w))), y = min(h - 1, Int(point.y * Double(h)))
                label = Int(data.load(fromByteOffset: y * CVPixelBufferGetBytesPerRow(buffer) + x, as: UInt8.self))
            }
            guard label > 0, result.allInstances.contains(label) else { return nil }
            instances = IndexSet(integer: label)
        }
        let mask = try result.generateScaledMaskForImage(forInstances: instances, from: handler)
        let ci = CIImage(cvPixelBuffer: mask)
        return context.createCGImage(ci, from: ci.extent, format: .L8, colorSpace: CGColorSpaceCreateDeviceGray())
    }

    private func blend(_ original: CIImage, selection: CGImage, grade: RetouchGrade,
                       replacement: CIImage?, feather: Double) -> CIImage {
        let area = original.extent
        var mask = CIImage(cgImage: selection, options: [.colorSpace: NSNull()])
        if feather > 0 {
            mask = mask.clampedToExtent().applyingGaussianBlur(sigma: feather).cropped(to: area)
        }
        let adjusted: CIImage
        if let replacement {
            let scale = CGAffineTransform(scaleX: area.width / replacement.extent.width,
                                          y: area.height / replacement.extent.height)
            adjusted = replacement.clampedToExtent().transformed(by: scale).cropped(to: area)
        } else {
            adjusted = original.applyingFilter("CIExposureAdjust", parameters: [kCIInputEVKey: grade.exposure])
                .applyingFilter("CIHueAdjust", parameters: [kCIInputAngleKey: grade.hue * Double.pi / 180])
                .applyingFilter("CIColorControls", parameters: [kCIInputSaturationKey: 1 + grade.saturation])
        }
        return adjusted.applyingFilter("CIBlendWithMask", parameters: [
            kCIInputBackgroundImageKey: original, kCIInputMaskImageKey: mask
        ]).cropped(to: area)
    }

    fileprivate func preview(_ original: CGImage, mask: CGImage, grade: RetouchGrade, feather: Double) -> CGImage? {
        guard !Task.isCancelled else { return nil }
        let output = blend(CIImage(cgImage: original), selection: mask, grade: grade, replacement: nil, feather: feather)
        return context.createCGImage(output, from: output.extent)
    }

    fileprivate func save(_ source: URL, to target: URL, selection: RetouchMask, grade: RetouchGrade,
                          edit: URL?, feather: Double) throws {
        guard let original = CIImage(contentsOf: source),
              let mask = selection.raster(width: Int(original.extent.width), height: Int(original.extent.height))
        else { throw CocoaError(.fileReadCorruptFile) }
        let generated = edit.flatMap { CIImage(contentsOf: $0) }
        if edit != nil && generated == nil { throw CocoaError(.fileReadCorruptFile) }
        let output = blend(original, selection: mask, grade: grade, replacement: generated, feather: feather)
        let rgb = original.colorSpace.flatMap { $0.model == .rgb ? $0 : nil } ?? CGColorSpaceCreateDeviceRGB()
        try context.writePNGRepresentation(of: output, to: target, format: .RGBA8, colorSpace: rgb)
    }
}

private enum RetouchTool: CaseIterable {
    case subject, brush, eraser, box
    var icon: String {
        switch self {
        case .subject: "cursorarrow.rays"
        case .brush: "paintbrush.pointed"
        case .eraser: "eraser"
        case .box: "rectangle.dashed"
        }
    }
    func title(_ language: AppLanguage) -> String {
        switch self {
        case .subject: language.tr("点选主体", "Subject")
        case .brush: language.tr("画笔", "Brush")
        case .eraser: language.tr("橡皮", "Eraser")
        case .box: language.tr("框选", "Box")
        }
    }
}

private struct RetouchSurface: View {
    let source: CGImage
    let mask: CGImage?
    let result: CGImage?
    let tool: RetouchTool
    let diameter: CGFloat
    let showSelection: Bool
    let add: (MaskAnnotationOp) -> Void
    let pick: (NormalizedPoint) -> Void

    @State private var hover: CGPoint?
    @State private var points: [NormalizedPoint] = []

    var body: some View {
        GeometryReader { geo in
            let scale = min(geo.size.width / CGFloat(source.width), geo.size.height / CGFloat(source.height))
            let size = CGSize(width: CGFloat(source.width) * scale, height: CGFloat(source.height) * scale)
            let width = max(size.width, size.height) * diameter
            ZStack {
                Image(decorative: result ?? source, scale: 1)
                    .resizable().interpolation(.high)
                if showSelection || !points.isEmpty {
                    Color(hex: 0xF33059).opacity(0.44)
                        .mask { overlay(width: width).luminanceToAlpha() }
                }
                if let hover, tool == .brush || tool == .eraser {
                    Circle().stroke(.white, lineWidth: 1.25)
                        .shadow(color: .black.opacity(0.75), radius: 1)
                        .frame(width: width, height: width)
                        .position(hover)
                }
            }
            .frame(width: size.width, height: size.height)
            .clipped()
            .contentShape(Rectangle())
            .onContinuousHover { state in
                if case let .active(point) = state { hover = point } else { hover = nil }
            }
            .gesture(DragGesture(minimumDistance: 0)
                .onChanged { sample in
                    let point = normalized(sample.location, in: size)
                    if points.last != point { points.append(point) }
                }
                .onEnded { sample in
                    defer { points.removeAll(keepingCapacity: true) }
                    let end = normalized(sample.location, in: size)
                    guard let first = points.first else { return }
                    if tool == .subject {
                        pick(end)
                    } else if tool == .box {
                        let box = NormalizedRect(x: min(first.x, end.x), y: min(first.y, end.y),
                                                 width: abs(first.x - end.x), height: abs(first.y - end.y))
                        if box.width > 0 && box.height > 0 { add(.init(kind: .box(rect: box, isEraser: false))) }
                    } else {
                        if points.last != end { points.append(end) }
                        add(.init(kind: .stroke(points: points, diameterFraction: diameter, isEraser: tool == .eraser)))
                    }
                })
            .shadow(color: .black.opacity(0.09), radius: 8, y: 3)
            .frame(maxWidth: .infinity, maxHeight: .infinity)
        }
    }

    private func normalized(_ p: CGPoint, in size: CGSize) -> NormalizedPoint {
        NormalizedPoint(x: min(1, max(0, p.x / size.width)), y: min(1, max(0, p.y / size.height)))
    }

    private func overlay(width: CGFloat) -> some View {
        Canvas { context, size in
            if let mask {
                context.draw(Image(decorative: mask, scale: 1), in: CGRect(origin: .zero, size: size))
            }
            guard let start = points.first, let end = points.last, tool != .subject else { return }
            func pixel(_ p: NormalizedPoint) -> CGPoint {
                CGPoint(x: p.x * size.width, y: p.y * size.height)
            }
            let color: GraphicsContext.Shading = .color(tool == .eraser ? .black : .white)
            if tool == .box {
                let a = pixel(start), b = pixel(end)
                context.fill(Path(CGRect(x: min(a.x, b.x), y: min(a.y, b.y),
                                         width: abs(a.x - b.x), height: abs(a.y - b.y))), with: color)
            } else if points.count == 1 {
                let box = CGRect(origin: pixel(start), size: .zero).insetBy(dx: -width / 2, dy: -width / 2)
                context.fill(Path(ellipseIn: box), with: color)
            } else {
                var path = Path()
                path.move(to: pixel(start))
                for point in points.dropFirst() { path.addLine(to: pixel(point)) }
                context.stroke(path, with: color, style: StrokeStyle(lineWidth: width, lineCap: .round, lineJoin: .round))
            }
        }
    }
}

struct CanvasRetouch: View {
    @ObservedObject var store: EngineStore
    @ObservedObject var board: DesignBoard
    let frame: DesignFrame

    @Environment(\.dismiss) private var dismiss
    @Environment(\.colorScheme) private var scheme
    private enum Field { case object, instruction }
    @FocusState private var field: Field?
    @State private var source: CGImage?
    @State private var mask: CGImage?
    @State private var revision = 0
    @State private var selection = RetouchMask()
    @State private var undo: [RetouchMask] = []
    @State private var redo: [RetouchMask] = []
    @State private var tool: RetouchTool = .brush
    @State private var size = 5.0
    @State private var feather = 4.0
    @State private var grade = RetouchGrade()
    @State private var rendered: CGImage?
    @State private var showMask = true
    @State private var inpaint = false
    @State private var query = ""
    @State private var prompt = ""
    @State private var locating = false
    @State private var saving = false
    @State private var message: String?

    private func L(_ zh: String, _ en: String) -> String { store.L(zh, en) }
    private var theme: InstrumentTheme { InstrumentTheme(colorScheme: scheme, accent: store.accentTheme) }
    private var busy: Bool { locating || saving }
    private var preparing: Bool { store.isStartingServer || store.isBootstrappingRuntime || store.isMutatingModel }
    private var instruction: String { prompt.trimmingCharacters(in: .whitespacesAndNewlines) }
    private var objectName: String { query.trimmingCharacters(in: .whitespacesAndNewlines) }
    private var modelReady: Bool {
        store.retouchModel?.downloaded == true && store.isServerOnline && !preparing && !store.isBusyGenerating
    }
    private var canApply: Bool {
        guard !busy, mask != nil, board.progress == nil, !board.readOnly else { return false }
        if inpaint { return modelReady && !instruction.isEmpty && instruction.count <= 4000 }
        return grade != RetouchGrade()
    }

    var body: some View {
        let available = NSScreen.main?.visibleFrame.size ?? CGSize(width: 1280, height: 800)
        VStack(spacing: 0) {
            HStack(spacing: 12) {
                Text(L("局部修改", "Retouch")).font(.system(size: 14, weight: .semibold))
                Text(frame.title).lineLimit(1).truncationMode(.middle).foregroundStyle(theme.boardMuted)
                Spacer()
                Text("\(frame.width) × \(frame.height)").monospacedDigit().foregroundStyle(theme.boardMuted)
                Button { dismiss() } label: {
                    Image(systemName: "xmark").fontWeight(.medium).frame(width: 28, height: 28)
                }
                .buttonStyle(CanvasToolStyle(theme: theme))
                .keyboardShortcut(.cancelAction)
                .help(saving ? L("返回画布，继续处理", "Continue in background") : L("关闭", "Close"))
            }.padding(.horizontal, 18).frame(height: 52)
            theme.boardRule.frame(height: 1)
            HStack(spacing: 0) {
                VStack(spacing: 14) {
                    tools
                    if let source {
                        RetouchSurface(source: source, mask: mask, result: inpaint ? nil : rendered, tool: tool,
                                       diameter: size / 100, showSelection: showMask, add: add, pick: { pick($0) })
                            .allowsHitTesting(!busy)
                    } else {
                        Spacer()
                        if message == nil { ProgressView().controlSize(.small) }
                        Spacer()
                    }
                    selectionControls
                }
                .padding(18).frame(maxWidth: .infinity, maxHeight: .infinity)
                .background(theme.boardDesk)
                .disabled(busy)
                inspector.frame(width: 282)
            }
        }
        .frame(width: max(840, min(1060, available.width - 64)),
               height: max(460, min(682, available.height - 94)))
        .font(.system(size: 12.5))
        .foregroundStyle(theme.boardInk)
        .background(theme.boardPaper)
        .task {
            guard let asset = frame.asset else { return }
            do { source = try await RetouchIO.shared.source(board.assetURL(asset)) }
            catch { message = error.localizedDescription }
        }
        .task(id: revision) {
            guard !inpaint, let source, let mask, grade != RetouchGrade() else { rendered = nil; return }
            let image = await RetouchIO.shared.preview(source, mask: mask, grade: grade,
                feather: feather * Double(max(source.width, source.height)) / Double(max(frame.width, frame.height)))
            if !Task.isCancelled { rendered = image }
        }
        .onChange(of: grade) { _, value in showMask = value == RetouchGrade(); revision += 1 }
        .onChange(of: feather) { _, _ in revision += 1 }
        .onChange(of: inpaint) { _, new in showMask = new || grade == RetouchGrade(); revision += 1 }
    }

    private var tools: some View {
        HStack(spacing: 2) {
            ForEach(RetouchTool.allCases, id: \.self) { item in
                let active = item == tool
                Button { tool = item; field = nil; showMask = true } label: {
                    HStack(spacing: 5) {
                        Image(systemName: item.icon).font(.system(size: 13))
                        Text(item.title(store.language)).font(.system(size: 12, weight: .medium))
                    }
                    .padding(.horizontal, 9).frame(height: 30)
                    .foregroundStyle(active ? theme.boardPaper : theme.boardInk)
                    .background(active ? theme.boardInk : Color.clear, in: RoundedRectangle(cornerRadius: 9))
                }
                .buttonStyle(CanvasToolStyle(theme: theme, highlight: !active))
                .accessibilityAddTraits(active ? .isSelected : [])
            }
            Divider().frame(height: 16).padding(.horizontal, 3)
            icon("arrow.uturn.backward", L("撤销选区  ⌘Z", "Undo selection  ⌘Z")) { restore(forward: false) }
                .disabled(undo.isEmpty)
                .keyboardShortcut(field == nil ? KeyboardShortcut("z") : nil)
            icon("arrow.uturn.forward", L("重做选区  ⇧⌘Z", "Redo selection  ⇧⌘Z")) { restore(forward: true) }
                .disabled(redo.isEmpty)
                .keyboardShortcut(field == nil ? KeyboardShortcut("z", modifiers: [.command, .shift]) : nil)
        }
        .fixedSize().canvasPlate(theme)
    }

    private func icon(_ symbol: String, _ title: String, action: @escaping () -> Void) -> some View {
        Button(action: action) {
            Image(systemName: symbol).frame(width: 30, height: 30)
        }.buttonStyle(CanvasToolStyle(theme: theme)).accessibilityLabel(title).help(title)
    }

    private var selectionControls: some View {
        HStack(spacing: 6) {
            if tool == .subject || tool == .box {
                if tool == .subject {
                    Button { pick(nil) } label: {
                        Label(L("选取全部主体", "Select all subjects"), systemImage: "person.crop.rectangle")
                            .padding(.horizontal, 10).frame(height: 28)
                            .background(theme.boardPaper, in: Capsule())
                    }
                    .disabled(source == nil)
                    Text(L("或点选单个主体", "or click one")).foregroundStyle(theme.boardMuted)
                } else {
                    Text(L("拖动画出矩形选区", "Drag to add a rectangle")).foregroundStyle(theme.boardMuted)
                }
            } else {
                Text(L("笔径", "Size")).foregroundStyle(theme.boardMuted)
                Slider(value: $size, in: 0.5...25)
                    .controlSize(.small).tint(theme.boardInk).frame(maxWidth: 146)
                Text("\(max(2, Int(size * Double(max(frame.width, frame.height)) / 100))) px")
                    .font(.system(size: 11.5)).monospacedDigit().frame(width: 56)
            }
            Spacer(minLength: 4)
            icon(showMask ? "eye" : "eye.slash", L("显示或隐藏选区", "Toggle selection")) { showMask.toggle() }
                .disabled(mask == nil)
            Button(L("全选", "All")) {
                replace(RetouchMask(operations: [.init(kind: .invert)]))
            }
            .disabled(source == nil)
            .keyboardShortcut(field == nil ? KeyboardShortcut("a") : nil)
            Button(L("反选", "Invert")) { add(.init(kind: .invert)) }
                .disabled(mask == nil)
            Button(L("清空", "Clear")) { replace(RetouchMask()) }
                .disabled(mask == nil)
        }
        .buttonStyle(CanvasToolStyle(theme: theme))
        .frame(height: 32)
    }

    private var inspector: some View {
        VStack(alignment: .leading, spacing: 14) {
            ScrollView {
                VStack(alignment: .leading, spacing: 18) {
                    HStack(spacing: 2) {
                        tab(false, L("局部调色", "Adjust"))
                        tab(true, L("指令重绘", "Inpaint"))
                    }.padding(3).background(theme.boardField, in: Capsule())
                    if inpaint {
                        promptForm
                    } else {
                        HStack {
                            Text(L("颜色", "Color")).fontWeight(.semibold)
                            Spacer()
                            Button(L("重置", "Reset")) { grade = RetouchGrade() }
                                .buttonStyle(CanvasToolStyle(theme: theme)).disabled(grade == RetouchGrade())
                        }
                        adjustment(L("色相", "Hue"), $grade.hue, -180...180, "°")
                        adjustment(L("饱和度", "Saturation"), $grade.saturation, -1...1, "%")
                        adjustment(L("曝光", "Exposure"), $grade.exposure, -2...2, " EV")
                    }
                    theme.boardRule.frame(height: 1)
                    adjustment(L("边缘羽化", "Feather"), $feather, 0...24, " px")
                    Text(L("在原始底图上修改。裁剪、旋转和文字会保留到新版本。", "Edit the base image. Cropping, rotation and text carry over to the new version."))
                        .foregroundStyle(theme.boardMuted).font(.system(size: 11.5)).lineSpacing(3)
                        .fixedSize(horizontal: false, vertical: true)
                }
                .disabled(busy)
                .padding(.vertical, 2)
            }
            if let message {
                Text(message).font(.system(size: 12)).foregroundStyle(.red)
                    .lineLimit(4).help(message).textSelection(.enabled)
            }
            if locating || saving {
                HStack {
                    ProgressView().controlSize(.small)
                    Text(locating ? L("正在定位主体…", "Locating subject…") : L("正在创建新版本…", "Creating a version…"))
                }.padding(.bottom, 8)
            } else {
                if mask == nil {
                    Text(L("先在图上选取要修改的区域", "Select an area on the image first"))
                        .foregroundStyle(theme.boardMuted).font(.system(size: 11.5))
                }
                Button { apply() } label: {
                    HStack(spacing: 7) {
                        Image(systemName: "square.on.square")
                        Text(L("创建新版本", "Create version")).fontWeight(.semibold)
                        Spacer()
                        Text("⌘↩").opacity(0.65)
                    }
                    .padding(.horizontal, 16).frame(height: 38)
                    .foregroundStyle(theme.boardPaper).background(theme.boardInk, in: Capsule())
                }
                .keyboardShortcut(.return, modifiers: .command)
                .buttonStyle(CanvasToolStyle(theme: theme, radius: 19))
                .disabled(!canApply)
            }
        }.padding(18)
    }

    private func tab(_ editing: Bool, _ title: String) -> some View {
        let active = editing == inpaint
        return Button { inpaint = editing; message = nil } label: {
            Text(title).font(.system(size: 12.5, weight: active ? .semibold : .medium))
                .foregroundStyle(active ? theme.boardInk : theme.boardMuted)
                .frame(maxWidth: .infinity).frame(height: 29)
                .background {
                    if active { Capsule().fill(theme.boardLift).shadow(color: theme.boardShadow, radius: 2, y: 1) }
                }
        }
        .buttonStyle(CanvasToolStyle(theme: theme, radius: 14, highlight: !active))
        .accessibilityAddTraits(active ? .isSelected : [])
    }

    private func adjustment(_ label: String, _ value: Binding<Double>, _ range: ClosedRange<Double>, _ suffix: String) -> some View {
        let number = suffix == " EV" ? String(format: "%.2f", value.wrappedValue) :
            String(Int((value.wrappedValue * (suffix == "%" ? 100 : 1)).rounded()))
        return VStack(spacing: 6) {
            HStack {
                Text(label)
                Spacer()
                Text(number + suffix).monospacedDigit().foregroundStyle(theme.boardMuted)
            }
            Slider(value: Binding(get: { value.wrappedValue }, set: { new in
                let precision = suffix == "%" || suffix == " EV" ? 100.0 : 1.0
                value.wrappedValue = (new * precision).rounded() / precision
            }), in: range)
                .controlSize(.small).tint(theme.boardInk).accessibilityLabel(label)
        }
    }

    @ViewBuilder
    private var promptForm: some View {
        if let model = store.retouchModel {
            VStack(alignment: .leading, spacing: 8) {
                Text(model.shortName).fontWeight(.semibold)
                if let progress = store.modelDownloads[model.id] {
                    HStack {
                        ProgressTrackBar(fraction: progress.fraction, tint: theme.boardInk, trackColor: theme.boardField)
                        Text("\(Int(progress.percent))%").monospacedDigit()
                        icon("pause.fill", L("暂停下载", "Pause download")) { store.cancelModelDownload(model.id) }
                    }
                    Text(progress.currentFile).foregroundStyle(theme.boardMuted).lineLimit(1)
                } else if preparing {
                    Text(L("正在准备引擎…", "Preparing engine…"))
                } else if !model.downloaded {
                    Text(L("文字定位和重绘需要下载该模型。点选主体、画笔和调色可离线使用。",
                           "Download for text selection and inpainting. Subject selection, brushes and color work offline."))
                        .font(.system(size: 11.5)).foregroundStyle(theme.boardMuted)
                    CanvasAction(title: L("下载模型", "Download model"), symbol: "arrow.down", theme: theme) {
                        store.downloadModel(model.id)
                    }
                } else if !store.isServerOnline {
                    CanvasAction(title: L("启动本地引擎", "Start local engine"), symbol: "power", theme: theme) {
                        store.startServer()
                    }
                } else if store.isBusyGenerating {
                    Text(L("引擎正在运行其他任务", "Engine is busy")).foregroundStyle(theme.boardMuted)
                }
            }
            if model.capabilities.contains("auto_mask") {
                HStack(spacing: 4) {
                    TextField(L("自动框选，例如咖啡杯", "Locate an object, e.g. cup"), text: $query)
                        .textFieldStyle(.plain).focused($field, equals: .object).onSubmit { locate() }
                    icon("scope", L("自动框选", "Locate object")) { locate() }
                        .disabled(!modelReady || objectName.isEmpty || objectName.count > 256 || source == nil)
                }
                .padding(.leading, 11).padding(.trailing, 4).padding(.vertical, 4)
                .background(theme.boardField, in: RoundedRectangle(cornerRadius: 11))
            }
            TextField(L("描述选区里的变化…", "Describe the change…"), text: $prompt, axis: .vertical)
                .textFieldStyle(.plain).focused($field, equals: .instruction).lineLimit(3...6)
                .padding(11).background(theme.boardField, in: RoundedRectangle(cornerRadius: 11))
            if instruction.count > 4000 { Text(L("最多 4000 个字符", "4,000 characters maximum")).foregroundStyle(.red) }
        } else {
            Text(L("未找到支持局部重绘的模型", "No inpainting model available"))
        }
    }

    private func restore(forward: Bool) {
        guard !busy else { return }
        if forward, let next = redo.popLast() {
            undo.append(selection)
            selection = next
        } else if !forward, let previous = undo.popLast() {
            redo.append(selection)
            selection = previous
        } else { return }
        refreshMask()
    }

    private func refreshMask() {
        guard let source else { return }
        mask = selection.raster(width: source.width, height: source.height)
        showMask = true
        message = nil
        revision += 1
    }

    private func replace(_ next: RetouchMask) {
        undo.append(selection)
        if undo.count > 30 { undo.removeFirst() }
        redo.removeAll()
        selection = next
        refreshMask()
    }

    private func add(_ op: MaskAnnotationOp) {
        guard !busy else { return }
        field = nil
        var next = selection
        next.operations.append(op)
        replace(next)
    }

    private func pick(_ point: NormalizedPoint?) {
        guard let source, !busy else { return }
        field = nil
        locating = true
        message = nil
        Task {
            defer { locating = false }
            do {
                if let found = try await RetouchIO.shared.selectSubject(source, at: point) {
                    replace(RetouchMask(base: found))
                } else {
                    message = L("未识别出主体，请点主体内部或改用画笔。", "Click inside a foreground subject or use the brush.")
                }
            } catch { message = error.localizedDescription }
        }
    }

    private func locate() {
        guard let source, !busy, modelReady, !objectName.isEmpty, objectName.count <= 256 else { return }
        locating = true
        message = nil
        Task {
            defer { locating = false }
            do { replace(RetouchMask(base: try await store.locateCanvasObject(objectName, source: source))) }
            catch { message = error.localizedDescription }
        }
    }

    private func apply() {
        guard canApply, let source, let mask, let asset = frame.asset else { return }
        let original = board.assetURL(asset)
        let title = inpaint ? L("局部重绘", "Inpaint") : L("局部调色", "Color adjustment")
        let overlay = selection
        let softness = feather
        let adjustment = grade
        let command = inpaint ? instruction : nil
        message = nil
        saving = true
        board.progress = title
        Task {
            let output = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString + ".png")
            defer {
                try? FileManager.default.removeItem(at: output)
                board.progress = nil
                saving = false
            }
            do {
                let edit: URL?
                if let command {
                    edit = try await store.inpaintCanvas(command, source: source, mask: mask, feather: Int(softness))
                } else { edit = nil }
                try await RetouchIO.shared.save(original, to: output, selection: overlay, grade: adjustment,
                                                edit: edit, feather: softness)
                try await board.importImage(output, title: title, prompt: command ?? frame.prompt, source: frame)
                dismiss()
            } catch {
                message = error.localizedDescription
                store.showNotice(error.localizedDescription, isError: true)
            }
        }
    }
}
