import AppKit
import SwiftUI
import UniformTypeIdentifiers

struct DesignCanvasView: View {
    @ObservedObject var store: EngineStore
    @ObservedObject var board: DesignBoard
    let theme: InstrumentTheme
    @State private var controls = CanvasControls()
    @State private var panel = true
    @State private var showGallery = false
    @State private var showProjects = false
    @State private var showVersions = false
    @State private var layers = false
    @State private var editor: CanvasEditor?
    @FocusState private var focus: Field?
    @State private var hoveredPhoto: String?
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    enum Field { case prompt, text, project }
    private func L(_ zh: String, _ en: String) -> String { store.L(zh, en) }
    private var untitled: String { L("未命名项目", "Untitled project") }

    var body: some View {
        GeometryReader { proxy in
            HStack(spacing: 0) {
                ZStack {
                    NativeDesignSurface(board: board, controls: controls, theme: theme, language: store.language,
                        importFiles: importFiles, quickEdit: quickEdit, addText: addText, addFrame: blank,
                        export: export, retouch: retouch, crop: crop, compare: compare, pasteImage: pasteImage)
                    CanvasSelection(controls: controls, board: board, theme: theme, language: store.language,
                                    edit: quickEdit, crop: crop, retouch: retouch, compare: compare,
                                    addText: addText, export: export)
                    if board.frames.isEmpty { welcome }
                    VStack(spacing: 0) {
                        header
                        Spacer()
                        HStack {
                            tools
                            Spacer()
                        }
                        Spacer()
                        footer
                    }
                    .padding(16)
                }
                .clipped()
                if panel {
                    inspector
                        .frame(width: min(388, max(318, proxy.size.width * 0.282)))
                        .padding(.trailing, 16)
                        .padding(.top, 6).padding(.bottom, 16)
                        .transition(.move(edge: .trailing).combined(with: .opacity))
                }
            }
            .foregroundStyle(theme.boardInk)
            .font(.system(size: 12, weight: .medium))
            .disabled(board.readOnly)
            .overlay(alignment: .top) {
                if let error = board.error {
                    Text(L("项目无法保存", "Project unavailable") + " · " + error)
                        .padding(12).background(theme.surface, in: RoundedRectangle(cornerRadius: 10))
                }
            }
            .onChange(of: board.layerID) { _, id in
                if id != nil { panel = true; layers = false }
            }
            .onChange(of: board.frames.isEmpty) { _, empty in if empty { layers = false } }
            .onChange(of: board.project.id) { _, _ in layers = false }
            .sheet(item: $editor, onDismiss: activateSurface) { item in
                switch item {
                case .crop(let frame): CanvasCrop(board: board, frame: frame, theme: theme, language: store.language)
                case .retouch(let frame): CanvasRetouch(store: store, board: board, frame: frame)
                case .compare(let pair): CanvasComparison(board: board, pair: pair, theme: theme, language: store.language)
                }
            }
            .onAppear { DispatchQueue.main.async { activateSurface() } }
        }
    }

    private func activateSurface() {
        focus = nil
        if let view = controls.surface { view.window?.makeFirstResponder(view) }
    }

    private func tool(_ name: String, _ help: String, active: Bool = false, disabled: Bool = false,
                      action: @escaping () -> Void) -> some View {
        Button(action: action) {
            Group {
                if name == "textformat.size" { Text(verbatim: "T").font(.system(size: 17, weight: .semibold, design: .serif)) }
                else { PicavinciGlyph(name: name, size: 18, strokeWidth: 1.65) }
            }
                .frame(width: 34, height: 34)
                .foregroundStyle(active ? theme.accentForeground : theme.boardInk)
                .background(active ? theme.accent : Color.clear, in: RoundedRectangle(cornerRadius: 8))
                .contentShape(Rectangle())
        }
        .buttonStyle(CanvasToolStyle(theme: theme))
        .help(help).accessibilityLabel(help).disabled(disabled)
    }

    private var header: some View {
        HStack(spacing: 8) {
            HStack(spacing: 3) {
                tool("folder", L("切换或新建项目", "Open or create project"), disabled: board.progress != nil || board.importing > 0) {
                    showProjects.toggle()
                }
                .popover(isPresented: $showProjects, arrowEdge: .bottom) { projectList }
                TextField(untitled, text: Binding(get: { board.project.name }, set: board.rename))
                    .textFieldStyle(.plain).focused($focus, equals: .project)
                    .help(L("点按重命名", "Click to rename"))
                    .font(.system(size: 12, weight: .semibold)).frame(width: 112)
                    .onSubmit { activateSurface() }
                tool("clock.arrow.circlepath", L("项目版本", "Project versions")) { showVersions.toggle() }
                    .popover(isPresented: $showVersions, arrowEdge: .bottom) {
                        CanvasVersions(board: board, theme: theme, language: store.language)
                    }
                Divider().frame(height: 16)
                tool("arrow.uturn.backward", L("撤销  ⌘Z", "Undo  ⌘Z"), disabled: !board.canUndo) { board.undo() }
                tool("arrow.uturn.forward", L("重做  ⇧⌘Z", "Redo  ⇧⌘Z"), disabled: !board.canRedo) { board.undo(redo: true) }
            }
            .canvasPlate(theme)
            if board.importing > 0 { ProgressView().controlSize(.small) }
            Spacer(minLength: 0)
            if !board.frames.isEmpty {
                tool("square.3.layers.3d", L("图层与变换", "Layers and transforms"), active: panel && layers) {
                    if panel && layers { layers = false }
                    else { panel = true; layers = true; board.layerID = nil }
                }.canvasPlate(theme)
            }
            if !panel {
                tool("sidebar.right", L("显示设计面板", "Show design panel")) { togglePanel() }.canvasPlate(theme)
            }
        }
    }

    private var projectList: some View {
        VStack(spacing: 5) {
            Button {
                showProjects = false
                board.open()
                DispatchQueue.main.async { focus = .project }
            } label: {
                HStack(spacing: 9) {
                    Image(systemName: "plus").frame(width: 16)
                    Text(L("新建项目", "New project"))
                    Spacer()
                }.padding(10)
            }
            Divider()
            ScrollView {
                LazyVStack(spacing: 2) {
                    ForEach(board.projects) { project in
                        Button {
                            showProjects = false
                            board.open(project.id)
                            activateSurface()
                        } label: {
                            HStack(spacing: 9) {
                                PicavinciIcon(symbol: project.id == board.project.id ? .check : .finder, size: 16)
                                Text(project.name.isEmpty ? untitled : project.name).lineLimit(1)
                                Spacer()
                                Text("\(project.frames.count)").monospacedDigit().foregroundStyle(theme.boardMuted)
                            }.padding(10)
                        }
                    }
                }
            }.frame(height: min(310, CGFloat(board.projects.count) * 39))
        }
        .buttonStyle(CanvasToolStyle(theme: theme))
        .font(.system(size: 13, weight: .medium)).foregroundStyle(theme.boardInk)
        .padding(8).frame(width: 264)
    }

    private var tools: some View {
        VStack(spacing: 4) {
            tool("cursorarrow", L("选择  V", "Select  V"), active: !board.hand) { board.hand = false; activateSurface() }
            tool("hand.raised", L("抓手  H · 按住空格临时平移", "Hand  H · Hold Space to pan"), active: board.hand) {
                board.hand = true
                activateSurface()
            }
            Divider().frame(width: 22)
            tool("photo.badge.plus", L("导入图片  ⌘O", "Import images  ⌘O"), action: chooseFiles)
            tool("square.grid.2x2", L("从图库添加", "Add from gallery")) { showGallery.toggle() }
                .popover(isPresented: $showGallery, arrowEdge: .trailing) { gallery }
            tool("viewfinder.rectangular", L("新建空白画板  F", "Blank frame  F"), action: blank)
            tool("textformat.size", L("添加文字  T", "Add text  T"), action: addText)
        }
        .canvasPlate(theme)
    }

    private var footer: some View {
        HStack {
            CanvasZoomBar(controls: controls, language: store.language, theme: theme)
            Spacer()
            if !board.frames.isEmpty {
                HStack(spacing: 5) {
                    Text("\(board.frames.count)").monospacedDigit().padding(.leading, 8)
                    tool("rectangle.3.group", L("按窗口比例整理画板", "Arrange frames to fit the window")) {
                        if let view = controls.surface {
                            board.arrange(in: CGSize(width: view.bounds.width - 156, height: view.bounds.height - 214))
                        }
                    }
                }
                .canvasPlate(theme)
            }
        }
    }

    private var welcome: some View {
        let recent = Array(store.galleryItems.lazy.filter { !$0.isVideo }.prefix(3))
        return VStack(spacing: 0) {
            if recent.isEmpty {
                PicavinciIcon(symbol: .addRef, size: 46, strokeWidth: 1.2)
                    .foregroundStyle(theme.boardMuted)
                    .padding(.bottom, 28)
            } else {
                HStack(spacing: -23) {
                    ForEach(Array(recent.enumerated()), id: \.element.id) { i, item in
                        let side = Double(i) - Double(recent.count - 1) / 2
                        let over = hoveredPhoto == item.id
                        thumbnail(item, size: 119)
                            .padding(4)
                            .background(theme.boardPaper, in: RoundedRectangle(cornerRadius: 12))
                            .shadow(color: theme.boardShadow, radius: 10, y: 6)
                            .shadow(color: theme.boardShadow, radius: 2, y: 1)
                            .rotationEffect(.degrees(over && !reduceMotion ? 0 : side * 11))
                            .offset(y: abs(side) * 12 - (over && !reduceMotion ? 10 : 0))
                            .scaleEffect(over && !reduceMotion ? 1.055 : 1)
                            .zIndex(over ? 3 : 1 - abs(side))
                            .onHover { inside in
                                if inside { hoveredPhoto = item.id }
                                else if hoveredPhoto == item.id { hoveredPhoto = nil }
                            }
                            .animation(reduceMotion ? nil : DS.Motion.tabSpring, value: over)
                    }
                }
                .padding(.bottom, 47)
            }
            Text(L("从一张图开始", "Start with an image"))
                .font(.system(size: 24, weight: .semibold)).tracking(-0.5)
            Text(panel ? L("拖入图片，或在右侧描述你的想法", "Drop an image here or describe a design on the right")
                       : L("将图片拖到画布上", "Drop an image on the canvas"))
                .font(.system(size: 13, weight: .regular))
                .foregroundStyle(theme.boardMuted).padding(.top, 9)
            HStack(spacing: 10) {
                CanvasAction(title: L("导入图片", "Import images"), symbol: "photo", theme: theme,
                             primary: true, height: 37, action: chooseFiles)
                CanvasAction(title: L("新建画板", "New frame"), symbol: "plus", theme: theme, height: 37, action: blank)
            }.padding(.top, 22)
        }
        .padding(.leading, 20)
    }

    private func thumbnail(_ item: GalleryItem, size: CGFloat) -> some View {
        Button {
            showGallery = false
            store.addToDesignBoard(item)
            activateSurface()
        } label: {
            theme.boardField.frame(width: size, height: size)
                .overlay {
                    if let image = store.cachedThumbnail(for: item) {
                        Image(nsImage: image).resizable().scaledToFill()
                    }
                }.clipShape(RoundedRectangle(cornerRadius: 8))
        }
        .buttonStyle(TactilePressButtonStyle()).pointingHandCursor()
        .onAppear { store.requestThumbnail(for: item) }
        .help(L("添加到画布", "Add to canvas"))
    }

    private var gallery: some View {
        ScrollView {
            LazyVGrid(columns: Array(repeating: GridItem(.fixed(86)), count: 3)) {
                ForEach(store.galleryItems.filter { !$0.isVideo }) { item in thumbnail(item, size: 86) }
            }
        }
        .overlay {
            if !store.galleryItems.contains(where: { !$0.isVideo }) {
                Text(L("图库暂无图片", "No images in gallery"))
            }
        }
        .padding(12).frame(width: 308, height: 340)
    }

    private var inspector: some View {
        VStack(spacing: 0) {
            HStack(spacing: 8) {
                Text(layers ? L("图层", "Layers") : (board.selectedLayer == nil
                     ? L("设计助手", "Design assistant") : L("文字图层", "Text layer")))
                    .font(.system(size: 16, weight: .semibold))
                Spacer()
                if layers {
                    Button {
                        layers = false
                        activateSurface()
                    } label: {
                        Label(L("设计助手", "Design assistant"), systemImage: "arrow.uturn.left")
                            .padding(.horizontal, 10).frame(height: 28).background(theme.boardField, in: Capsule())
                    }.buttonStyle(CanvasToolStyle(theme: theme, radius: 14))
                } else if board.selectedLayer != nil {
                    Button {
                        board.layerID = nil
                        activateSurface()
                    } label: {
                        Text(L("完成", "Done")).padding(.horizontal, 12).frame(height: 28)
                            .background(theme.boardField, in: Capsule())
                    }.buttonStyle(CanvasToolStyle(theme: theme, radius: 14))
                }
                tool("sidebar.right", L("收起面板", "Hide panel")) { togglePanel() }
            }
            .padding(.leading, 21).padding(.trailing, 12).frame(height: 58)
            if layers {
                CanvasLayers(board: board, theme: theme, language: store.language, controls: controls, activate: activateSurface)
            } else {
                assistantContent
            }
        }
        .clipShape(RoundedRectangle(cornerRadius: 22, style: .continuous))
        .canvasPaper(theme, radius: 22)
    }

    @ViewBuilder private var assistantContent: some View {
        ScrollViewReader { reader in
            ScrollView {
                LazyVStack(alignment: .leading, spacing: 8) {
                    if let layer = board.selectedLayer {
                        textInspector(layer).padding(.horizontal, 8)
                    } else if board.frames.isEmpty {
                        CanvasExamples(theme: theme, language: store.language, activeBrief: board.draft, activeRatio: board.ratio) { brief, ratio in
                            board.draft = brief
                            board.ratio = ratio
                            focus = .prompt
                        }
                    } else {
                        ForEach(board.frames.filter { !$0.isHidden }) { frame in historyRow(frame).id(frame.id) }
                    }
                }
                .padding(.horizontal, 13).padding(.vertical, 6)
                .frame(maxWidth: .infinity, alignment: .leading)
            }
            .scrollIndicators(.hidden)
            .onChange(of: board.selection) { _, id in
                if let id { withAnimation(reduceMotion ? nil : DS.Motion.quickSpring) { reader.scrollTo(id) } }
            }
        }
        if board.selectedLayer == nil {
            CanvasComposer(store: store, board: board, theme: theme, focus: $focus)
        }
    }

    private func historyRow(_ frame: DesignFrame) -> some View {
        let active = board.selectionIDs.contains(frame.id)
        let single = active && board.additional.isEmpty
        return VStack(alignment: .leading, spacing: 0) {
            Button {
                board.select(frame.id)
                controls.surface?.fit(frame)
                activateSurface()
            } label: {
                HStack(spacing: 12) {
                    CanvasThumb(frame: frame, board: board, theme: theme, side: 52)
                    VStack(alignment: .leading, spacing: 5) {
                        Text(frame.title).font(.system(size: 13, weight: .medium)).lineLimit(1)
                        Text("\(String(Int(frame.exportSize.width))) × \(String(Int(frame.exportSize.height)))")
                            .font(.system(size: 11.5).monospacedDigit()).foregroundStyle(theme.boardMuted)
                    }
                    Spacer()
                    PicavinciIcon(symbol: .expand, size: 15).foregroundStyle(theme.boardMuted)
                }.padding(10)
            }
            .buttonStyle(CanvasToolStyle(theme: theme, radius: 14))
            .help(L("在画布上定位", "Focus on canvas"))
            if single && !frame.isLocked {
                if !frame.prompt.isEmpty {
                    Text(frame.prompt).font(.system(size: 12.5, weight: .regular)).lineSpacing(3)
                        .lineLimit(4).textSelection(.enabled).padding(.horizontal, 12)
                }
                HStack(spacing: 0) {
                    if frame.asset != nil {
                        historyAction(L("局部修改", "Retouch"), action: retouch)
                        if board.comparisonPair.count == 2 {
                            historyAction(L("对比", "Compare"), action: compare)
                        }
                    }
                    if !frame.prompt.isEmpty {
                        historyAction(L("复用指令", "Reuse prompt")) {
                            board.editingImage = false
                            board.draft = frame.prompt
                            focus = .prompt
                        }
                    }
                    if board.comparisonPair.count < 2 {
                        historyAction(L("加文字", "Add text"), action: addText)
                    }
                }
                .padding(.horizontal, 5).padding(.bottom, 6).padding(.top, 4)
            }
        }
        .background(active ? theme.boardField : Color.clear, in: RoundedRectangle(cornerRadius: 14))
    }

    private func historyAction(_ name: String, action: @escaping () -> Void) -> some View {
        Button(action: action) {
            Text(name).lineLimit(1).font(.system(size: 11.5, weight: .medium))
                .padding(.horizontal, 7).frame(height: 28)
        }.buttonStyle(CanvasToolStyle(theme: theme))
    }

    private func textInspector(_ layer: DesignText) -> some View {
        VStack(alignment: .leading, spacing: 18) {
            TextField(L("输入文字", "Enter text"), text: Binding(get: { layer.text }, set: { value in
                board.editText(layer.id, group: "text") { $0.text = value }
            }), axis: .vertical)
            .font(.system(size: 17, weight: layer.bold ? .bold : .regular, design: layer.serif ? .serif : .default))
            .lineLimit(2...5).textFieldStyle(.plain).focused($focus, equals: .text)
            .padding(13).background(theme.boardField, in: RoundedRectangle(cornerRadius: 12))
            HStack(spacing: 8) {
                HStack(spacing: 2) {
                    faceOption(layer, serif: false)
                    faceOption(layer, serif: true)
                }
                .padding(3).background(theme.boardField, in: RoundedRectangle(cornerRadius: 11))
                tool("bold", L("粗体", "Bold"), active: layer.bold) { board.editText(layer.id) { $0.bold.toggle() } }
            }
            sizeEditor(layer)
            colorEditor(layer)
            Rectangle().fill(theme.boardRule).frame(height: 1)
            VStack(alignment: .leading, spacing: 4) {
                HStack {
                    Text(L("画板文字", "Text on this frame")).foregroundStyle(theme.boardMuted)
                    Spacer()
                    tool("plus", L("添加文字", "Add text"), action: addText)
                }
                ForEach(board.selected?.layers ?? []) { item in
                    Button {
                        board.layerID = item.id
                        focus = .text
                    } label: {
                        HStack(spacing: 10) {
                            Text(verbatim: "T").font(.system(size: 15, weight: item.bold ? .bold : .regular,
                                                          design: item.serif ? .serif : .default))
                            Text(item.text.isEmpty ? L("空文字", "Empty text") : item.text).lineLimit(1)
                            Spacer()
                            if item.id == layer.id { PicavinciIcon(symbol: .check, size: 15) }
                        }
                        .padding(.horizontal, 10).frame(height: 34)
                        .background(item.id == layer.id ? theme.boardField : .clear, in: RoundedRectangle(cornerRadius: 9))
                    }.buttonStyle(CanvasToolStyle(theme: theme))
                }
                Text(L("拖动画板上的文字调整位置。", "Drag the text on the frame to reposition it."))
                    .font(.system(size: 11.5, weight: .regular)).foregroundStyle(theme.boardMuted)
                    .padding(.top, 8)
            }
        }.padding(.bottom, 16)
    }

    private func faceOption(_ layer: DesignText, serif: Bool) -> some View {
        let active = layer.serif == serif
        return Button {
            board.editText(layer.id) { $0.serif = serif }
        } label: {
            HStack(spacing: 5) {
                Text(verbatim: "Aa").font(.system(size: 15, design: serif ? .serif : .default))
                Text(serif ? L("衬线", "Serif") : L("无衬线", "Sans")).lineLimit(1)
            }
            .foregroundStyle(active ? theme.boardInk : theme.boardMuted)
            .frame(maxWidth: .infinity).frame(height: 30)
            .background {
                if active { RoundedRectangle(cornerRadius: 8).fill(theme.boardLift).shadow(color: theme.boardShadow, radius: 2, y: 1) }
            }
        }
        .buttonStyle(CanvasToolStyle(theme: theme, highlight: !active))
        .accessibilityAddTraits(active ? .isSelected : [])
    }

    private func sizeEditor(_ layer: DesignText) -> some View {
        let width = max(1, board.selected?.exportSize.width ?? 1)
        let value = Binding<CGFloat>(get: { layer.size }, set: { size in
            board.editText(layer.id, group: "size") { $0.size = min(0.32, max(0.015, size)) }
        })
        return VStack(spacing: 7) {
            HStack {
                Text(L("字号", "Size")).foregroundStyle(theme.boardMuted)
                Spacer()
                HStack(spacing: 2) {
                    Button { value.wrappedValue -= 1 / width } label: { Image(systemName: "minus").frame(width: 28, height: 28) }
                    Text("\(Int((layer.size * width).rounded())) px").monospacedDigit().frame(minWidth: 52)
                    Button { value.wrappedValue += 1 / width } label: { Image(systemName: "plus").frame(width: 28, height: 28) }
                }
                .buttonStyle(CanvasToolStyle(theme: theme)).background(theme.boardField, in: Capsule())
            }
            Slider(value: value, in: 0.015...0.32)
                .tint(theme.accent).controlSize(.small).accessibilityLabel(L("字号", "Font size"))
        }
    }

    private func colorEditor(_ layer: DesignText) -> some View {
        let custom = Binding<Color>(get: { Color(hex: layer.color) }, set: { color in
            guard let rgb = NSColor(color).usingColorSpace(.sRGB) else { return }
            let r = UInt32((rgb.redComponent * 255).rounded())
            let g = UInt32((rgb.greenComponent * 255).rounded())
            let b = UInt32((rgb.blueComponent * 255).rounded())
            board.editText(layer.id, group: "color") { $0.color = (r << 16) | (g << 8) | b }
        })
        return VStack(spacing: 10) {
            HStack {
                Text(L("文字颜色", "Text color")).foregroundStyle(theme.boardMuted)
                Spacer()
                Text(String(format: "#%06X", layer.color)).font(.system(size: 11.5, design: .monospaced)).textSelection(.enabled)
                ColorPicker(L("自定义颜色", "Custom color"), selection: custom, supportsOpacity: false).labelsHidden()
            }
            HStack(spacing: 0) {
                ForEach([UInt32(0xffffff), 0x191c21, 0xef5035, 0xffc95b, 0x8ed6ad, 0x638cff, 0xb597de], id: \.self) { color in
                    Button { board.editText(layer.id) { $0.color = color } } label: {
                        Circle().fill(Color(hex: color)).frame(width: 23, height: 23)
                            .overlay(Circle().strokeBorder(theme.boardRule))
                            .padding(3).overlay(Circle().strokeBorder(layer.color == color ? theme.boardInk : .clear, lineWidth: 1.5))
                            .frame(maxWidth: .infinity)
                    }.buttonStyle(CanvasToolStyle(theme: theme, radius: 15, highlight: false))
                        .accessibilityLabel(String(format: "#%06X", color))
                        .accessibilityAddTraits(layer.color == color ? .isSelected : [])
                }
            }
        }
    }

    private func togglePanel() {
        withAnimation(reduceMotion ? nil : DS.Motion.panelSpring) { panel.toggle() }
    }

    private func quickEdit() {
        guard board.selected?.asset != nil else { return }
        board.layerID = nil
        layers = false
        board.editingImage = true
        panel = true
        DispatchQueue.main.async { focus = .prompt }
    }

    private func blank() {
        let ratio = board.ratio.ratioValue
        let w = ratio >= 1 ? 1024 : Int((1024 * ratio).rounded())
        let h = ratio >= 1 ? Int((1024 / ratio).rounded()) : 1024
        board.insert(DesignFrame(title: L("画板", "Frame") + " \(board.frames.count + 1)", width: w, height: h))
        activateSurface()
    }

    private func addText() {
        if board.selected == nil { blank() }
        guard let current = board.selected, !current.isHidden, !current.isLocked else { return }
        board.select(current.id)
        layers = false
        board.hand = false
        board.editingImage = false
        board.addText(L("你的标题", "Your title"))
        panel = true
        DispatchQueue.main.async { focus = .text }
    }

    private func chooseFiles() {
        store.chooseCanvasImages()
        activateSurface()
    }

    private func export() { board.exportPNG(store: store) }

    private func retouch() {
        guard let frame = board.selected, frame.asset != nil, !frame.isLocked else { return }
        editor = .retouch(frame)
    }

    private func crop() {
        guard let frame = board.selected, frame.asset != nil, !frame.isLocked else { return }
        editor = .crop(frame)
    }

    private func compare() {
        let pair = board.comparisonPair
        if pair.count == 2 { editor = .compare(pair) }
    }

    private func pasteImage() {
        let clipboard = NSPasteboard.general
        let center = controls.surface?.visibleCenter
        if let urls = clipboard.readObjects(forClasses: [NSURL.self], options: [
            .urlReadingFileURLsOnly: true, .urlReadingContentsConformToTypes: [UTType.image.identifier]
        ]) as? [URL], !urls.isEmpty {
            importFiles(urls, center)
            return
        }
        guard let data = clipboard.data(forType: .png) ?? clipboard.data(forType: .tiff) else {
            store.showNotice(L("剪贴板没有图片", "No image on the clipboard"), isError: false)
            return
        }
        Task {
            do { try await board.pasteImage(data, title: L("粘贴的图片", "Pasted image"), at: center) }
            catch { store.showNotice(error.localizedDescription, isError: true) }
        }
    }

    private func importFiles(_ urls: [URL], _ center: CGPoint?) {
        store.importCanvasFiles(urls, at: center)
        activateSurface()
    }
}

extension EngineStore {
    func chooseCanvasImages() {
        let picker = NSOpenPanel()
        picker.allowedContentTypes = [.png, .jpeg, .webP, .tiff, .heic]
        picker.allowsMultipleSelection = true
        if picker.runModal() == .OK { importCanvasFiles(picker.urls) }
    }

    func importCanvasFiles(_ urls: [URL], at center: CGPoint? = nil) {
        Task {
            let columns = max(1, Int(ceil(sqrt(Double(urls.count)))))
            for (index, url) in urls.enumerated() {
                let position = center.map {
                    CGPoint(x: $0.x + CGFloat(index % columns) * 374, y: $0.y + CGFloat(index / columns) * 396)
                }
                do { try await designBoard.importImage(url, title: url.deletingPathExtension().lastPathComponent, at: position) }
                catch { showNotice(L("无法导入 ", "Cannot import ") + url.lastPathComponent + " · " + error.localizedDescription, isError: true) }
            }
        }
    }
}

private struct CanvasZoomBar: View {
    @ObservedObject var controls: CanvasControls
    let language: AppLanguage
    let theme: InstrumentTheme
    var body: some View {
        HStack(spacing: 0) {
            Button { controls.surface?.zoom(0.8) } label: { Image(systemName: "minus").frame(width: 32, height: 32) }
            Button { controls.surface?.fit() } label: {
                Text("\(controls.percent)%").monospacedDigit().frame(width: 54, height: 32)
            }.help(language.tr("适应全部画板  ⌘0", "Fit all  ⌘0"))
            Button { controls.surface?.zoom(1.25) } label: { Image(systemName: "plus").frame(width: 32, height: 32) }
        }.buttonStyle(CanvasToolStyle(theme: theme)).canvasPlate(theme)
    }
}
