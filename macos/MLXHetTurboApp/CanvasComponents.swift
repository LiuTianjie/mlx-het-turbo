import AppKit
import SwiftUI

// Neutral surfaces keep the canvas and the tools distinct from the artwork.
extension InstrumentTheme {
    var boardDesk: Color { Color(hex: isDark ? 0x171819 : 0xF4F4F3) }
    var boardPaper: Color { Color(hex: isDark ? 0x232425 : 0xFFFFFF) }
    var boardField: Color { Color(hex: isDark ? 0x2F3032 : 0xF3F4F5) }
    var boardLift: Color { Color(hex: isDark ? 0x414245 : 0xFFFFFF) }
    var boardInk: Color { Color(hex: isDark ? 0xF4F4F4 : 0x202124) }
    var boardMuted: Color { Color(hex: isDark ? 0xB5B6BA : 0x676A70) }
    var boardRule: Color { boardInk.opacity(isDark ? 0.11 : 0.075) }
    var boardShadow: Color { Color(hex: 0x101317).opacity(isDark ? 0.24 : 0.07) }
}

extension View {
    func canvasPaper(_ theme: InstrumentTheme, radius: CGFloat) -> some View {
        let shape = RoundedRectangle(cornerRadius: radius, style: .continuous)
        return background {
            shape.fill(theme.boardPaper)
                .overlay(shape.strokeBorder(theme.boardRule, lineWidth: 0.5))
                .shadow(color: theme.boardShadow, radius: 12, y: 4)
                .shadow(color: theme.boardShadow.opacity(0.54), radius: 2, y: 1)
                .allowsHitTesting(false)
        }
    }

    func canvasPlate(_ theme: InstrumentTheme) -> some View {
        padding(5).canvasPaper(theme, radius: 15)
    }
}

struct CanvasToolStyle: ButtonStyle {
    let theme: InstrumentTheme
    var radius: CGFloat = 9
    var highlight = true
    @Environment(\.isEnabled) private var enabled
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @State private var hovered = false

    func makeBody(configuration: Configuration) -> some View {
        let lit = enabled && (hovered || configuration.isPressed)
        configuration.label
            .contentShape(Rectangle())
            .background(lit && highlight ? theme.boardInk.opacity(0.065) : Color.clear,
                        in: RoundedRectangle(cornerRadius: radius, style: .continuous))
            .opacity(enabled ? 1 : 0.34)
            .scaleEffect(configuration.isPressed && !reduceMotion ? 0.965 : 1)
            .onHover { hovered = $0 }
            .animation(reduceMotion ? nil : DS.Motion.quickSpring, value: lit)
            .animation(reduceMotion ? nil : DS.Motion.quickSpring, value: configuration.isPressed)
            .pointingHandCursor(enabled)
    }
}

struct CanvasAction: View {
    let title: String
    let symbol: String
    let theme: InstrumentTheme
    var primary = false
    var busy = false
    var height: CGFloat = 35
    let action: () -> Void

    var body: some View {
        Button(action: action) {
            HStack(spacing: 7) {
                if busy {
                    PicavinciSpinner(size: 13, lineWidth: 1.6, color: primary ? theme.accentForeground : theme.boardInk)
                } else {
                    Image(systemName: symbol).font(.system(size: 12, weight: .semibold))
                }
                Text(title).font(.system(size: 12.5, weight: .semibold)).lineLimit(1)
            }
            .padding(.horizontal, 14)
            .frame(height: height)
            .foregroundStyle(primary ? theme.accentForeground : theme.boardInk)
            .background(primary ? theme.accent : theme.boardPaper, in: Capsule())
            .shadow(color: theme.boardShadow, radius: primary ? 3 : 1.5, y: 1)
            .fixedSize()
        }
        .buttonStyle(CanvasToolStyle(theme: theme, radius: height * 0.5))
        .disabled(busy)
    }
}

private struct FormatGlyph: View {
    let ratio: StudioAspectRatio
    let side: CGFloat

    var body: some View {
        let value = CGFloat(ratio.ratioValue)
        RoundedRectangle(cornerRadius: side * 0.14, style: .continuous)
            .strokeBorder(lineWidth: 1.25)
            .background(RoundedRectangle(cornerRadius: side * 0.14).fill(.foreground.opacity(0.065)))
            .frame(width: side * min(value, 1), height: side / max(value, 1))
            .frame(width: side, height: side)
            .accessibilityHidden(true)
    }
}

private struct CanvasGenerationMode: View {
    @Binding var explore: Bool
    let theme: InstrumentTheme
    let language: AppLanguage
    @Namespace private var indicator
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    var body: some View {
        HStack(spacing: 0) {
            mode(false, language.tr("单图", "Single"))
            mode(true, language.tr("探索 3 种风格", "3 styles"))
        }
        .padding(3)
        .background(theme.boardField, in: Capsule())
        .accessibilityElement(children: .contain)
        .accessibilityLabel(language.tr("生成模式", "Generation mode"))
    }

    private func mode(_ multiple: Bool, _ label: String) -> some View {
        let active = explore == multiple
        return Button {
            guard !active else { return }
            PicavinciHaptics.alignment()
            withAnimation(reduceMotion ? nil : DS.Motion.tabSpring) { explore = multiple }
        } label: {
            HStack(spacing: 6) {
                PicavinciIcon(symbol: multiple ? .galleryFilmstrip : .photo, size: 16, strokeWidth: 1.8)
                Text(label).font(.system(size: 12, weight: active ? .semibold : .medium))
            }
            .fixedSize()
            .foregroundStyle(active ? theme.boardInk : theme.boardMuted)
            .padding(.horizontal, 10)
            .frame(height: 28)
            .background {
                if active {
                    Capsule().fill(theme.boardLift)
                        .shadow(color: theme.boardShadow, radius: 2.5, y: 1)
                        .matchedGeometryEffect(id: "mode", in: indicator)
                }
            }
        }
        .accessibilityAddTraits(active ? .isSelected : [])
        .buttonStyle(CanvasToolStyle(theme: theme, radius: 14, highlight: !active))
    }
}

struct CanvasComposer: View {
    @ObservedObject var store: EngineStore
    @ObservedObject var board: DesignBoard
    let theme: InstrumentTheme
    let focus: FocusState<DesignCanvasView.Field?>.Binding
    @State private var showFormats = false
    @State private var showModels = false
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    private func L(_ zh: String, _ en: String) -> String { store.L(zh, en) }
    private var focused: Bool { focus.wrappedValue == .prompt }
    private var blank: Bool { board.draft.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty }

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            if let progress = board.progress {
                progressLine(progress)
            }
            if board.editingImage, let frame = board.selected {
                editSource(frame)
            } else {
                HStack(spacing: 5) {
                    CanvasGenerationMode(explore: $board.explore, theme: theme, language: store.language)
                    Spacer(minLength: 0)
                    formatButton
                }
                if board.explore {
                    Text(L("按顺序生成极简留白、电影光影和平面构成三版。", "Renders minimal, cinematic and graphic versions in order."))
                        .font(.system(size: 11.5)).lineSpacing(2).foregroundStyle(theme.boardMuted)
                        .padding(.horizontal, 4).fixedSize(horizontal: false, vertical: true)
                        .transition(.opacity)
                }
            }
            prompt
        }
        .padding(16)
        .background(theme.boardPaper)
    }

    private var prompt: some View {
        let shape = RoundedRectangle(cornerRadius: 18, style: .continuous)
        let placeholder = board.editingImage
            ? L("描述要修改的部分…", "Describe what to change…")
            : L("描述你想做的设计…", "Describe your design…")
        return VStack(alignment: .leading, spacing: 10) {
            TextField(placeholder, text: $board.draft, prompt: Text(placeholder).foregroundColor(theme.boardMuted),
                      axis: .vertical)
                .textFieldStyle(.plain)
                .font(.system(size: 14, weight: .regular))
                .foregroundStyle(theme.boardInk)
                .lineSpacing(4)
                .lineLimit(4...7)
                .focused(focus, equals: .prompt)
                .padding(.horizontal, 6).padding(.top, 5)
                .frame(maxWidth: .infinity, alignment: .topLeading)

            HStack(spacing: 5) {
                modelButton
                Spacer(minLength: 0)
                runButton
            }
        }
        .padding(10)
        .background {
            shape.fill(focused ? (theme.isDark ? theme.boardLift : theme.boardPaper) : theme.boardField)
                .shadow(color: focused ? theme.boardShadow : .clear, radius: 9, y: 3)
                .shadow(color: focused ? theme.boardShadow : .clear, radius: 2, y: 0)
                .overlay {
                    if focused {
                        shape.strokeBorder(theme.accent.opacity(theme.isDark ? 0.16 : 0.09), lineWidth: 1)
                    }
                }
                .onTapGesture { focus.wrappedValue = .prompt }
                .animation(reduceMotion ? nil : DS.Motion.quickSpring, value: focused)
        }
    }

    private var formatButton: some View {
        Button { showFormats.toggle() } label: {
            HStack(spacing: 6) {
                FormatGlyph(ratio: board.ratio, side: 15)
                Text(board.ratio.rawValue).monospacedDigit()
                PicavinciIcon(symbol: .chevronDown, size: 11, strokeWidth: 2)
            }
            .padding(.horizontal, 9).frame(height: 32).fixedSize()
            .foregroundStyle(theme.boardInk)
        }
        .buttonStyle(CanvasToolStyle(theme: theme))
        .help(L("画面比例", "Aspect ratio"))
        .popover(isPresented: $showFormats, arrowEdge: .top) {
            VStack(alignment: .leading, spacing: 8) {
                Text(L("画面比例", "Aspect ratio")).font(.system(size: 12, weight: .semibold))
                    .padding(.horizontal, 6)
                HStack(spacing: 3) {
                    ForEach(StudioAspectRatio.allCases) { ratio in
                        let active = board.ratio == ratio
                        Button {
                            board.ratio = ratio
                            showFormats = false
                        } label: {
                            VStack(spacing: 6) {
                                FormatGlyph(ratio: ratio, side: 22)
                                Text(ratio.rawValue).monospacedDigit().font(.system(size: 11.5, weight: .medium))
                            }
                            .frame(width: 48, height: 60)
                            .foregroundStyle(active ? theme.accentForeground : theme.boardInk)
                            .background(active ? theme.accent : Color.clear, in: RoundedRectangle(cornerRadius: 10))
                        }
                        .buttonStyle(CanvasToolStyle(theme: theme))
                        .accessibilityAddTraits(active ? .isSelected : [])
                    }
                }
            }
            .padding(12)
        }
    }

    private var modelButton: some View {
        Button { showModels.toggle() } label: {
            HStack(spacing: 6) {
                PicavinciIcon(symbol: .aperture, size: 15, strokeWidth: 1.7)
                    .foregroundStyle(theme.boardMuted)
                Text(store.canvasModel?.shortName ?? L("选择模型", "Choose model"))
                    .font(.system(size: 12, weight: .medium)).lineLimit(1)
                PicavinciIcon(symbol: .chevronDown, size: 11, strokeWidth: 2)
            }
            .padding(.horizontal, 7).frame(height: 32)
            .foregroundStyle(theme.boardInk)
        }
        .buttonStyle(CanvasToolStyle(theme: theme))
        .help(L("选择本地模型", "Choose a local model"))
        .popover(isPresented: $showModels, arrowEdge: .top) {
            VStack(alignment: .leading, spacing: 4) {
                Text(L("本地模型", "Local models")).font(.system(size: 12, weight: .semibold)).padding(8)
                ForEach(store.canvasModels) { model in
                    let active = model.id == store.canvasModel?.id
                    Button {
                        board.modelID = model.id
                        showModels = false
                    } label: {
                        HStack(spacing: 10) {
                            VStack(alignment: .leading, spacing: 3) {
                                Text(model.shortName).font(.system(size: 13, weight: .medium))
                                Text(model.downloaded ? L("已下载", "Installed") : L("未下载", "Not installed"))
                                    .font(.system(size: 11)).foregroundStyle(theme.boardMuted)
                            }
                            Spacer()
                            if active { PicavinciIcon(symbol: .check, size: 16) }
                        }
                        .padding(9)
                    }
                    .buttonStyle(CanvasToolStyle(theme: theme))
                    .accessibilityAddTraits(active ? .isSelected : [])
                }
            }
            .padding(8).frame(width: 238).foregroundStyle(theme.boardInk)
        }
    }

    private var runButton: some View {
        let ready = store.canvasModel?.downloaded == true
        let busy = store.isBusyGenerating || store.isStartingServer || store.isBootstrappingRuntime || store.isMutatingModel
        let generating = ready && store.isServerOnline
        let title: String = {
            if busy { return board.progress != nil ? L("生成中", "Creating") : L("准备中", "Preparing") }
            if !ready { return L("配置模型", "Set up") }
            if !store.isServerOnline { return store.needsRuntimeBootstrap ? L("初始化", "Set up") : L("启动引擎", "Start engine") }
            if board.editingImage { return L("改图", "Apply") }
            return board.explore ? L("生成 3 张", "Create 3") : L("生成", "Create")
        }()
        let icon = !ready ? "arrow.down" : (generating ? "arrow.up" : "power")
        return CanvasAction(title: title, symbol: icon, theme: theme, primary: true, busy: busy, height: 33) {
            if !ready { store.selectedWorkspace = .runtime }
            else if !store.isServerOnline { store.startServer() }
            else { store.generateOnCanvas() }
        }
        .disabled(generating && blank)
        .help(generating ? L("本地生成  ⌘↩", "Generate locally  ⌘↩") : title)
    }

    private func editSource(_ frame: DesignFrame) -> some View {
        HStack(spacing: 9) {
            if let id = frame.asset, let image = board.preview(id) {
                Image(nsImage: image).resizable().scaledToFill().frame(width: 34, height: 34)
                    .clipShape(RoundedRectangle(cornerRadius: 7))
            }
            VStack(alignment: .leading, spacing: 2) {
                Text(L("修改底图", "Edit base image")).font(.system(size: 12, weight: .semibold))
                Text(frame.title).font(.system(size: 11)).lineLimit(1).foregroundStyle(theme.boardMuted)
            }
            Spacer()
            Button { board.editingImage = false } label: {
                PicavinciIcon(symbol: .close, size: 14).frame(width: 28, height: 28)
            }
            .buttonStyle(CanvasToolStyle(theme: theme)).help(L("取消改图", "Cancel edit"))
        }
    }

    private func progressLine(_ title: String) -> some View {
        let percent = min(100, max(0, store.serverStatus.progress.percent))
        return VStack(spacing: 7) {
            HStack {
                Text(title)
                Spacer()
                Text("\(percent)%").monospacedDigit()
            }
            GeometryReader { geo in
                Capsule().fill(theme.boardField)
                    .overlay(alignment: .leading) {
                        Capsule().fill(theme.accent)
                            .frame(width: geo.size.width * CGFloat(percent) / 100)
                            .animation(reduceMotion ? nil : DS.Motion.quickSpring, value: percent)
                    }
            }.frame(height: 3)
        }
    }
}
