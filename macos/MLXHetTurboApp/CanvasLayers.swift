import AppKit
import SwiftUI

struct CanvasLayers: View {
    @ObservedObject var board: DesignBoard
    let theme: InstrumentTheme
    let language: AppLanguage
    let controls: CanvasControls
    let activate: () -> Void
    @State private var target: UUID?
    @State private var hovered: UUID?
    @State private var collapsed = Set<UUID>()
    @State private var keepRatio = true
    @FocusState private var renaming: UUID?
    private func L(_ zh: String, _ en: String) -> String { language.tr(zh, en) }
    private var prefix: String { "picavinci-layer/\(board.project.id)/" }

    var body: some View {
        VStack(spacing: 0) {
            HStack {
                Text(L("\(board.frames.count) 个图层", "\(board.frames.count) layers"))
                    .foregroundStyle(theme.boardMuted).padding(.leading, 9)
                Spacer()
                if board.selectionBlockCount > 1 {
                    icon("square.3.layers.3d", L("编组  ⌘G", "Group  ⌘G")) { board.groupSelection() }
                }
                if board.selected?.groupID != nil {
                    icon("square.on.square.dashed", L("解组  ⇧⌘G", "Ungroup  ⇧⌘G")) { board.ungroupSelection() }
                }
                icon("arrow.up", L("上移一层  ⌘]", "Move up  ⌘]")) { board.reorder(.forward) }
                    .disabled(board.selection == nil)
                icon("arrow.down", L("下移一层  ⌘[", "Move down  ⌘[")) { board.reorder(.backward) }
                    .disabled(board.selection == nil)
            }.padding(.bottom, 8)
            ScrollViewReader { reader in
                ScrollView {
                    LazyVStack(spacing: 3) {
                        ForEach(board.frames.reversed()) { frame in
                            row(frame).id(frame.id)
                            if !collapsed.contains(frame.id) && !frame.isLocked && !frame.isHidden {
                                ForEach(frame.layers.reversed()) { layer in
                                    Button {
                                        board.select(frame.id, layer: layer.id)
                                    } label: {
                                        HStack(spacing: 9) {
                                            Text(verbatim: "T").font(.system(size: 13, weight: .semibold, design: .serif))
                                            Text(layer.text.isEmpty ? L("空文字", "Empty text") : layer.text).lineLimit(1)
                                            Spacer()
                                        }
                                        .foregroundStyle(theme.boardMuted)
                                        .padding(.leading, 48).frame(height: 27)
                                    }
                                }
                            }
                        }
                    }.padding(.bottom, 10)
                }
                .scrollIndicators(.hidden)
                .onChange(of: board.selection, initial: true) { _, id in
                    if let id { reader.scrollTo(id) }
                }
            }
            if let frame = board.selected, board.additional.isEmpty, !frame.isLocked, !frame.isHidden {
                transforms(frame).id(frame.id)
            } else {
                Text(L("拖动图层调整顺序，按住 Shift 多选。", "Drag to reorder. Shift-click to select multiple layers."))
                    .font(.system(size: 11.5, weight: .regular)).foregroundStyle(theme.boardMuted)
                    .frame(maxWidth: .infinity, alignment: .leading).padding(10)
            }
        }
        .buttonStyle(CanvasToolStyle(theme: theme, radius: 7))
        .padding(.horizontal, 13).padding(.bottom, 14)
    }

    private func icon(_ symbol: String, _ name: String, run: @escaping () -> Void) -> some View {
        Button(action: run) {
            Image(systemName: symbol).font(.system(size: 12, weight: .medium)).frame(width: 26, height: 27)
        }.help(name).accessibilityLabel(name)
    }

    private func row(_ frame: DesignFrame) -> some View {
        let active = board.selectionIDs.contains(frame.id)
        let expanded = !collapsed.contains(frame.id)
        return HStack(spacing: 2) {
            if frame.layers.isEmpty || frame.isHidden || frame.isLocked {
                Color.clear.frame(width: 18)
            } else {
                Button {
                    if expanded { collapsed.insert(frame.id) } else { collapsed.remove(frame.id) }
                } label: {
                    Image(systemName: expanded ? "chevron.down" : "chevron.right")
                        .font(.system(size: 9, weight: .semibold)).frame(width: 18, height: 26)
                }.accessibilityLabel(L("文字图层", "Text layers"))
            }
            Button {
                guard !frame.isHidden else { return }
                if NSEvent.modifierFlags.contains(.shift) {
                    board.selectMany(board.selectionIDs.symmetricDifference([frame.id]))
                } else {
                    board.select(frame.id)
                }
                activate()
            } label: {
                HStack(spacing: 8) {
                    CanvasThumb(frame: frame, board: board, theme: theme, side: 34)
                    VStack(alignment: .leading, spacing: 3) {
                        Text(frame.title).font(.system(size: 12, weight: .medium)).lineLimit(1)
                        HStack(spacing: 5) {
                            if frame.groupID != nil { Image(systemName: "square.3.layers.3d") }
                            if frame.sourceID != nil { Image(systemName: "arrow.turn.down.right") }
                            Text("\(Int(frame.exportSize.width)) × \(Int(frame.exportSize.height))").monospacedDigit()
                        }.font(.system(size: 10.5)).foregroundStyle(theme.boardMuted)
                    }
                    Spacer(minLength: 0)
                }.frame(height: 45).contentShape(Rectangle())
            }
            .opacity(frame.isHidden ? 0.45 : 1)
            .draggable(prefix + frame.id.uuidString) {
                CanvasThumb(frame: frame, board: board, theme: theme, side: 52)
            }
            .contextMenu {
                Button(L("在画布上定位", "Focus layer")) { controls.surface?.fit(frame) }.disabled(frame.isHidden)
                if frame.groupID != nil {
                    Button(L("选择整组", "Select group")) { board.selectMany(board.idsInGroup(frame.id)) }
                }
            }
            icon(frame.isLocked ? "lock.fill" : "lock.open", frame.isLocked ? L("解锁", "Unlock") : L("锁定", "Lock")) {
                board.setLocked(!frame.isLocked, ids: [frame.id])
            }.opacity(frame.isLocked || hovered == frame.id || active ? 1 : 0.45)
            icon(frame.isHidden ? "eye.slash" : "eye", frame.isHidden ? L("显示", "Show") : L("隐藏", "Hide")) {
                board.setHidden(!frame.isHidden, ids: [frame.id])
            }
        }
        .padding(.trailing, 5).padding(.vertical, 2)
        .background(active ? theme.boardField : .clear, in: RoundedRectangle(cornerRadius: 11))
        .onHover { if $0 { hovered = frame.id } else if hovered == frame.id { hovered = nil } }
        .overlay { RoundedRectangle(cornerRadius: 11).strokeBorder(target == frame.id ? theme.boardMuted : .clear).allowsHitTesting(false) }
        .dropDestination(for: String.self) { values, point in
            guard let data = values.first, data.hasPrefix(prefix),
                  let id = UUID(uuidString: String(data.dropFirst(prefix.count))) else { return false }
            board.place(id, relativeTo: frame.id, above: point.y < 24)
            activate()
            return true
        } isTargeted: { over in
            if over { target = frame.id } else if target == frame.id { target = nil }
        }
    }

    private func transforms(_ frame: DesignFrame) -> some View {
        VStack(alignment: .leading, spacing: 10) {
            Rectangle().fill(theme.boardRule).frame(height: 1)
            HStack {
                TextField(L("图层名称", "Layer name"), text: Binding(get: { frame.title }, set: { value in
                    board.change(frame.id, group: frame.id.uuidString + ".title") { $0.title = value }
                }))
                .textFieldStyle(.plain).font(.system(size: 13, weight: .semibold))
                .focused($renaming, equals: frame.id).onSubmit(activate)
                .help(L("重命名图层", "Rename layer"))
                icon("scope", L("定位图层", "Focus layer")) { controls.surface?.fit(frame) }
            }
            HStack {
                number("X", frame.origin.x) { x in board.change(frame.id) { $0.origin.x = x } }
                number("Y", frame.origin.y) { y in board.change(frame.id) { $0.origin.y = y } }
                icon("rotate.right", L("旋转 90°", "Rotate 90°")) { board.change(frame.id) { $0.rotation += 90 } }
            }
            HStack {
                number("W", frame.rect.width) { resize(frame, value: $0, width: true) }
                number("H", frame.rect.height) { resize(frame, value: $0, width: false) }
                icon(keepRatio ? "lock" : "lock.open", L("锁定宽高比", "Lock aspect ratio")) { keepRatio.toggle() }
                    .opacity(keepRatio ? 1 : 0.5)
            }
            HStack {
                number("°", frame.rotation) { angle in board.change(frame.id) { $0.rotation = angle } }
                Text(L("画布单位", "Canvas units")).font(.system(size: 11)).foregroundStyle(theme.boardMuted)
                    .frame(maxWidth: .infinity, alignment: .leading)
                icon("arrow.counterclockwise", L("清除旋转", "Reset rotation")) { board.change(frame.id) { $0.rotation = 0 } }
            }
        }.padding(.horizontal, 7)
    }

    private func number(_ name: String, _ value: CGFloat, set: @escaping (CGFloat) -> Void) -> some View {
        HStack(spacing: 6) {
            Text(name).foregroundStyle(theme.boardMuted)
            TextField(name, value: Binding<Double>(get: { Double(value) }, set: { proposed in
                guard proposed.isFinite else { return }
                set(CGFloat(max(-1_000_000, min(1_000_000, proposed))))
            }), format: .number.precision(.fractionLength(0...2)).grouping(.never))
            .textFieldStyle(.plain).monospacedDigit().onSubmit(activate)
        }
        .padding(.horizontal, 9).frame(maxWidth: .infinity, minHeight: 30)
        .background(theme.boardField, in: RoundedRectangle(cornerRadius: 8))
    }

    private func resize(_ frame: DesignFrame, value: CGFloat, width: Bool) {
        guard value > 0 else { return }
        let w = width ? value : (keepRatio ? value * frame.aspect : frame.rect.width)
        let h = width ? (keepRatio ? value / frame.aspect : frame.rect.height) : value
        board.change(frame.id) {
            $0.extent = max(20, min(3200, max(w, h)))
            if !keepRatio { $0.aspect = max(0.01, min(100, w / h)) }
        }
    }
}

struct CanvasThumb: View {
    let frame: DesignFrame
    let board: DesignBoard
    let theme: InstrumentTheme
    let side: CGFloat

    var body: some View {
        let crop = frame.crop
        let w = side * min(frame.aspect, 1), h = side / max(frame.aspect, 1)
        let factor = frame.extent / max(1, max(frame.bounds.width, frame.bounds.height))
        return ZStack {
            theme.boardRule
            ZStack {
                Color.white
                if let id = frame.asset, let image = board.preview(id) {
                    Image(nsImage: image).resizable()
                        .frame(width: w / crop.width, height: h / crop.height)
                        .offset(x: w * (0.5 - crop.midX) / crop.width, y: h * (0.5 - crop.midY) / crop.height)
                } else if let text = frame.layers.first {
                    Text(text.text).font(.caption).foregroundStyle(Color(hex: text.color)).lineLimit(1)
                }
            }.frame(width: w, height: h).clipped().rotationEffect(.degrees(frame.rotation)).scaleEffect(factor)
        }
        .frame(width: side, height: side)
        .clipShape(RoundedRectangle(cornerRadius: side * 0.18))
        .overlay(RoundedRectangle(cornerRadius: side * 0.18).strokeBorder(theme.boardRule))
    }
}
