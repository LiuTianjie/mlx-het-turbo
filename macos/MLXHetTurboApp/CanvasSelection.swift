import AppKit
import SwiftUI

enum CanvasEditor: Identifiable {
    case crop(DesignFrame), retouch(DesignFrame), compare([DesignFrame])
    var id: String {
        switch self {
        case .crop: "crop"
        case .retouch: "retouch"
        case .compare: "compare"
        }
    }
}

/// This small view is the only selection UI subscribed to camera movement.
struct CanvasSelection: View {
    @ObservedObject var controls: CanvasControls
    @ObservedObject var board: DesignBoard
    let theme: InstrumentTheme
    let language: AppLanguage
    let edit: () -> Void
    let crop: () -> Void
    let retouch: () -> Void
    let compare: () -> Void
    let addText: () -> Void
    let export: () -> Void
    @State private var alignment = false
    @State private var more = false
    private func L(_ zh: String, _ en: String) -> String { language.tr(zh, en) }
    private var selected: [DesignFrame] {
        let ids = board.selectionIDs
        return board.frames.filter { ids.contains($0.id) }
    }

    var body: some View {
        GeometryReader { proxy in
            if let rect = controls.selectionRect, let frame = board.selected, !board.hand,
               !frame.isHidden, !frame.isLocked, selected.allSatisfy({ !$0.isHidden && !$0.isLocked }) {
                bar(frame)
                    .fixedSize()
                    .position(location(rect, in: proxy.size))
                    .id(frame.id)
            }
        }
    }

    private func location(_ rect: CGRect, in size: CGSize) -> CGPoint {
        // Leave room for frame titles, the rotation handle, and the window controls.
        let x = max(256, min(size.width - 201, rect.midX))
        if rect.minY >= 146 { return CGPoint(x: x, y: rect.minY - 54) }
        if rect.maxY <= size.height - 139 { return CGPoint(x: x, y: rect.maxY + 60) }
        return CGPoint(x: size.width / 2 + 22, y: size.height - 38)
    }

    private func button(_ symbol: String, _ title: String, label: Bool = false, action: @escaping () -> Void) -> some View {
        Button(action: action) {
            HStack(spacing: 7) {
                Image(systemName: symbol).font(.system(size: 14, weight: .medium))
                if label { Text(title).font(.system(size: 12, weight: .semibold)) }
            }
            .padding(.horizontal, label ? 10 : 0).frame(minWidth: 33, minHeight: 33)
        }.help(title).accessibilityLabel(title)
    }

    private var divider: some View { Rectangle().fill(theme.boardRule).frame(width: 1, height: 17).padding(.horizontal, 4) }

    private func bar(_ frame: DesignFrame) -> some View {
        HStack(spacing: 2) {
            if board.selectedLayer != nil {
                button("checkmark", L("完成文字编辑", "Done editing"), label: true) { board.layerID = nil }
                divider
                button("trash", L("删除文字", "Remove text")) { board.remove() }
            } else {
                if !board.additional.isEmpty {
                    let grouped = frame.groupID != nil && selected.allSatisfy { $0.groupID == frame.groupID }
                    button(grouped ? "square.on.square.dashed" : "square.3.layers.3d",
                           grouped ? L("解组", "Ungroup") : L("编组", "Group"), label: true) {
                        if grouped { board.ungroupSelection() } else { board.groupSelection() }
                    }
                    button("align.horizontal.left", L("对齐与分布", "Align and distribute")) { alignment.toggle() }
                        .disabled(board.selectionBlockCount < 2)
                        .popover(isPresented: $alignment) { alignmentGrid }
                } else if frame.asset != nil {
                    button("paintbrush.pointed", L("局部修改", "Retouch"), label: true, action: retouch)
                    button("slider.horizontal.3", L("快速改图  Tab", "Quick edit  Tab"), action: edit)
                    button("crop", L("裁剪底图", "Crop image"), action: crop)
                } else {
                    button("textformat", L("添加文字", "Add text"), label: true, action: addText)
                }
                if board.comparisonPair.count == 2 {
                    button("rectangle.split.2x1", L("版本对比", "Compare"), action: compare)
                }
                divider
                button("doc.on.doc", L("复制  ⌘D", "Duplicate  ⌘D")) { board.duplicate() }
                button("square.and.arrow.up", board.additional.isEmpty ? L("导出 PNG", "Export PNG")
                       : L("合并导出 PNG", "Export combined PNG"), action: export)
                button("ellipsis", L("更多操作", "More actions")) { more.toggle() }
                    .popover(isPresented: $more) { actions(frame) }
            }
        }
        .font(.system(size: 12, weight: .medium))
        .foregroundStyle(theme.boardInk).buttonStyle(CanvasToolStyle(theme: theme)).canvasPlate(theme)
    }

    private func alignmentButton(_ symbol: String, _ title: String, _ mode: BoardAlignment) -> some View {
        button(symbol, title) { alignment = false; board.align(mode) }
    }

    private var alignmentGrid: some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack {
                alignmentButton("align.horizontal.left", L("左对齐", "Left"), .left)
                alignmentButton("align.horizontal.center", L("水平居中", "Center horizontally"), .centerX)
                alignmentButton("align.horizontal.right", L("右对齐", "Right"), .right)
                alignmentButton("distribute.horizontal.center", L("水平分布", "Distribute horizontally"), .distributeX)
                    .disabled(board.selectionBlockCount < 3)
            }
            HStack {
                alignmentButton("align.vertical.top", L("顶对齐", "Top"), .top)
                alignmentButton("align.vertical.center", L("垂直居中", "Center vertically"), .centerY)
                alignmentButton("align.vertical.bottom", L("底对齐", "Bottom"), .bottom)
                alignmentButton("distribute.vertical.center", L("垂直分布", "Distribute vertically"), .distributeY)
                    .disabled(board.selectionBlockCount < 3)
            }
        }.buttonStyle(CanvasToolStyle(theme: theme)).padding(10)
    }

    private func action(_ icon: String, _ title: String, _ shortcut: String = "", run: @escaping () -> Void) -> some View {
        Button {
            more = false
            run()
        } label: {
            HStack(spacing: 10) {
                Image(systemName: icon).frame(width: 16)
                Text(title)
                Spacer()
                Text(shortcut).foregroundStyle(theme.boardMuted)
            }.padding(.horizontal, 9).frame(height: 31)
        }
    }

    private func actions(_ frame: DesignFrame) -> some View {
        VStack(spacing: 2) {
            if board.additional.isEmpty {
                action("textformat", L("添加文字", "Add text"), "T", run: addText)
                action("rotate.right", L("顺时针旋转 90°", "Rotate 90° right")) {
                    board.change(frame.id) { $0.rotation += 90 }
                }
                action("arrow.counterclockwise", L("还原裁剪与变换", "Reset crop & transform")) {
                    board.change(frame.id) { item in
                        let previous = item.rect
                        item.crop = DesignFrame.unitCrop
                        item.rotation = 0
                        item.extent = 340
                        let size = item.rect.size
                        item.origin = CGPoint(x: previous.midX - size.width / 2, y: previous.midY - size.height / 2)
                    }
                }
                Divider()
            }
            action("square.3.layers.3d.top.filled", L("置于顶层", "Bring to front"), "⇧⌘]") { board.reorder(.front) }
            action("square.3.layers.3d.bottom.filled", L("置于底层", "Send to back"), "⇧⌘[") { board.reorder(.back) }
            if frame.groupID != nil {
                action("square.on.square.dashed", L("解除编组", "Ungroup"), "⇧⌘G") { board.ungroupSelection() }
            }
            Divider()
            action("lock", L("锁定", "Lock")) { board.setLocked(true, ids: board.selectionIDs) }
            action("eye.slash", L("隐藏", "Hide")) { board.setHidden(true, ids: board.selectionIDs) }
            action("trash", L("移除", "Remove"), "⌫") { board.remove() }
        }
        .buttonStyle(CanvasToolStyle(theme: theme))
        .font(.system(size: 12.5, weight: .medium))
        .frame(width: 202).padding(7)
    }
}
