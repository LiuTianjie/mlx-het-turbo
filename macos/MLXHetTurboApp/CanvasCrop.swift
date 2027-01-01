import SwiftUI

/// Work in normalized source coordinates so resizing the sheet never changes the crop.
struct CanvasCrop: View {
    @ObservedObject var board: DesignBoard
    let frame: DesignFrame
    let theme: InstrumentTheme
    let language: AppLanguage
    @Environment(\.dismiss) private var dismiss
    @State private var crop: CGRect
    @State private var start: CGRect?
    @State private var ratio: CGFloat?
    private var sourceAspect: CGFloat { CGFloat(frame.width) / CGFloat(frame.height) }

    init(board: DesignBoard, frame: DesignFrame, theme: InstrumentTheme, language: AppLanguage) {
        self.board = board
        self.frame = frame
        self.theme = theme
        self.language = language
        _crop = State(initialValue: frame.crop)
    }

    private func L(_ zh: String, _ en: String) -> String { language.tr(zh, en) }

    var body: some View {
        VStack(spacing: 0) {
            HStack(spacing: 12) {
                Text(L("裁剪底图", "Crop image")).font(.system(size: 15, weight: .semibold))
                Text("\(Int((crop.width * CGFloat(frame.width)).rounded())) × \(Int((crop.height * CGFloat(frame.height)).rounded())) px")
                    .foregroundStyle(theme.boardMuted).font(.system(size: 12).monospacedDigit())
                Spacer()
                Button(L("取消", "Cancel")) { dismiss() }.keyboardShortcut(.cancelAction)
                    .buttonStyle(.plain).padding(.horizontal, 8)
                CanvasAction(title: L("应用", "Apply"), symbol: "checkmark", theme: theme, primary: true, action: apply)
                    .keyboardShortcut(.defaultAction)
            }.padding(16)
            GeometryReader { g in
                let w = min(g.size.width, g.size.height * sourceAspect)
                let size = CGSize(width: w, height: w / sourceAspect)
                if let id = frame.asset, let image = board.preview(id, pixels: 1280) {
                    editor(image, size: size).position(x: g.size.width / 2, y: g.size.height / 2)
                } else if let id = frame.asset, board.missingAssets.contains(id) {
                    Text(L("素材丢失", "Missing asset"))
                } else { ProgressView() }
            }.padding(26).background(theme.boardDesk)
            HStack(spacing: 4) {
                preset(L("自由", "Free"), nil)
                if !StudioAspectRatio.allCases.contains(where: { CGFloat($0.ratioValue) == sourceAspect }) {
                    preset(L("原始比例", "Original"), sourceAspect)
                }
                ForEach(StudioAspectRatio.allCases, id: \.rawValue) { format in
                    preset(format.rawValue, CGFloat(format.ratioValue))
                }
                Spacer()
                Button {
                    ratio = nil
                    crop = DesignFrame.unitCrop
                } label: {
                    Label(L("重置", "Reset"), systemImage: "arrow.counterclockwise")
                        .padding(.horizontal, 10).frame(height: 30)
                }
            }
            .buttonStyle(CanvasToolStyle(theme: theme))
            .padding(16)
        }
        .frame(width: 860, height: 550).background(theme.boardPaper).foregroundStyle(theme.boardInk)
    }

    private func apply() {
        if frame.crop != crop {
            board.change(frame.id) { item in
                let old = item.rect
                item.crop = crop
                let size = item.rect.size
                item.origin = CGPoint(x: old.midX - size.width / 2, y: old.midY - size.height / 2)
            }
        }
        dismiss()
    }

    private func preset(_ title: String, _ value: CGFloat?) -> some View {
        Button {
            ratio = value
            guard let value else { return }
            let k = value / sourceAspect
            let w = min(k, 1), h = w / k
            crop = CGRect(x: min(1 - w, max(0, crop.midX - w / 2)),
                          y: min(1 - h, max(0, crop.midY - h / 2)), width: w, height: h)
        } label: {
            Text(title).font(.system(size: 12, weight: .medium))
                .padding(.horizontal, 11).frame(height: 30)
                .background(ratio == value
                            ? theme.boardField : .clear, in: RoundedRectangle(cornerRadius: 9))
        }
    }

    private func editor(_ image: NSImage, size: CGSize) -> some View {
        let area = crop.applying(CGAffineTransform(scaleX: size.width, y: size.height))
        return ZStack(alignment: .topLeading) {
            Image(nsImage: image).resizable().frame(width: size.width, height: size.height)
            Path { path in
                path.addRect(CGRect(origin: .zero, size: size))
                path.addRect(area)
            }.fill(.black.opacity(0.58), style: FillStyle(eoFill: true))
            Path { p in
                p.addRect(area)
                for n in [CGFloat(1) / 3, CGFloat(2) / 3] {
                    let x = area.minX + n * area.width, y = area.minY + n * area.height
                    p.move(to: CGPoint(x: x, y: area.minY))
                    p.addLine(to: CGPoint(x: x, y: area.maxY))
                    p.move(to: CGPoint(x: area.minX, y: y))
                    p.addLine(to: CGPoint(x: area.maxX, y: y))
                }
            }.stroke(.white.opacity(0.8), lineWidth: 0.8).shadow(color: .black.opacity(0.35), radius: 1)
            Color.clear.frame(width: area.width, height: area.height)
                .contentShape(Rectangle()).position(x: area.midX, y: area.midY)
                .gesture(drag(0, 0, size))
            ForEach(0..<4, id: \.self) { index in
                let dx: CGFloat = index.isMultiple(of: 2) ? -1 : 1
                let dy: CGFloat = index < 2 ? -1 : 1
                Path { path in
                    path.move(to: CGPoint(x: 13, y: 13 - dy * 12))
                    path.addLine(to: CGPoint(x: 13, y: 13))
                    path.addLine(to: CGPoint(x: 13 - dx * 12, y: 13))
                }
                .stroke(.white, style: StrokeStyle(lineWidth: 3, lineCap: .round, lineJoin: .round))
                .shadow(color: .black.opacity(0.55), radius: 2)
                .frame(width: 26, height: 26).contentShape(Rectangle())
                .position(x: dx < 0 ? area.minX : area.maxX, y: dy < 0 ? area.minY : area.maxY)
                .gesture(drag(dx, dy, size))
            }
        }.frame(width: size.width, height: size.height)
    }

    private func drag(_ sx: CGFloat, _ sy: CGFloat, _ size: CGSize) -> some Gesture {
        DragGesture(minimumDistance: 0, coordinateSpace: .global).onChanged { event in
            if start == nil { start = crop }
            guard let base = start else { return }
            let dx = event.translation.width / size.width, dy = event.translation.height / size.height
            if sx == 0 {
                crop.origin = CGPoint(x: min(1 - base.width, max(0, base.minX + dx)),
                                      y: min(1 - base.height, max(0, base.minY + dy)))
                return
            }
            let x = sx < 0 ? base.maxX : base.minX, y = sy < 0 ? base.maxY : base.minY
            let maxW = sx < 0 ? x : 1 - x, maxH = sy < 0 ? y : 1 - y
            var w = min(maxW, max(28 / size.width, base.width + dx * sx))
            var h = min(maxH, max(28 / size.height, base.height + dy * sy))
            if let ratio {
                let k = ratio / sourceAspect
                w = min(maxW, maxH * k, abs(dx) > abs(dy) * k ? w : h * k)
                h = w / k
            }
            crop = CGRect(x: sx < 0 ? x - w : x, y: sy < 0 ? y - h : y, width: w, height: h)
        }.onEnded { _ in start = nil }
    }
}
