import SwiftUI

// These small, built-in prints are the visual index for the example briefs.
// Each composition uses a 100-point square, independent of window scale and DPI.
private enum BriefMotif: Int, CaseIterable {
    case coast, fragrance, coffee, jazz, alpine, architecture

    var ratio: StudioAspectRatio {
        switch self {
        case .coast, .jazz: return .portrait34
        case .fragrance, .alpine: return .square
        case .coffee, .architecture: return .widescreen169
        }
    }

    func title(_ language: AppLanguage) -> String {
        switch self {
        case .coast: return language.tr("海边摄影展", "By the sea")
        case .fragrance: return language.tr("晨光香氛", "Morning fragrance")
        case .coffee: return language.tr("秋日咖啡", "Autumn roast")
        case .jazz: return language.tr("爵士现场", "Jazz in concert")
        case .alpine: return language.tr("雪山回声", "Alpine echoes")
        case .architecture: return language.tr("光的展厅", "A gallery of light")
        }
    }

    func format(_ language: AppLanguage) -> String {
        switch self {
        case .coast: return language.tr("展览海报", "Exhibition poster")
        case .fragrance: return language.tr("产品主视觉", "Product still life")
        case .coffee: return language.tr("品牌横幅", "Brand banner")
        case .jazz: return language.tr("演出海报", "Concert poster")
        case .alpine: return language.tr("唱片封面", "Album cover")
        case .architecture: return language.tr("建筑摄影", "Architecture")
        }
    }

    func brief(_ language: AppLanguage) -> String {
        switch self {
        case .coast:
            return language.tr("为海边美术馆的夏季摄影展设计主视觉。蓝色海面与一把橙色椅子，胶片颗粒，上方留白，不加文字。", "Summer photography exhibition by the sea. A single orange chair, blue water, film grain. Leave room at the top, no text.")
        case .fragrance:
            return language.tr("磨砂玻璃香水瓶立在浅色石材上，清晨侧光，淡绿色植物投影，干净的产品摄影，无文字。", "Frosted perfume bottle on pale stone. Morning side light, soft green botanical shadows, clean product photography, no type.")
        case .coffee:
            return language.tr("独立咖啡品牌的秋季横幅，右侧一杯深烘咖啡与红棕色陶器，左半边留白，柔和自然光，无文字。", "Autumn coffee banner. Dark roast and russet ceramics on the right, negative space on the left, soft daylight, no text.")
        case .jazz:
            return language.tr("爵士乐演出海报，朱红纸面，黑色同心弧线在画面右侧错位重复，左上角一枚米白圆点，丝网印刷质感，无文字。", "Jazz concert poster on vermilion paper. Offset concentric black arcs on the right, one cream dot at top left. Screenprint texture, no type.")
        case .alpine:
            return language.tr("氛围音乐专辑封面，日落时层叠的蓝色雪山，浅粉色的天空，山峰后方一轮奶白色太阳，复古旅行版画，无文字。", "Ambient album sleeve. Layered blue peaks under a pale pink sky, cream sun behind the summit. Vintage travel print, no lettering.")
        case .architecture:
            return language.tr("横幅建筑摄影，清水混凝土展厅里一道高而窄的拱门，午后暖光斜穿过门洞，深色长影，克制的几何构图，无文字。", "Wide architectural photograph of a slender arch in a concrete gallery. Warm afternoon light, long diagonal shadows, quiet geometry, no type.")
        }
    }
}

private struct BriefPrint: View {
    let motif: BriefMotif
    var body: some View {
        Canvas { context, size in
            context.scaleBy(x: size.width / 100, y: size.height / 100)
            func rect(_ x: CGFloat, _ y: CGFloat, _ w: CGFloat, _ h: CGFloat, _ radius: CGFloat = 0) -> Path {
                Path(roundedRect: CGRect(x: x, y: y, width: w, height: h), cornerRadius: radius)
            }
            func oval(_ x: CGFloat, _ y: CGFloat, _ w: CGFloat, _ h: CGFloat) -> Path {
                Path(ellipseIn: CGRect(x: x, y: y, width: w, height: h))
            }
            func polygon(_ positions: [CGFloat]) -> Path {
                Path { path in
                    path.move(to: CGPoint(x: positions[0], y: positions[1]))
                    for i in stride(from: 2, to: positions.count, by: 2) {
                        path.addLine(to: CGPoint(x: positions[i], y: positions[i+1]))
                    }
                    path.closeSubpath()
                }
            }
            func fill(_ path: Path, _ color: UInt32, _ alpha: Double = 1) {
                context.fill(path, with: .color(Color(hex: color, alpha: alpha)))
            }
            func tint(_ path: Path, _ from: UInt32, _ to: UInt32, _ x: CGFloat, _ y: CGFloat, _ u: CGFloat, _ v: CGFloat) {
                context.fill(path, with: .linearGradient(Gradient(colors: [Color(hex: from), Color(hex: to)]),
                             startPoint: CGPoint(x: x, y: y), endPoint: CGPoint(x: u, y: v)))
            }
            let paper = rect(0, 0, 100, 100)
            switch motif {
            case .coast:
                tint(paper, 0x8FCAE4, 0xFEF2D4, 0, 0, 0, 45)
                tint(rect(0, 39, 100, 61), 0x104C8C, 0x418FA7, 0, 39, 0, 73)
                for i in 0..<26 {
                    fill(rect(CGFloat((i * 37) % 104), CGFloat(40 + (i * 7) % 29), CGFloat(2 + i % 10), 0.65), 0xFEF6C7, 0.58)
                }
                fill(polygon([0,73,100,64,100,100,0,100]), 0xE8D6B6)
                fill(polygon([34,82,57,79,101,86,101,90]), 0x735E54, 0.5)
                for x: CGFloat in [34, 57] {
                    fill(polygon([x,59,x+3,59,x+2,83,x-1,83]), 0xA83818)
                }
                fill(polygon([32,42,59,38,60,62,35,65]), 0xFF5614)
                fill(polygon([35,65,60,62,70,66,45,70]), 0xFF8C2B)
                fill(polygon([44,70,70,66,70,69,46,73]), 0xC33E11)
                fill(rect(45,70,3,18), 0xE6450D)
                fill(rect(67,67,3,17), 0xBB3C10)
            case .fragrance:
                tint(paper, 0x87926B, 0xFFF2D4, 0, 0, 72, 60)
                fill(polygon([0,66,100,55,100,100,0,100]), 0xEADFC8)
                fill(polygon([39,81,68,74,102,80,102,87]), 0x706640, 0.46)
                for i in 0..<5 {
                    let y = CGFloat(i) * 15
                    fill(polygon([0,y,27+y/3,y+18,11,y+14,0,y+9]), 0x384729, 0.26)
                }
                tint(rect(30,35,42,47,6), 0xFDF9E6, 0x879763, 32, 34, 69, 83)
                fill(rect(33,39,2,38,1), 0xFFFFFF, 0.8)
                fill(rect(67,39,2,38,1), 0x5A6036, 0.45)
                fill(rect(38,47,26,22,1), 0xF9F2DC)
                fill(rect(44,54,14,2), 0x41442B)
                fill(rect(47,60,8,1), 0x888461)
                tint(rect(42,23,18,12), 0xAA8747, 0xF8EDBC, 42, 25, 60, 25)
                tint(rect(37,12,28,17,2), 0x45422D, 0x141A13, 37, 12, 63, 27)
            case .coffee:
                tint(paper, 0xDB8E5B, 0x8F402C, 0, 12, 100, 90)
                fill(polygon([0,0,82,0,0,76]), 0xF3B77D, 0.5)
                fill(polygon([38,41,87,65,54,100,0,100,0,94]), 0x4B1C17, 0.68)
                fill(oval(19,14,76,76), 0xB76342)
                fill(oval(19,12,76,76), 0xDC9770)
                tint(oval(22,15,70,70), 0x8B3724, 0xF5B08A, 25, 9, 87, 83)
                fill(rect(24,45,22,11,5), 0xFFF0CE)
                fill(oval(32,26,50,50), 0xF9E8CD)
                fill(oval(36,30,42,42), 0xC6692B)
                tint(oval(38,32,39,39), 0x160D0A, 0x622E17, 45, 41, 72, 66)
                fill(oval(60,37,10,3), 0xF1B275, 0.45)
            case .jazz:
                fill(paper, 0xF64E32)
                fill(oval(12,12,22,22), 0xFFF3CE)
                for i in 0..<9 {
                    let shift = CGFloat(i) * 8
                    context.stroke(oval(8+shift,6+shift/2,143-shift,146-shift),
                                   with: .color(Color(hex: 0x191918)), lineWidth: 4.5)
                }
            case .alpine:
                tint(paper, 0xDF95A9, 0xF9DAC2, 0, 0, 0, 65)
                fill(oval(42,17,37,37), 0xFFF7DF)
                fill(polygon([0,52,25,30,45,48,72,33,100,51,100,100,0,100]), 0x807CA3)
                fill(polygon([0,64,44,42,66,56,100,44,100,100,0,100]), 0x3F6193)
                fill(polygon([12,58,44,42,53,48,42,45,38,52,36,49]), 0xF6DACC)
                fill(polygon([0,68,17,61,44,79,84,57,100,63,100,100,0,100]), 0x162F60)
            case .architecture:
                tint(paper, 0xB3724B, 0xFBD3A7, 0, 0, 87, 37)
                fill(polygon([0,0,67,0,0,73]), 0x4F3429, 0.45)
                fill(polygon([0,81,100,70,100,100,0,100]), 0x905539)
                fill(oval(42,14,35,38), 0x49281E)
                fill(rect(42,33,35,44), 0x49281E)
                fill(oval(50,19,27,34), 0xFFF2D0)
                fill(rect(50,35,27,42), 0xFFF2D0)
                fill(polygon([50,77,77,77,29,100,0,100]), 0xFCE4B0)
            }
        }
        .clipShape(RoundedRectangle(cornerRadius: 9, style: .continuous))
        .accessibilityHidden(true)
    }
}

struct CanvasExamples: View {
    let theme: InstrumentTheme
    let language: AppLanguage
    let activeBrief: String
    let activeRatio: StudioAspectRatio
    let pick: (String, StudioAspectRatio) -> Void
    @State private var alternate = false
    @State private var hovered: BriefMotif?
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    var body: some View {
        VStack(alignment: .leading, spacing: 3) {
            HStack {
                Text(language.tr("设计示例", "Sample briefs"))
                    .font(.system(size: 12, weight: .medium))
                Spacer()
                Button {
                    withAnimation(reduceMotion ? nil : DS.Motion.tabSpring) { alternate.toggle() }
                } label: {
                    HStack(spacing: 5) {
                        PicavinciIcon(symbol: .refresh, size: 14, strokeWidth: 1.7)
                            .rotationEffect(.degrees(alternate && !reduceMotion ? 180 : 0))
                        Text(language.tr("换一组", "More ideas")).font(.system(size: 11.5))
                    }.padding(.horizontal, 6).frame(height: 26)
                }
                .buttonStyle(CanvasToolStyle(theme: theme))
            }
            .foregroundStyle(theme.boardMuted).padding(.leading, 8).padding(.trailing, 2)
            ForEach(Array(BriefMotif.allCases.dropFirst(alternate ? 3 : 0).prefix(3)), id: \.rawValue) { print in
                row(print).transition(.opacity)
            }
        }
    }

    private func row(_ print: BriefMotif) -> some View {
        let active = activeRatio == print.ratio && activeBrief == print.brief(language)
        let over = hovered == print
        return Button { pick(print.brief(language), print.ratio) } label: {
            HStack(spacing: 13) {
                BriefPrint(motif: print)
                    .frame(width: 51, height: 51)
                    .scaleEffect(over && !reduceMotion ? 1.04 : 1)
                VStack(alignment: .leading, spacing: 5) {
                    Text(print.title(language))
                        .font(.system(size: 13.5, weight: .medium))
                        .foregroundStyle(theme.boardInk)
                    Text(print.format(language) + "  ·  " + print.ratio.rawValue)
                        .font(.system(size: 11.5, weight: .regular))
                        .foregroundStyle(theme.boardMuted)
                }
                Spacer()
                Image(systemName: active ? "checkmark" : "arrow.up.left")
                    .font(.system(size: 12, weight: .medium))
                    .foregroundStyle(active || over ? theme.boardInk : theme.boardMuted.opacity(0.6))
                    .offset(x: over && !reduceMotion ? -2 : 0, y: over && !reduceMotion ? -2 : 0)
                    .padding(.trailing, 5)
            }
            .padding(8)
            .background(active ? theme.boardField : .clear, in: RoundedRectangle(cornerRadius: 14))
            .animation(reduceMotion ? nil : DS.Motion.quickSpring, value: over)
        }
        .buttonStyle(CanvasToolStyle(theme: theme, radius: 14))
        .onHover { hovered = $0 ? print : nil }
        .help(print.brief(language))
    }
}
