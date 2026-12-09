import SwiftUI

// MARK: - Bespoke Picavinci Optical SVG Icon System (24×24 Geometric Grid, Zero Generic SF Symbols)
// Source SVG assets live in macos/MLXHetTurboApp/Resources/Icons/*.svg

enum PicavinciSymbol: String, CaseIterable, Sendable {
    case sun
    case moon
    case preferences
    case bolt
    case update
    case close
    case check
    case chevronLeft
    case chevronRight
    case chevronDown
    case retouch
    case zoomIn
    case zoomOut
    case copy
    case export
    case finder
    case inspector
    case aperture
    case sparkles
    case seedDice
    case cinema
    case waveform
    case upload
    case brush
    case boxSelect
    case eraser
    case autoMask
    case addRef
    case eyeOn
    case eyeOff
    case undo
    case redo
    case invertMask
    case trash
    case splitCompare
    case play
    case pause
    case volumeOn
    case volumeOff
    case expand
    case search
    case gridDense
    case gridLarge
    case galleryFilmstrip
    case sortRecent
    case multiSelect
    case reuse
    case refresh
    case calibrate
    case memoryChip
    case webBrowser
    case stop
    case download
    case unload
    case code
    case photo

    static func resolve(_ rawName: String) -> PicavinciSymbol? {
        if let direct = PicavinciSymbol(rawValue: rawName) {
            return direct
        }
        switch rawName {
        case "sun.max": return .sun
        case "moon": return .moon
        case "slider.horizontal.3": return .preferences
        case "bolt.fill": return .bolt
        case "bolt": return .bolt
        case "arrow.down.circle.fill": return .update
        case "arrow.down.circle": return .download
        case "xmark": return .close
        case "xmark.circle.fill": return .close
        case "checkmark": return .check
        case "chevron.left": return .chevronLeft
        case "chevron.right": return .chevronRight
        case "chevron.down": return .chevronDown
        case "paintbrush.pointed": return .retouch
        case "paintbrush.pointed.fill": return .brush
        case "plus.magnifyingglass": return .zoomIn
        case "arrow.down.right.and.arrow.up.left": return .zoomOut
        case "doc.on.doc": return .copy
        case "square.and.arrow.down": return .export
        case "folder": return .finder
        case "sidebar.right": return .inspector
        case "camera.aperture": return .aperture
        case "sparkles": return .sparkles
        case "wand.and.stars": return .sparkles
        case "die.face.5": return .seedDice
        case "film": return .cinema
        case "film.fill": return .cinema
        case "film.stack": return .cinema
        case "waveform": return .waveform
        case "photo.badge.plus": return .upload
        case "rectangle.dashed": return .boxSelect
        case "eraser.fill": return .eraser
        case "viewfinder": return .autoMask
        case "photo.on.rectangle.angled": return .addRef
        case "eye": return .eyeOn
        case "eye.fill": return .eyeOn
        case "eye.slash": return .eyeOff
        case "arrow.uturn.backward": return .undo
        case "arrow.uturn.forward": return .redo
        case "circle.lefthalf.filled": return .invertMask
        case "trash": return .trash
        case "rectangle.split.2x1": return .splitCompare
        case "play.fill": return .play
        case "pause.fill": return .pause
        case "speaker.wave.2.fill": return .volumeOn
        case "speaker.slash.fill": return .volumeOff
        case "arrow.up.left.and.arrow.down.right": return .expand
        case "magnifyingglass": return .search
        case "square.grid.3x3": return .gridDense
        case "square.grid.2x2": return .gridLarge
        case "squares.below.rectangle": return .galleryFilmstrip
        case "clock": return .sortRecent
        case "checkmark.circle": return .multiSelect
        case "checkmark.circle.fill": return .multiSelect
        case "arrow.clockwise": return .refresh
        case "arrow.triangle.2.circlepath": return .refresh
        case "gauge.with.dots.needle.67percent": return .calibrate
        case "memorychip": return .memoryChip
        case "safari": return .webBrowser
        case "stop.fill": return .stop
        case "arrow.down": return .download
        case "eject": return .unload
        case "chevron.left.forwardslash.chevron.right": return .code
        case "photo": return .photo
        default:
            return nil
        }
    }

    var primitives: [SVGIconPrimitive] {
        switch self {
        case .sun:
            return [
            .circle(cx: 12, cy: 12, r: 3.6, fill: false, stroke: true, opacity: 1.0),
            .line(x1: 12, y1: 3.2, x2: 12, y2: 5.2, opacity: 1.0),
            .line(x1: 12, y1: 18.8, x2: 12, y2: 20.8, opacity: 1.0),
            .line(x1: 3.2, y1: 12, x2: 5.2, y2: 12, opacity: 1.0),
            .line(x1: 18.8, y1: 12, x2: 20.8, y2: 12, opacity: 1.0),
            .line(x1: 5.8, y1: 5.8, x2: 7.2, y2: 7.2, opacity: 0.85),
            .line(x1: 16.8, y1: 16.8, x2: 18.2, y2: 18.2, opacity: 0.85),
            .line(x1: 18.2, y1: 5.8, x2: 16.8, y2: 7.2, opacity: 0.85),
            .line(x1: 7.2, y1: 16.8, x2: 5.8, y2: 18.2, opacity: 0.85)
            ]
        case .moon:
            return [
            .path("M 19.2 14.4 A 7.6 7.6 0 1 1 9.6 4.8 A 6.2 6.2 0 0 0 19.2 14.4 Z", fill: false, stroke: true, opacity: 1.0)
            ]
        case .preferences:
            return [
            .line(x1: 4, y1: 7, x2: 9, y2: 7, opacity: 1.0),
            .circle(cx: 11.5, cy: 7, r: 2.2, fill: false, stroke: true, opacity: 1.0),
            .line(x1: 14, y1: 7, x2: 20, y2: 7, opacity: 1.0),
            .line(x1: 4, y1: 17, x2: 12, y2: 17, opacity: 1.0),
            .circle(cx: 14.5, cy: 17, r: 2.2, fill: false, stroke: true, opacity: 1.0),
            .line(x1: 17, y1: 17, x2: 20, y2: 17, opacity: 1.0),
            .line(x1: 4, y1: 12, x2: 6, y2: 12, opacity: 0.45),
            .line(x1: 9, y1: 12, x2: 20, y2: 12, opacity: 0.45)
            ]
        case .bolt:
            return [
            .path("M 13.4 3.2 L 5.8 13.0 L 11.4 13.0 L 10.6 20.8 L 18.2 11.0 L 12.6 11.0 Z", fill: true, stroke: false, opacity: 1.0)
            ]
        case .update:
            return [
            .circle(cx: 12, cy: 12, r: 8.2, fill: false, stroke: true, opacity: 0.45),
            .line(x1: 12, y1: 15.8, x2: 12, y2: 8.4, opacity: 1.0),
            .path("M 8.8 11.4 L 12 8.2 L 15.2 11.4", fill: false, stroke: true, opacity: 1.0)
            ]
        case .close:
            return [
            .line(x1: 6.2, y1: 6.2, x2: 17.8, y2: 17.8, opacity: 1.0),
            .line(x1: 17.8, y1: 6.2, x2: 6.2, y2: 17.8, opacity: 1.0)
            ]
        case .check:
            return [
            .path("M 5.4 12.6 L 9.8 17.0 L 18.8 7.4", fill: false, stroke: true, opacity: 1.0)
            ]
        case .chevronLeft:
            return [
            .path("M 14.8 5.6 L 8.4 12.0 L 14.8 18.4", fill: false, stroke: true, opacity: 1.0)
            ]
        case .chevronRight:
            return [
            .path("M 9.2 5.6 L 15.6 12.0 L 9.2 18.4", fill: false, stroke: true, opacity: 1.0)
            ]
        case .chevronDown:
            return [
            .path("M 5.6 9.2 L 12.0 15.6 L 18.4 9.2", fill: false, stroke: true, opacity: 1.0)
            ]
        case .retouch:
            return [
            .path("M 16.4 4.2 L 19.8 7.6 L 9.8 17.6 L 5.2 18.8 L 6.4 14.2 Z", fill: false, stroke: true, opacity: 1.0),
            .line(x1: 13.8, y1: 6.8, x2: 17.2, y2: 10.2, opacity: 0.7),
            .line(x1: 14.2, y1: 19.2, x2: 19.6, y2: 19.2, opacity: 0.55)
            ]
        case .zoomIn:
            return [
            .circle(cx: 10.6, cy: 10.6, r: 6.4, fill: false, stroke: true, opacity: 1.0),
            .line(x1: 15.4, y1: 15.4, x2: 20.0, y2: 20.0, opacity: 1.0),
            .line(x1: 10.6, y1: 7.9, x2: 10.6, y2: 13.3, opacity: 1.0),
            .line(x1: 7.9, y1: 10.6, x2: 13.3, y2: 10.6, opacity: 1.0)
            ]
        case .zoomOut:
            return [
            .circle(cx: 10.6, cy: 10.6, r: 6.4, fill: false, stroke: true, opacity: 1.0),
            .line(x1: 15.4, y1: 15.4, x2: 20.0, y2: 20.0, opacity: 1.0),
            .line(x1: 7.9, y1: 10.6, x2: 13.3, y2: 10.6, opacity: 1.0)
            ]
        case .copy:
            return [
            .rect(x: 8.6, y: 8.6, w: 11.4, h: 11.4, rx: 2.6, fill: false, stroke: true, opacity: 1.0),
            .path("M 15.4 8.6 L 15.4 6.2 A 2.2 2.2 0 0 0 13.2 4.0 L 6.2 4.0 A 2.2 2.2 0 0 0 4.0 6.2 L 4.0 13.2 A 2.2 2.2 0 0 0 6.2 15.4 L 8.6 15.4", fill: false, stroke: true, opacity: 0.65)
            ]
        case .export:
            return [
            .line(x1: 12, y1: 4.2, x2: 12, y2: 14.6, opacity: 1.0),
            .path("M 8.2 11.0 L 12 14.8 L 15.8 11.0", fill: false, stroke: true, opacity: 1.0),
            .path("M 4.6 15.6 L 4.6 17.6 A 2.2 2.2 0 0 0 6.8 19.8 L 17.2 19.8 A 2.2 2.2 0 0 0 19.4 17.6 L 19.4 15.6", fill: false, stroke: true, opacity: 1.0)
            ]
        case .finder:
            return [
            .path("M 3.6 7.4 A 2.0 2.0 0 0 1 5.6 5.4 L 9.4 5.4 L 11.4 7.6 L 18.4 7.6 A 2.0 2.0 0 0 1 20.4 9.6 L 20.4 16.8 A 2.0 2.0 0 0 1 18.4 18.8 L 5.6 18.8 A 2.0 2.0 0 0 1 3.6 16.8 Z", fill: false, stroke: true, opacity: 1.0)
            ]
        case .inspector:
            return [
            .rect(x: 3.6, y: 4.6, w: 16.8, h: 14.8, rx: 2.8, fill: false, stroke: true, opacity: 1.0),
            .line(x1: 14.4, y1: 4.8, x2: 14.4, y2: 19.2, opacity: 1.0),
            .line(x1: 16.6, y1: 9.2, x2: 18.2, y2: 9.2, opacity: 0.65),
            .line(x1: 16.6, y1: 12.2, x2: 18.2, y2: 12.2, opacity: 0.65)
            ]
        case .aperture:
            return [
            .circle(cx: 12, cy: 12, r: 8.4, fill: false, stroke: true, opacity: 1.0),
            .line(x1: 13.8, y1: 8.9, x2: 17.6, y2: 15.4, opacity: 0.85),
            .line(x1: 10.2, y1: 8.9, x2: 17.8, y2: 8.9, opacity: 0.85),
            .line(x1: 8.4, y1: 12.0, x2: 12.2, y2: 5.5, opacity: 0.85),
            .line(x1: 10.2, y1: 15.1, x2: 6.4, y2: 8.6, opacity: 0.85),
            .line(x1: 13.8, y1: 15.1, x2: 6.2, y2: 15.1, opacity: 0.85),
            .line(x1: 15.6, y1: 12.0, x2: 11.8, y2: 18.5, opacity: 0.85)
            ]
        case .sparkles:
            return [
            .path("M 12 3.2 C 12.4 8.2 15.8 11.6 20.8 12.0 C 15.8 12.4 12.4 15.8 12.0 20.8 C 11.6 15.8 8.2 12.4 3.2 12.0 C 8.2 11.6 11.6 8.2 12 3.2 Z", fill: true, stroke: false, opacity: 1.0)
            ]
        case .seedDice:
            return [
            .rect(x: 4.4, y: 4.4, w: 15.2, h: 15.2, rx: 3.6, fill: false, stroke: true, opacity: 1.0),
            .circle(cx: 8.6, cy: 8.6, r: 1.15, fill: true, stroke: false, opacity: 1.0),
            .circle(cx: 15.4, cy: 8.6, r: 1.15, fill: true, stroke: false, opacity: 1.0),
            .circle(cx: 12.0, cy: 12.0, r: 1.25, fill: true, stroke: false, opacity: 1.0),
            .circle(cx: 8.6, cy: 15.4, r: 1.15, fill: true, stroke: false, opacity: 1.0),
            .circle(cx: 15.4, cy: 15.4, r: 1.15, fill: true, stroke: false, opacity: 1.0)
            ]
        case .cinema:
            return [
            .rect(x: 3.4, y: 5.4, w: 17.2, h: 13.2, rx: 2.6, fill: false, stroke: true, opacity: 1.0),
            .line(x1: 7.4, y1: 5.6, x2: 7.4, y2: 18.4, opacity: 0.65),
            .line(x1: 16.6, y1: 5.6, x2: 16.6, y2: 18.4, opacity: 0.65),
            .line(x1: 3.6, y1: 9.6, x2: 7.2, y2: 9.6, opacity: 0.65),
            .line(x1: 3.6, y1: 14.4, x2: 7.2, y2: 14.4, opacity: 0.65),
            .line(x1: 16.8, y1: 9.6, x2: 20.4, y2: 9.6, opacity: 0.65),
            .line(x1: 16.8, y1: 14.4, x2: 20.4, y2: 14.4, opacity: 0.65)
            ]
        case .waveform:
            return [
            .line(x1: 4.4, y1: 10.0, x2: 4.4, y2: 14.0, opacity: 0.75),
            .line(x1: 8.2, y1: 6.8, x2: 8.2, y2: 17.2, opacity: 0.95),
            .line(x1: 12.0, y1: 4.2, x2: 12.0, y2: 19.8, opacity: 1.0),
            .line(x1: 15.8, y1: 7.4, x2: 15.8, y2: 16.6, opacity: 0.95),
            .line(x1: 19.6, y1: 10.2, x2: 19.6, y2: 13.8, opacity: 0.75)
            ]
        case .upload:
            return [
            .rect(x: 4.0, y: 4.4, w: 16.0, h: 15.2, rx: 3.0, fill: false, stroke: true, opacity: 0.55),
            .line(x1: 12, y1: 15.4, x2: 12, y2: 8.8, opacity: 1.0),
            .path("M 8.8 11.6 L 12 8.4 L 15.2 11.6", fill: false, stroke: true, opacity: 1.0)
            ]
        case .brush:
            return [
            .path("M 18.6 4.6 C 19.6 5.6 19.6 7.2 18.6 8.2 L 11.6 15.2 L 8.8 12.4 L 15.8 5.4 C 16.8 4.4 17.8 4.0 18.6 4.6 Z", fill: false, stroke: true, opacity: 1.0),
            .path("M 8.8 12.4 C 6.6 12.8 5.2 14.4 5.2 16.4 C 5.2 17.6 4.5 18.4 3.8 18.8 C 5.6 19.4 7.8 19.4 9.4 18.2 C 10.8 17.2 11.4 16.2 11.6 15.2 Z", fill: false, stroke: true, opacity: 1.0)
            ]
        case .boxSelect:
            return [
            .path("M 4.4 8.6 L 4.4 6.2 A 1.8 1.8 0 0 1 6.2 4.4 L 8.6 4.4", fill: false, stroke: true, opacity: 1.0),
            .path("M 15.4 4.4 L 17.8 4.4 A 1.8 1.8 0 0 1 19.6 6.2 L 19.6 8.6", fill: false, stroke: true, opacity: 1.0),
            .path("M 19.6 15.4 L 19.6 17.8 A 1.8 1.8 0 0 1 17.8 19.6 L 15.4 19.6", fill: false, stroke: true, opacity: 1.0),
            .path("M 8.6 19.6 L 6.2 19.6 A 1.8 1.8 0 0 1 4.4 17.8 L 4.4 15.4", fill: false, stroke: true, opacity: 1.0),
            .line(x1: 10.2, y1: 12, x2: 13.8, y2: 12, opacity: 0.55),
            .line(x1: 12, y1: 10.2, x2: 12, y2: 13.8, opacity: 0.55)
            ]
        case .eraser:
            return [
            .path("M 14.4 4.8 L 19.6 10.0 L 11.4 18.2 L 6.8 18.2 L 4.4 15.8 L 14.4 4.8 Z", fill: false, stroke: true, opacity: 1.0),
            .line(x1: 10.4, y1: 9.0, x2: 15.6, y2: 14.2, opacity: 0.75),
            .line(x1: 11.4, y1: 18.2, x2: 19.4, y2: 18.2, opacity: 0.65)
            ]
        case .autoMask:
            return [
            .path("M 4.2 8.4 L 4.2 6.0 A 1.8 1.8 0 0 1 6.0 4.2 L 8.4 4.2", fill: false, stroke: true, opacity: 0.85),
            .path("M 15.6 4.2 L 18.0 4.2 A 1.8 1.8 0 0 1 19.8 6.0 L 19.8 8.4", fill: false, stroke: true, opacity: 0.85),
            .path("M 19.8 15.6 L 19.8 18.0 A 1.8 1.8 0 0 1 18.0 19.8 L 15.6 19.8", fill: false, stroke: true, opacity: 0.85),
            .path("M 8.4 19.8 L 6.0 19.8 A 1.8 1.8 0 0 1 4.2 18.0 L 4.2 15.6", fill: false, stroke: true, opacity: 0.85),
            .path("M 12 7.2 C 12.2 10.0 14.0 11.8 16.8 12.0 C 14.0 12.2 12.2 14.0 12.0 16.8 C 11.8 14.0 10.0 12.2 7.2 12.0 C 10.0 11.8 11.8 10.0 12 7.2 Z", fill: true, stroke: false, opacity: 1.0)
            ]
        case .addRef:
            return [
            .rect(x: 3.8, y: 4.8, w: 14.4, h: 14.4, rx: 2.8, fill: false, stroke: true, opacity: 1.0),
            .circle(cx: 8.2, cy: 9.2, r: 1.3, fill: true, stroke: false, opacity: 0.75),
            .path("M 4.4 16.2 L 8.8 12.2 L 12.2 15.4 L 14.8 13.0 L 17.8 15.8", fill: false, stroke: true, opacity: 0.75),
            .line(x1: 19.4, y1: 5.2, x2: 19.4, y2: 9.6, opacity: 1.0),
            .line(x1: 17.2, y1: 7.4, x2: 21.6, y2: 7.4, opacity: 1.0)
            ]
        case .eyeOn:
            return [
            .path("M 3.2 12.0 C 5.4 7.8 8.4 6.2 12.0 6.2 C 15.6 6.2 18.6 7.8 20.8 12.0 C 18.6 16.2 15.6 17.8 12.0 17.8 C 8.4 17.8 5.4 16.2 3.2 12.0 Z", fill: false, stroke: true, opacity: 1.0),
            .circle(cx: 12, cy: 12, r: 2.8, fill: false, stroke: true, opacity: 1.0)
            ]
        case .eyeOff:
            return [
            .path("M 3.2 12.0 C 5.4 7.8 8.4 6.2 12.0 6.2 C 15.6 6.2 18.6 7.8 20.8 12.0 C 18.6 16.2 15.6 17.8 12.0 17.8 C 8.4 17.8 5.4 16.2 3.2 12.0 Z", fill: false, stroke: true, opacity: 0.65),
            .line(x1: 4.6, y1: 4.6, x2: 19.4, y2: 19.4, opacity: 1.0)
            ]
        case .undo:
            return [
            .path("M 8.2 7.2 L 4.4 10.6 L 8.2 14.0", fill: false, stroke: true, opacity: 1.0),
            .path("M 5.0 10.6 L 14.2 10.6 A 4.8 4.8 0 0 1 19.0 15.4 L 19.0 15.8 A 3.4 3.4 0 0 1 15.6 19.2 L 11.4 19.2", fill: false, stroke: true, opacity: 1.0)
            ]
        case .redo:
            return [
            .path("M 15.8 7.2 L 19.6 10.6 L 15.8 14.0", fill: false, stroke: true, opacity: 1.0),
            .path("M 19.0 10.6 L 9.8 10.6 A 4.8 4.8 0 0 0 5.0 15.4 L 5.0 15.8 A 3.4 3.4 0 0 0 8.4 19.2 L 12.6 19.2", fill: false, stroke: true, opacity: 1.0)
            ]
        case .invertMask:
            return [
            .circle(cx: 12, cy: 12, r: 8.0, fill: false, stroke: true, opacity: 1.0),
            .path("M 12 4.0 A 8.0 8.0 0 0 1 12 20.0 Z", fill: true, stroke: false, opacity: 0.92)
            ]
        case .trash:
            return [
            .line(x1: 4.4, y1: 6.8, x2: 19.6, y2: 6.8, opacity: 1.0),
            .path("M 9.2 6.8 L 9.2 5.0 A 1.2 1.2 0 0 1 10.4 3.8 L 13.6 3.8 A 1.2 1.2 0 0 1 14.8 5.0 L 14.8 6.8", fill: false, stroke: true, opacity: 1.0),
            .path("M 6.4 6.8 L 7.2 18.2 A 2.0 2.0 0 0 0 9.2 20.0 L 14.8 20.0 A 2.0 2.0 0 0 0 16.8 18.2 L 17.6 6.8", fill: false, stroke: true, opacity: 1.0),
            .line(x1: 10.2, y1: 10.4, x2: 10.2, y2: 16.4, opacity: 0.65),
            .line(x1: 13.8, y1: 10.4, x2: 13.8, y2: 16.4, opacity: 0.65)
            ]
        case .splitCompare:
            return [
            .line(x1: 12, y1: 3.8, x2: 12, y2: 20.2, opacity: 1.0),
            .path("M 8.6 9.0 L 5.6 12.0 L 8.6 15.0", fill: false, stroke: true, opacity: 1.0),
            .path("M 15.4 9.0 L 18.4 12.0 L 15.4 15.0", fill: false, stroke: true, opacity: 1.0)
            ]
        case .play:
            return [
            .path("M 7.8 5.6 L 18.6 12.0 L 7.8 18.4 Z", fill: true, stroke: false, opacity: 1.0)
            ]
        case .pause:
            return [
            .rect(x: 6.8, y: 5.4, w: 3.4, h: 13.2, rx: 1.2, fill: true, stroke: false, opacity: 1.0),
            .rect(x: 13.8, y: 5.4, w: 3.4, h: 13.2, rx: 1.2, fill: true, stroke: false, opacity: 1.0)
            ]
        case .volumeOn:
            return [
            .path("M 4.4 9.6 L 8.2 9.6 L 13.2 5.4 L 13.2 18.6 L 8.2 14.4 L 4.4 14.4 Z", fill: false, stroke: true, opacity: 1.0),
            .path("M 16.4 9.2 A 4.2 4.2 0 0 1 16.4 14.8", fill: false, stroke: true, opacity: 0.9),
            .path("M 18.8 6.8 A 7.6 7.6 0 0 1 18.8 17.2", fill: false, stroke: true, opacity: 0.55)
            ]
        case .volumeOff:
            return [
            .path("M 4.4 9.6 L 8.2 9.6 L 13.2 5.4 L 13.2 18.6 L 8.2 14.4 L 4.4 14.4 Z", fill: false, stroke: true, opacity: 0.75),
            .line(x1: 16.4, y1: 9.4, x2: 20.4, y2: 14.6, opacity: 1.0),
            .line(x1: 20.4, y1: 9.4, x2: 16.4, y2: 14.6, opacity: 1.0)
            ]
        case .expand:
            return [
            .path("M 14.4 4.8 L 19.2 4.8 L 19.2 9.6", fill: false, stroke: true, opacity: 1.0),
            .line(x1: 19.0, y1: 5.0, x2: 13.8, y2: 10.2, opacity: 1.0),
            .path("M 9.6 19.2 L 4.8 19.2 L 4.8 14.4", fill: false, stroke: true, opacity: 1.0),
            .line(x1: 5.0, y1: 19.0, x2: 10.2, y2: 13.8, opacity: 1.0)
            ]
        case .search:
            return [
            .circle(cx: 10.8, cy: 10.8, r: 6.2, fill: false, stroke: true, opacity: 1.0),
            .line(x1: 15.6, y1: 15.6, x2: 19.8, y2: 19.8, opacity: 1.0)
            ]
        case .gridDense:
            return [
            .rect(x: 4.0, y: 4.0, w: 4.0, h: 4.0, rx: 1.0, fill: true, stroke: false, opacity: 0.9),
            .rect(x: 10.0, y: 4.0, w: 4.0, h: 4.0, rx: 1.0, fill: true, stroke: false, opacity: 0.9),
            .rect(x: 16.0, y: 4.0, w: 4.0, h: 4.0, rx: 1.0, fill: true, stroke: false, opacity: 0.9),
            .rect(x: 4.0, y: 10.0, w: 4.0, h: 4.0, rx: 1.0, fill: true, stroke: false, opacity: 0.9),
            .rect(x: 10.0, y: 10.0, w: 4.0, h: 4.0, rx: 1.0, fill: true, stroke: false, opacity: 0.9),
            .rect(x: 16.0, y: 10.0, w: 4.0, h: 4.0, rx: 1.0, fill: true, stroke: false, opacity: 0.9),
            .rect(x: 4.0, y: 16.0, w: 4.0, h: 4.0, rx: 1.0, fill: true, stroke: false, opacity: 0.9),
            .rect(x: 10.0, y: 16.0, w: 4.0, h: 4.0, rx: 1.0, fill: true, stroke: false, opacity: 0.9),
            .rect(x: 16.0, y: 16.0, w: 4.0, h: 4.0, rx: 1.0, fill: true, stroke: false, opacity: 0.9)
            ]
        case .gridLarge:
            return [
            .rect(x: 4.2, y: 4.2, w: 6.6, h: 6.6, rx: 1.8, fill: false, stroke: true, opacity: 1.0),
            .rect(x: 13.2, y: 4.2, w: 6.6, h: 6.6, rx: 1.8, fill: false, stroke: true, opacity: 1.0),
            .rect(x: 4.2, y: 13.2, w: 6.6, h: 6.6, rx: 1.8, fill: false, stroke: true, opacity: 1.0),
            .rect(x: 13.2, y: 13.2, w: 6.6, h: 6.6, rx: 1.8, fill: false, stroke: true, opacity: 1.0)
            ]
        case .galleryFilmstrip:
            return [
            .rect(x: 4.2, y: 4.2, w: 15.6, h: 10.4, rx: 2.2, fill: false, stroke: true, opacity: 1.0),
            .rect(x: 4.2, y: 17.0, w: 4.0, h: 2.8, rx: 0.9, fill: true, stroke: false, opacity: 0.65),
            .rect(x: 10.0, y: 17.0, w: 4.0, h: 2.8, rx: 0.9, fill: true, stroke: false, opacity: 1.0),
            .rect(x: 15.8, y: 17.0, w: 4.0, h: 2.8, rx: 0.9, fill: true, stroke: false, opacity: 0.65)
            ]
        case .sortRecent:
            return [
            .circle(cx: 12, cy: 12, r: 8.0, fill: false, stroke: true, opacity: 1.0),
            .line(x1: 12, y1: 7.6, x2: 12, y2: 12.2, opacity: 1.0),
            .line(x1: 12, y1: 12.2, x2: 15.2, y2: 14.0, opacity: 1.0)
            ]
        case .multiSelect:
            return [
            .circle(cx: 12, cy: 12, r: 8.0, fill: false, stroke: true, opacity: 1.0),
            .path("M 8.6 12.2 L 10.9 14.5 L 15.6 9.6", fill: false, stroke: true, opacity: 1.0)
            ]
        case .reuse:
            return [
            .path("M 18.4 9.2 A 7.4 7.4 0 1 0 18.8 14.8", fill: false, stroke: true, opacity: 1.0),
            .path("M 18.4 4.8 L 18.4 9.4 L 13.8 9.4", fill: false, stroke: true, opacity: 1.0)
            ]
        case .refresh:
            return [
            .path("M 19.2 12.0 A 7.2 7.2 0 1 1 17.2 7.0", fill: false, stroke: true, opacity: 1.0),
            .path("M 17.6 3.8 L 17.6 7.6 L 13.8 7.6", fill: false, stroke: true, opacity: 1.0)
            ]
        case .calibrate:
            return [
            .path("M 5.4 17.4 A 8.2 8.2 0 1 1 18.6 17.4", fill: false, stroke: true, opacity: 1.0),
            .line(x1: 12.0, y1: 13.4, x2: 15.8, y2: 8.8, opacity: 1.0),
            .circle(cx: 12.0, cy: 13.8, r: 1.6, fill: true, stroke: false, opacity: 1.0)
            ]
        case .memoryChip:
            return [
            .rect(x: 6.6, y: 6.6, w: 10.8, h: 10.8, rx: 2.2, fill: false, stroke: true, opacity: 1.0),
            .rect(x: 9.6, y: 9.6, w: 4.8, h: 4.8, rx: 1.0, fill: false, stroke: true, opacity: 0.7),
            .line(x1: 9.4, y1: 3.6, x2: 9.4, y2: 6.4, opacity: 0.8),
            .line(x1: 14.6, y1: 3.6, x2: 14.6, y2: 6.4, opacity: 0.8),
            .line(x1: 9.4, y1: 17.6, x2: 9.4, y2: 20.4, opacity: 0.8),
            .line(x1: 14.6, y1: 17.6, x2: 14.6, y2: 20.4, opacity: 0.8),
            .line(x1: 3.6, y1: 9.4, x2: 6.4, y2: 9.4, opacity: 0.8),
            .line(x1: 3.6, y1: 14.6, x2: 6.4, y2: 14.6, opacity: 0.8),
            .line(x1: 17.6, y1: 9.4, x2: 20.4, y2: 9.4, opacity: 0.8),
            .line(x1: 17.6, y1: 14.6, x2: 20.4, y2: 14.6, opacity: 0.8)
            ]
        case .webBrowser:
            return [
            .circle(cx: 12, cy: 12, r: 8.2, fill: false, stroke: true, opacity: 1.0),
            .path("M 15.6 8.4 L 13.4 13.4 L 8.4 15.6 L 10.6 10.6 Z", fill: false, stroke: true, opacity: 1.0)
            ]
        case .stop:
            return [
            .rect(x: 6.2, y: 6.2, w: 11.6, h: 11.6, rx: 2.4, fill: true, stroke: false, opacity: 1.0)
            ]
        case .download:
            return [
            .line(x1: 12, y1: 4.4, x2: 12, y2: 16.0, opacity: 1.0),
            .path("M 7.8 12.2 L 12 16.4 L 16.2 12.2", fill: false, stroke: true, opacity: 1.0),
            .line(x1: 6.0, y1: 19.4, x2: 18.0, y2: 19.4, opacity: 0.75)
            ]
        case .unload:
            return [
            .path("M 12 6.0 L 17.8 13.6 L 6.2 13.6 Z", fill: false, stroke: true, opacity: 1.0),
            .line(x1: 6.2, y1: 17.8, x2: 17.8, y2: 17.8, opacity: 1.0)
            ]
        case .code:
            return [
            .path("M 8.6 7.4 L 4.2 12.0 L 8.6 16.6", fill: false, stroke: true, opacity: 1.0),
            .path("M 15.4 7.4 L 19.8 12.0 L 15.4 16.6", fill: false, stroke: true, opacity: 1.0),
            .line(x1: 13.4, y1: 5.4, x2: 10.6, y2: 18.6, opacity: 0.72)
            ]
        case .photo:
            return [
            .rect(x: 3.8, y: 5.0, w: 16.4, h: 14.0, rx: 2.8, fill: false, stroke: true, opacity: 1.0),
            .circle(cx: 8.6, cy: 9.6, r: 1.4, fill: true, stroke: false, opacity: 0.8),
            .path("M 4.4 16.2 L 9.2 11.8 L 13.2 15.4 L 15.8 13.2 L 19.8 16.4", fill: false, stroke: true, opacity: 0.8)
            ]
        }
    }
}

enum SVGIconPrimitive: Sendable {
    case path(String, fill: Bool, stroke: Bool, opacity: Double)
    case circle(cx: CGFloat, cy: CGFloat, r: CGFloat, fill: Bool, stroke: Bool, opacity: Double)
    case rect(x: CGFloat, y: CGFloat, w: CGFloat, h: CGFloat, rx: CGFloat, fill: Bool, stroke: Bool, opacity: Double)
    case line(x1: CGFloat, y1: CGFloat, x2: CGFloat, y2: CGFloat, opacity: Double)
}

struct PicavinciIcon: View {
    let symbol: PicavinciSymbol
    var size: CGFloat = 15
    var strokeWidth: CGFloat = 1.65

    var body: some View {
        Canvas { ctx, canvasSize in
            let s = min(canvasSize.width, canvasSize.height)
            let scale = s / 24.0
            let ox = (canvasSize.width - s) * 0.5
            let oy = (canvasSize.height - s) * 0.5
            let lw = max(1.0, strokeWidth * scale)
            let style = StrokeStyle(lineWidth: lw, lineCap: .round, lineJoin: .round)

            var transform = CGAffineTransform(translationX: ox, y: oy)
            transform = transform.scaledBy(x: scale, y: scale)

            for prim in symbol.primitives {
                switch prim {
                case let .path(d, fill, stroke, op):
                    let p = SVGPathDecoder.parse(d).applying(transform)
                    var sub = ctx
                    sub.opacity = op
                    if fill {
                        sub.fill(p, with: .foreground)
                    }
                    if stroke {
                        sub.stroke(p, with: .foreground, style: style)
                    }
                case let .circle(cx, cy, r, fill, stroke, op):
                    let rect = CGRect(x: cx - r, y: cy - r, width: r * 2, height: r * 2)
                    let p = Path(ellipseIn: rect).applying(transform)
                    var sub = ctx
                    sub.opacity = op
                    if fill {
                        sub.fill(p, with: .foreground)
                    }
                    if stroke {
                        sub.stroke(p, with: .foreground, style: style)
                    }
                case let .rect(x, y, w, h, rx, fill, stroke, op):
                    let rect = CGRect(x: x, y: y, width: w, height: h)
                    let p = RoundedRectangle(cornerRadius: rx, style: .continuous).path(in: rect).applying(transform)
                    var sub = ctx
                    sub.opacity = op
                    if fill {
                        sub.fill(p, with: .foreground)
                    }
                    if stroke {
                        sub.stroke(p, with: .foreground, style: style)
                    }
                case let .line(x1, y1, x2, y2, op):
                    var p = Path()
                    p.move(to: CGPoint(x: x1, y: y1))
                    p.addLine(to: CGPoint(x: x2, y: y2))
                    let tp = p.applying(transform)
                    var sub = ctx
                    sub.opacity = op
                    sub.stroke(tp, with: .foreground, style: style)
                }
            }
        }
        .frame(width: size, height: size)
        .accessibilityHidden(true)
    }
}

/// Convenience glyph view that routes any custom or legacy symbol name directly to PicavinciIcon SVG geometry.
struct PicavinciGlyph: View {
    let name: String
    var size: CGFloat = 14
    var strokeWidth: CGFloat = 1.65

    var body: some View {
        if let custom = PicavinciSymbol.resolve(name) {
            PicavinciIcon(symbol: custom, size: size, strokeWidth: strokeWidth)
        } else {
            Image(systemName: name)
                .font(.system(size: size * 0.86, weight: .medium))
        }
    }
}

// MARK: - Pure Swift SVG Path Data Decoder (Supports M, L, C, Q, A, Z Commands)

private enum SVGPathDecoder {
    static func parse(_ d: String) -> Path {
        var path = Path()
        let tokens = tokenize(d)
        var idx = 0
        var current = CGPoint.zero
        var subpathStart = CGPoint.zero
        var cmd: Character = " "

        func nextFloat() -> CGFloat {
            guard idx < tokens.count else { return 0 }
            let val = Double(tokens[idx]) ?? 0
            idx += 1
            return CGFloat(val)
        }

        while idx < tokens.count {
            let tok = tokens[idx]
            if tok.count == 1, let ch = tok.first, ch.isLetter {
                cmd = ch
                idx += 1
                if cmd == "Z" || cmd == "z" {
                    path.closeSubpath()
                    current = subpathStart
                }
                continue
            }

            switch cmd {
            case "M":
                let pt = CGPoint(x: nextFloat(), y: nextFloat())
                path.move(to: pt)
                current = pt
                subpathStart = pt
                cmd = "L"
            case "L":
                let pt = CGPoint(x: nextFloat(), y: nextFloat())
                path.addLine(to: pt)
                current = pt
            case "C":
                let c1 = CGPoint(x: nextFloat(), y: nextFloat())
                let c2 = CGPoint(x: nextFloat(), y: nextFloat())
                let end = CGPoint(x: nextFloat(), y: nextFloat())
                path.addCurve(to: end, control1: c1, control2: c2)
                current = end
            case "Q":
                let c1 = CGPoint(x: nextFloat(), y: nextFloat())
                let end = CGPoint(x: nextFloat(), y: nextFloat())
                path.addQuadCurve(to: end, control: c1)
                current = end
            case "A":
                let rx = nextFloat()
                let ry = nextFloat()
                let rotDeg = nextFloat()
                let largeArc = nextFloat() != 0
                let sweep = nextFloat() != 0
                let end = CGPoint(x: nextFloat(), y: nextFloat())
                addSVGArc(
                    to: &path,
                    from: current,
                    to: end,
                    rx: rx,
                    ry: ry,
                    xAxisRotationDegrees: rotDeg,
                    largeArc: largeArc,
                    sweep: sweep
                )
                current = end
            default:
                idx += 1
            }
        }
        return path
    }

    private static func tokenize(_ d: String) -> [String] {
        var out: [String] = []
        var buf = ""
        for ch in d {
            if ch.isLetter {
                if !buf.isEmpty { out.append(buf); buf = "" }
                out.append(String(ch))
            } else if ch == " " || ch == "," || ch == "\t" || ch == "\n" {
                if !buf.isEmpty { out.append(buf); buf = "" }
            } else {
                buf.append(ch)
            }
        }
        if !buf.isEmpty { out.append(buf) }
        return out
    }

    /// Converts an SVG elliptical arc command into exact cubic Bezier segments per W3C SVG 1.1 F.6.5.
    private static func addSVGArc(
        to path: inout Path,
        from p1: CGPoint,
        to p2: CGPoint,
        rx rxIn: CGFloat,
        ry ryIn: CGFloat,
        xAxisRotationDegrees phiDeg: CGFloat,
        largeArc: Bool,
        sweep: Bool
    ) {
        var rx = abs(rxIn)
        var ry = abs(ryIn)
        if rx < 1e-6 || ry < 1e-6 || (abs(p1.x - p2.x) < 1e-6 && abs(p1.y - p2.y) < 1e-6) {
            path.addLine(to: p2)
            return
        }

        let phi = phiDeg * .pi / 180.0
        let cosPhi = cos(phi)
        let sinPhi = sin(phi)

        let dx2 = (p1.x - p2.x) * 0.5
        let dy2 = (p1.y - p2.y) * 0.5
        let x1p = cosPhi * dx2 + sinPhi * dy2
        let y1p = -sinPhi * dx2 + cosPhi * dy2

        let lambda = (x1p * x1p) / (rx * rx) + (y1p * y1p) / (ry * ry)
        if lambda > 1.0 {
            let root = sqrt(lambda)
            rx *= root
            ry *= root
        }

        let rx2 = rx * rx
        let ry2 = ry * ry
        let x1p2 = x1p * x1p
        let y1p2 = y1p * y1p
        let num = max(0, rx2 * ry2 - rx2 * y1p2 - ry2 * x1p2)
        let den = max(1e-9, rx2 * y1p2 + ry2 * x1p2)
        let sign: CGFloat = (largeArc == sweep) ? -1.0 : 1.0
        let coef = sign * sqrt(num / den)
        let cxp = coef * (rx * y1p / ry)
        let cyp = coef * (-ry * x1p / rx)

        let cx = cosPhi * cxp - sinPhi * cyp + (p1.x + p2.x) * 0.5
        let cy = sinPhi * cxp + cosPhi * cyp + (p1.y + p2.y) * 0.5

        func vecAngle(_ ux: CGFloat, _ uy: CGFloat, _ vx: CGFloat, _ vy: CGFloat) -> CGFloat {
            let dot = ux * vx + uy * vy
            let mag = max(1e-9, sqrt(ux * ux + uy * uy) * sqrt(vx * vx + vy * vy))
            let clamped = min(max(dot / mag, -1.0), 1.0)
            let ang = acos(clamped)
            return (ux * vy - uy * vx < 0) ? -ang : ang
        }

        let ux = (x1p - cxp) / rx
        let uy = (y1p - cyp) / ry
        let vx = (-x1p - cxp) / rx
        let vy = (-y1p - cyp) / ry

        let theta1 = vecAngle(1, 0, ux, uy)
        var dTheta = vecAngle(ux, uy, vx, vy)
        if !sweep && dTheta > 0 {
            dTheta -= 2.0 * .pi
        } else if sweep && dTheta < 0 {
            dTheta += 2.0 * .pi
        }

        let segs = max(1, Int(ceil(abs(dTheta) / (.pi * 0.5))))
        let delta = dTheta / CGFloat(segs)
        let alpha = (4.0 / 3.0) * tan(delta * 0.25)

        func mapPoint(_ x: CGFloat, _ y: CGFloat) -> CGPoint {
            CGPoint(
                x: cx + cosPhi * rx * x - sinPhi * ry * y,
                y: cy + sinPhi * rx * x + cosPhi * ry * y
            )
        }

        var t = theta1
        for _ in 0..<segs {
            let tNext = t + delta
            let cosT = cos(t), sinT = sin(t)
            let cosN = cos(tNext), sinN = sin(tNext)
            let c1 = mapPoint(cosT - alpha * sinT, sinT + alpha * cosT)
            let c2 = mapPoint(cosN + alpha * sinN, sinN - alpha * cosN)
            let end = mapPoint(cosN, sinN)
            path.addCurve(to: end, control1: c1, control2: c2)
            t = tNext
        }
    }
}
