import CoreGraphics
import Foundation
import ImageIO
import UniformTypeIdentifiers

// Generates the Picavinci macOS AppIcon.iconset from the official PicavinciLogo.png artwork:
// Framed with Apple-standard macOS 9.7% inset margin, continuous squircle clip, soft drop shadow,
// and subtle specular rim so it sits crisply in the Dock and Finder.

func loadOfficialLogoCGImage(scriptDir: URL) -> CGImage? {
    let logoURL = scriptDir.appendingPathComponent("Resources/PicavinciLogo.png")
    guard let src = CGImageSourceCreateWithURL(logoURL as CFURL, nil) else {
        return nil
    }
    return CGImageSourceCreateImageAtIndex(src, 0, nil)
}

func drawIcon(pixelSize: Int, logoImage: CGImage?) -> CGImage? {
    let s = CGFloat(pixelSize)
    let colorSpace = CGColorSpaceCreateDeviceRGB()
    let bitmapInfo = CGImageAlphaInfo.premultipliedLast.rawValue
    guard let ctx = CGContext(
        data: nil,
        width: pixelSize,
        height: pixelSize,
        bitsPerComponent: 8,
        bytesPerRow: 0,
        space: colorSpace,
        bitmapInfo: bitmapInfo
    ) else {
        return nil
    }

    ctx.setAllowsAntialiasing(true)
    ctx.setShouldAntialias(true)
    ctx.interpolationQuality = .high

    // Standard macOS icon inset (~9.7% margin inside 1024px canvas)
    let inset = s * 0.097
    let box = CGRect(x: inset, y: inset, width: s - inset * 2, height: s - inset * 2)
    let cornerRadius = box.width * 0.225
    let outerPath = CGPath(roundedRect: box, cornerWidth: cornerRadius, cornerHeight: cornerRadius, transform: nil)

    // Calibrated soft macOS Dock drop shadow
    ctx.saveGState()
    ctx.setShadow(
        offset: CGSize(width: 0, height: -s * 0.014),
        blur: s * 0.032,
        color: CGColor(red: 0, green: 0, blue: 0, alpha: 0.30)
    )
    ctx.addPath(outerPath)
    ctx.setFillColor(CGColor(red: 20 / 255, green: 22 / 255, blue: 28 / 255, alpha: 1))
    ctx.fillPath()
    ctx.restoreGState()

    // Clip to continuous squircle and draw official Picavinci artwork slightly oversized to eliminate any source corner edge
    ctx.saveGState()
    ctx.addPath(outerPath)
    ctx.clip()

    if let logo = logoImage {
        let bleed = box.width * 0.015
        let drawRect = box.insetBy(dx: -bleed, dy: -bleed)
        ctx.draw(logo, in: drawRect)
    } else {
        ctx.setFillColor(CGColor(red: 18 / 255, green: 20 / 255, blue: 26 / 255, alpha: 1))
        ctx.fill(box)
    }

    // Subtle top specular hairline matching macOS Sonoma/Tahoe icon lighting
    let innerBorder = box.insetBy(dx: max(0.5, s * 0.002), dy: max(0.5, s * 0.002))
    let innerPath = CGPath(
        roundedRect: innerBorder,
        cornerWidth: max(1, cornerRadius - s * 0.002),
        cornerHeight: max(1, cornerRadius - s * 0.002),
        transform: nil
    )
    ctx.addPath(innerPath)
    ctx.setStrokeColor(CGColor(red: 1, green: 1, blue: 1, alpha: 0.16))
    ctx.setLineWidth(max(1.0, s * 0.004))
    ctx.strokePath()
    ctx.restoreGState()

    return ctx.makeImage()
}

func savePNG(_ image: CGImage, to url: URL) throws {
    guard let dest = CGImageDestinationCreateWithURL(
        url as CFURL,
        UTType.png.identifier as CFString,
        1,
        nil
    ) else {
        throw NSError(domain: "make_icon", code: 1, userInfo: [NSLocalizedDescriptionKey: "Failed to create PNG destination"])
    }
    CGImageDestinationAddImage(dest, image, nil)
    if !CGImageDestinationFinalize(dest) {
        throw NSError(domain: "make_icon", code: 2, userInfo: [NSLocalizedDescriptionKey: "Failed to finalize PNG"])
    }
}

guard CommandLine.arguments.count >= 2 else {
    fputs("Usage: swift make_icon.swift <output.iconset>\n", stderr)
    exit(1)
}

let scriptURL = URL(fileURLWithPath: CommandLine.arguments[0]).standardizedFileURL
let scriptDir = scriptURL.deletingLastPathComponent()
let logoImage = loadOfficialLogoCGImage(scriptDir: scriptDir)
if logoImage == nil {
    fputs("[make_icon] Warning: Resources/PicavinciLogo.png not found at \(scriptDir.path)\n", stderr)
}

let outDir = URL(fileURLWithPath: CommandLine.arguments[1], isDirectory: true)
try FileManager.default.createDirectory(at: outDir, withIntermediateDirectories: true)

let specs: [(String, Int)] = [
    ("icon_16x16.png", 16),
    ("icon_16x16@2x.png", 32),
    ("icon_32x32.png", 32),
    ("icon_32x32@2x.png", 64),
    ("icon_128x128.png", 128),
    ("icon_128x128@2x.png", 256),
    ("icon_256x256.png", 256),
    ("icon_256x256@2x.png", 512),
    ("icon_512x512.png", 512),
    ("icon_512x512@2x.png", 1024)
]

for (filename, size) in specs {
    guard let img = drawIcon(pixelSize: size, logoImage: logoImage) else {
        fputs("Failed to render icon size \(size)\n", stderr)
        exit(1)
    }
    try savePNG(img, to: outDir.appendingPathComponent(filename))
}
