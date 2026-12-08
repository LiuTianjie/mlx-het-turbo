import CoreGraphics
import Foundation
import ImageIO
import UniformTypeIdentifiers

// Generates a Dieter Rams / Apple Pro matte obsidian macOS AppIcon.iconset
// with precision geometric GPU + ANE weave and Braun Signal Terracotta index mark.

func drawIcon(pixelSize: Int) -> CGImage? {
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

    // Subtle soft drop shadow beneath icon plate
    ctx.saveGState()
    ctx.setShadow(
        offset: CGSize(width: 0, height: -s * 0.014),
        blur: s * 0.032,
        color: CGColor(red: 0, green: 0, blue: 0, alpha: 0.28)
    )
    let outerPath = CGPath(roundedRect: box, cornerWidth: cornerRadius, cornerHeight: cornerRadius, transform: nil)
    ctx.addPath(outerPath)
    ctx.setFillColor(CGColor(red: 24 / 255, green: 24 / 255, blue: 22 / 255, alpha: 1))
    ctx.fillPath()
    ctx.restoreGState()

    // Clip to squircle plate for matte obsidian studio gradient & precision hardware geometry
    ctx.saveGState()
    ctx.addPath(outerPath)
    ctx.clip()

    let bgColors = [
        CGColor(red: 36 / 255, green: 36 / 255, blue: 33 / 255, alpha: 1),
        CGColor(red: 20 / 255, green: 20 / 255, blue: 18 / 255, alpha: 1)
    ] as CFArray
    if let grad = CGGradient(colorsSpace: colorSpace, colors: bgColors, locations: [0.0, 1.0]) {
        ctx.drawLinearGradient(
            grad,
            start: CGPoint(x: box.midX, y: box.maxY),
            end: CGPoint(x: box.midX, y: box.minY),
            options: []
        )
    }

    // Subtle recessed architectural grid rule inside plate
    let innerPad = box.width * 0.145
    let gridRect = box.insetBy(dx: innerPad, dy: innerPad)
    let gridCorner = box.width * 0.07
    let gridPath = CGPath(roundedRect: gridRect, cornerWidth: gridCorner, cornerHeight: gridCorner, transform: nil)
    ctx.addPath(gridPath)
    ctx.setStrokeColor(CGColor(red: 242 / 255, green: 240 / 255, blue: 234 / 255, alpha: 0.09))
    ctx.setLineWidth(max(1.0, s * 0.004))
    ctx.strokePath()

    // Precision geometric GPU + ANE weave blocks (mirrors in-app BrandMarkView)
    let contentPad = box.width * 0.23
    let c = box.insetBy(dx: contentPad, dy: contentPad)
    let gap = c.width * 0.11
    let leftW = c.width * 0.36
    let rightX = c.minX + leftW + gap
    let rightW = c.width - leftW - gap
    let topH = c.height * 0.44
    let botH = c.height - topH - gap
    let blockR = c.width * 0.085

    // Left vertical monolithic column (Metal GPU) — warm alabaster
    let leftRect = CGRect(x: c.minX, y: c.minY, width: leftW, height: c.height)
    ctx.addPath(CGPath(roundedRect: leftRect, cornerWidth: blockR, cornerHeight: blockR, transform: nil))
    ctx.setFillColor(CGColor(red: 242 / 255, green: 240 / 255, blue: 234 / 255, alpha: 0.96))
    ctx.fillPath()

    // Top-right horizontal compute module (16-Core ANE) — brushed warm slate
    let topRightRect = CGRect(x: rightX, y: c.minY + botH + gap, width: rightW, height: topH)
    ctx.addPath(CGPath(roundedRect: topRightRect, cornerWidth: blockR, cornerHeight: blockR, transform: nil))
    ctx.setFillColor(CGColor(red: 138 / 255, green: 146 / 255, blue: 152 / 255, alpha: 0.72))
    ctx.fillPath()

    // Bottom-right calibration index block — Braun Signal Terracotta (#C84B31)
    let botRightRect = CGRect(x: rightX, y: c.minY, width: rightW, height: botH)
    ctx.addPath(CGPath(roundedRect: botRightRect, cornerWidth: blockR, cornerHeight: blockR, transform: nil))
    ctx.setFillColor(CGColor(red: 200 / 255, green: 75 / 255, blue: 49 / 255, alpha: 1.0))
    ctx.fillPath()

    // Crisp hairline top edge rim
    ctx.addPath(outerPath)
    ctx.setStrokeColor(CGColor(red: 242 / 255, green: 240 / 255, blue: 234 / 255, alpha: 0.16))
    ctx.setLineWidth(max(1.0, s * 0.008))
    ctx.strokePath()
    ctx.restoreGState()

    return ctx.makeImage()
}

guard CommandLine.arguments.count >= 2 else {
    fputs("Usage: swift make_icon.swift <output_dir.iconset>\n", stderr)
    exit(2)
}

let iconsetURL = URL(fileURLWithPath: CommandLine.arguments[1], isDirectory: true)
try FileManager.default.createDirectory(at: iconsetURL, withIntermediateDirectories: true)

let entries: [(String, Int)] = [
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

for (filename, px) in entries {
    guard let image = drawIcon(pixelSize: px) else {
        fputs("Failed to render \(filename)\n", stderr)
        exit(1)
    }
    let outURL = iconsetURL.appendingPathComponent(filename)
    guard let dest = CGImageDestinationCreateWithURL(
        outURL as CFURL,
        UTType.png.identifier as CFString,
        1,
        nil
    ) else {
        fputs("Failed to open PNG destination for \(filename)\n", stderr)
        exit(1)
    }
    CGImageDestinationAddImage(dest, image, nil)
    guard CGImageDestinationFinalize(dest) else {
        fputs("Failed to finalize PNG for \(filename)\n", stderr)
        exit(1)
    }
}
