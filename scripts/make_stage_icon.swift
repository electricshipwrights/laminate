#!/usr/bin/env swift
import AppKit
import CoreGraphics
import Foundation

// Renders a crisp dark-mode macOS squircle icon for Laminate Stage (stacked translucent glowing layers)
// into a .iconset directory ready for `iconutil -c icns`.

guard CommandLine.arguments.count >= 2 else {
    fputs("Usage: make_stage_icon.swift <out.iconset>\n", stderr)
    exit(2)
}

let outDir = URL(fileURLWithPath: CommandLine.arguments[1], isDirectory: true)
try FileManager.default.createDirectory(at: outDir, withIntermediateDirectories: true)

func renderIcon(size: Int) -> Data? {
    let w = size
    let h = size
    let bytesPerRow = w * 4
    let cs = CGColorSpaceCreateDeviceRGB()
    let bitmapInfo = CGBitmapInfo.byteOrder32Big.rawValue | CGImageAlphaInfo.premultipliedLast.rawValue
    guard let ctx = CGContext(
        data: nil, width: w, height: h, bitsPerComponent: 8, bytesPerRow: bytesPerRow,
        space: cs, bitmapInfo: bitmapInfo
    ) else { return nil }

    let s = CGFloat(size)
    let pad = s * 0.08
    let box = CGRect(x: pad, y: pad, width: s - 2 * pad, height: s - 2 * pad)
    let corner = box.width * 0.225
    let squircle = CGPath(roundedRect: box, cornerWidth: corner, cornerHeight: corner, transform: nil)

    // Deep slate gradient background
    ctx.saveGState()
    ctx.addPath(squircle)
    ctx.clip()
    let bgColors = [
        CGColor(red: 0.055, green: 0.075, blue: 0.115, alpha: 1.0),
        CGColor(red: 0.095, green: 0.125, blue: 0.195, alpha: 1.0),
    ] as CFArray
    if let grad = CGGradient(colorsSpace: cs, colors: bgColors, locations: [0.0, 1.0]) {
        ctx.drawLinearGradient(grad, start: CGPoint(x: 0, y: 0), end: CGPoint(x: s, y: s), options: [])
    }

    // Subtle radial glow behind stacked laminate sheets
    let glowColors = [
        CGColor(red: 0.25, green: 0.68, blue: 1.0, alpha: 0.28),
        CGColor(red: 0.25, green: 0.68, blue: 1.0, alpha: 0.0),
    ] as CFArray
    if let rGrad = CGGradient(colorsSpace: cs, colors: glowColors, locations: [0.0, 1.0]) {
        ctx.drawRadialGradient(
            rGrad,
            startCenter: CGPoint(x: s * 0.5, y: s * 0.54),
            startRadius: 0,
            endCenter: CGPoint(x: s * 0.5, y: s * 0.54),
            endRadius: s * 0.42,
            options: []
        )
    }

    // Draw 3 isometric stacked "laminate" planes from bottom to top
    struct LayerSpec {
        let dy: CGFloat
        let fillTop: CGColor
        let fillBot: CGColor
        let stroke: CGColor
    }
    let layers: [LayerSpec] = [
        LayerSpec(
            dy: -0.14,
            fillTop: CGColor(red: 0.24, green: 0.34, blue: 0.68, alpha: 0.90),
            fillBot: CGColor(red: 0.14, green: 0.20, blue: 0.44, alpha: 0.92),
            stroke: CGColor(red: 0.48, green: 0.64, blue: 0.98, alpha: 0.70)
        ),
        LayerSpec(
            dy: 0.0,
            fillTop: CGColor(red: 0.20, green: 0.56, blue: 0.88, alpha: 0.92),
            fillBot: CGColor(red: 0.12, green: 0.36, blue: 0.64, alpha: 0.92),
            stroke: CGColor(red: 0.52, green: 0.84, blue: 1.0, alpha: 0.85)
        ),
        LayerSpec(
            dy: 0.14,
            fillTop: CGColor(red: 0.34, green: 0.86, blue: 0.96, alpha: 0.96),
            fillBot: CGColor(red: 0.18, green: 0.62, blue: 0.84, alpha: 0.95),
            stroke: CGColor(red: 0.82, green: 0.97, blue: 1.0, alpha: 0.95)
        ),
    ]

    let cx = s * 0.5
    let rx = s * 0.30
    let ry = s * 0.145
    for layer in layers {
        let cy = s * (0.50 + layer.dy)
        let path = CGMutablePath()
        path.move(to: CGPoint(x: cx, y: cy + ry))
        path.addLine(to: CGPoint(x: cx + rx, y: cy))
        path.addLine(to: CGPoint(x: cx, y: cy - ry))
        path.addLine(to: CGPoint(x: cx - rx, y: cy))
        path.closeSubpath()

        ctx.saveGState()
        ctx.addPath(path)
        ctx.clip()
        let lColors = [layer.fillBot, layer.fillTop] as CFArray
        if let lg = CGGradient(colorsSpace: cs, colors: lColors, locations: [0.0, 1.0]) {
            ctx.drawLinearGradient(
                lg,
                start: CGPoint(x: cx - rx, y: cy - ry),
                end: CGPoint(x: cx + rx, y: cy + ry),
                options: []
            )
        }
        ctx.restoreGState()

        ctx.addPath(path)
        ctx.setStrokeColor(layer.stroke)
        ctx.setLineWidth(max(1.0, s * 0.014))
        ctx.setLineJoin(.round)
        ctx.strokePath()
    }
    ctx.restoreGState()

    // Crisp outer rim highlight
    ctx.addPath(squircle)
    ctx.setStrokeColor(CGColor(red: 1.0, green: 1.0, blue: 1.0, alpha: 0.16))
    ctx.setLineWidth(max(1.0, s * 0.012))
    ctx.strokePath()

    guard let cgImg = ctx.makeImage() else { return nil }
    let rep = NSBitmapImageRep(cgImage: cgImg)
    return rep.representation(using: .png, properties: [:])
}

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
    ("icon_512x512@2x.png", 1024),
]

for (name, px) in specs {
    guard let png = renderIcon(size: px) else {
        fputs("Failed to render \(name)\n", stderr)
        exit(1)
    }
    try png.write(to: outDir.appendingPathComponent(name))
}
