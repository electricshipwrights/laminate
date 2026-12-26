import AppKit
import CoreGraphics
import CoreText
import Foundation
import Metal

public struct StageColorbarSpec: Sendable, Equatable {
    public var label: String
    public var minVal: Double
    public var maxVal: Double
    /// `"viridis" | "turbo" | "coolwarm" | "grayscale"`
    public var colormap: String

    public init(label: String = "", minVal: Double = 0, maxVal: Double = 1, colormap: String = "viridis") {
        self.label = label
        self.minVal = minVal
        self.maxVal = maxVal
        self.colormap = colormap
    }
}

public struct StageHudSpec: Sendable, Equatable {
    public var title: String
    public var subtitle: String
    public var metrics: [String]
    public var colorbar: StageColorbarSpec?
    public var showStats: Bool

    public init(
        title: String = "",
        subtitle: String = "",
        metrics: [String] = [],
        colorbar: StageColorbarSpec? = nil,
        showStats: Bool = true
    ) {
        self.title = title
        self.subtitle = subtitle
        self.metrics = metrics
        self.colorbar = colorbar
        self.showStats = showStats
    }
}

/// Renders crisp Retina CoreText + CoreGraphics HUD overlays (title pill, metrics table,
/// optional vertical colorbar, and empty-pane watermark) into a premultiplied BGRA8 `MTLTexture`.
public enum StageOverlayRenderer {
    public static func renderTexture(
        device: MTLDevice,
        badge: String,
        widthPx: Int,
        heightPx: Int,
        scale: Double,
        hud: StageHudSpec,
        statusLine: String,
        isEmpty: Bool,
        isHovered: Bool,
        probes: [StageProbe] = [],
        wipeSplitX: Double? = nil
    ) -> MTLTexture? {
        let w = max(2, widthPx)
        let h = max(2, heightPx)
        let bytesPerRow = w * 4
        var pixels = [UInt8](repeating: 0, count: bytesPerRow * h)

        let cs = CGColorSpaceCreateDeviceRGB()
        let bitmapInfo = CGBitmapInfo.byteOrder32Little.rawValue | CGImageAlphaInfo.premultipliedFirst.rawValue
        let rendered: Bool = pixels.withUnsafeMutableBytes { raw in
            guard let base = raw.baseAddress,
                  let ctx = CGContext(
                      data: base,
                      width: w,
                      height: h,
                      bitsPerComponent: 8,
                      bytesPerRow: bytesPerRow,
                      space: cs,
                      bitmapInfo: bitmapInfo
                  ) else {
                return false
            }

            let s = CGFloat(max(1.0, scale))
            let wf = CGFloat(w)
            let hf = CGFloat(h)

            // Flip to top-left origin for layout calculations; CoreText flips text matrix locally.
            ctx.setAllowsAntialiasing(true)
            ctx.setShouldAntialias(true)
            ctx.setAllowsFontSmoothing(true)
            ctx.setShouldSmoothFonts(false)

            // Subtle pane border
            let borderCol = isHovered
                ? CGColor(red: 0.36, green: 0.62, blue: 0.96, alpha: 0.85)
                : CGColor(red: 0.24, green: 0.27, blue: 0.33, alpha: 0.85)
            ctx.setStrokeColor(borderCol)
            ctx.setLineWidth(isHovered ? 2.0 * s : 1.0 * s)
            ctx.stroke(CGRect(x: 0.5 * s, y: 0.5 * s, width: wf - s, height: hf - s))

            let titleFont = CTFontCreateWithName("SF Pro Text" as CFString, 12.0 * s, nil)
            let subFont = CTFontCreateWithName("Menlo-Regular" as CFString, 10.5 * s, nil)
            let badgeFont = CTFontCreateWithName("Menlo-Bold" as CFString, 10.5 * s, nil)

            let titleText = hud.title.isEmpty ? badge : hud.title
            let subParts = [hud.subtitle, hud.showStats ? statusLine : ""].filter { !$0.isEmpty }
            let subText = subParts.joined(separator: "  ·  ")

            // Top-left header pill
            let padX = 10.0 * s
            let padY = 6.0 * s
            let margin = 10.0 * s
            let badgeStr = badge.isEmpty ? "LAM" : badge
            let badgeW = measureWidth(badgeStr, font: badgeFont) + 10.0 * s
            let titleW = measureWidth(titleText, font: titleFont)
            let subW = subText.isEmpty ? 0 : measureWidth(subText, font: subFont)
            let pillW = min(wf - 2 * margin, max(badgeW + 8.0 * s + titleW, subW) + 2 * padX)
            let pillH = (subText.isEmpty ? 24.0 : 40.0) * s
            let pillRect = CGRect(x: margin, y: hf - margin - pillH, width: pillW, height: pillH)

            if pillW > 8.0 * s && pillH > 8.0 * s && pillRect.minY >= 0 {
                drawRoundedRect(
                    ctx: ctx,
                    rect: pillRect,
                    radius: 6.0 * s,
                    fill: CGColor(red: 0.05, green: 0.06, blue: 0.08, alpha: 0.78),
                    stroke: CGColor(red: 1, green: 1, blue: 1, alpha: 0.12),
                    lineWidth: 1.0 * s
                )

                // Pane index badge
                let badgeRect = CGRect(
                    x: pillRect.minX + padX,
                    y: pillRect.maxY - padY - 14.0 * s,
                    width: min(badgeW, max(0, pillW - 2 * padX)),
                    height: 15.0 * s
                )
                drawRoundedRect(
                    ctx: ctx,
                    rect: badgeRect,
                    radius: 3.5 * s,
                    fill: isHovered
                        ? CGColor(red: 0.22, green: 0.48, blue: 0.88, alpha: 0.92)
                        : CGColor(red: 0.20, green: 0.24, blue: 0.30, alpha: 0.92),
                    stroke: nil,
                    lineWidth: 0
                )
                drawText(
                    ctx: ctx,
                    text: badgeStr,
                    font: badgeFont,
                    color: CGColor(red: 0.96, green: 0.98, blue: 1.0, alpha: 1.0),
                    x: badgeRect.minX + 5.0 * s,
                    y: badgeRect.minY + 3.5 * s
                )

                // Title & subtitle
                drawText(
                    ctx: ctx,
                    text: titleText,
                    font: titleFont,
                    color: CGColor(red: 0.94, green: 0.96, blue: 0.99, alpha: 1.0),
                    x: badgeRect.maxX + 7.0 * s,
                    y: badgeRect.minY + 3.0 * s
                )
                if !subText.isEmpty {
                    drawText(
                        ctx: ctx,
                        text: subText,
                        font: subFont,
                        color: CGColor(red: 0.68, green: 0.74, blue: 0.82, alpha: 0.95),
                        x: pillRect.minX + padX,
                        y: pillRect.minY + padY + 1.5 * s
                    )
                }
            }

            // Bottom-left metrics box (if provided)
            if !hud.metrics.isEmpty {
                let lineH = 15.0 * s
                let maxW = hud.metrics.map { measureWidth($0, font: subFont) }.max() ?? 0
                let boxW = min(wf - 2 * margin, maxW + 2 * padX)
                let boxH = CGFloat(hud.metrics.count) * lineH + 2 * padY
                if boxW > 8.0 * s && boxH > 8.0 * s && boxH < hf - margin {
                    let boxRect = CGRect(x: margin, y: margin, width: boxW, height: boxH)
                    drawRoundedRect(
                        ctx: ctx,
                        rect: boxRect,
                        radius: 6.0 * s,
                        fill: CGColor(red: 0.05, green: 0.06, blue: 0.08, alpha: 0.78),
                        stroke: CGColor(red: 1, green: 1, blue: 1, alpha: 0.12),
                        lineWidth: 1.0 * s
                    )
                    for (idx, line) in hud.metrics.enumerated() {
                        let y = boxRect.maxY - padY - CGFloat(idx + 1) * lineH + 3.5 * s
                        drawText(
                            ctx: ctx,
                            text: line,
                            font: subFont,
                            color: CGColor(red: 0.88, green: 0.92, blue: 0.97, alpha: 0.98),
                            x: boxRect.minX + padX,
                            y: y
                        )
                    }
                }
            }

            // Right-side vertical colorbar legend (if provided)
            if let cb = hud.colorbar, hf > 140 * s, wf > 180 * s {
                let barW = 12.0 * s
                let barH = min(180.0 * s, hf * 0.48)
                let barX = wf - margin - 64.0 * s
                let barY = 0.5 * (hf - barH)
                let panelRect = CGRect(
                    x: barX - 8.0 * s,
                    y: barY - 20.0 * s,
                    width: 72.0 * s,
                    height: barH + 40.0 * s
                )
                drawRoundedRect(
                    ctx: ctx,
                    rect: panelRect,
                    radius: 6.0 * s,
                    fill: CGColor(red: 0.05, green: 0.06, blue: 0.08, alpha: 0.78),
                    stroke: CGColor(red: 1, green: 1, blue: 1, alpha: 0.12),
                    lineWidth: 1.0 * s
                )
                let steps = 48
                for i in 0..<steps {
                    let t = Double(i) / Double(steps - 1)
                    let rgb = sampleColormap(cb.colormap, t: t)
                    ctx.setFillColor(CGColor(red: rgb.0, green: rgb.1, blue: rgb.2, alpha: 1.0))
                    let y0 = barY + (CGFloat(i) / CGFloat(steps)) * barH
                    let segH = (barH / CGFloat(steps)) + 0.8
                    ctx.fill(CGRect(x: barX, y: y0, width: barW, height: segH))
                }
                ctx.setStrokeColor(CGColor(red: 1, green: 1, blue: 1, alpha: 0.25))
                ctx.setLineWidth(1.0 * s)
                ctx.stroke(CGRect(x: barX, y: barY, width: barW, height: barH))

                let maxStr = formatCompact(cb.maxVal)
                let midStr = formatCompact(0.5 * (cb.minVal + cb.maxVal))
                let minStr = formatCompact(cb.minVal)
                let lblCol = CGColor(red: 0.86, green: 0.90, blue: 0.95, alpha: 0.96)
                drawText(ctx: ctx, text: maxStr, font: subFont, color: lblCol, x: barX + barW + 5.0 * s, y: barY + barH - 9.0 * s)
                drawText(ctx: ctx, text: midStr, font: subFont, color: lblCol, x: barX + barW + 5.0 * s, y: barY + 0.5 * barH - 4.0 * s)
                drawText(ctx: ctx, text: minStr, font: subFont, color: lblCol, x: barX + barW + 5.0 * s, y: barY)
                if !cb.label.isEmpty {
                    drawText(ctx: ctx, text: cb.label, font: subFont, color: lblCol, x: panelRect.minX + 6.0 * s, y: panelRect.maxY - 15.0 * s)
                }
            }

            // A/B split-wipe divider line with A | B badge
            if let splitX = wipeSplitX {
                let sx = max(2.0 * s, min(wf - 2.0 * s, CGFloat(splitX) * wf))
                ctx.setStrokeColor(CGColor(red: 1, green: 1, blue: 1, alpha: 0.92))
                ctx.setLineWidth(2.0 * s)
                ctx.move(to: CGPoint(x: sx, y: 0))
                ctx.addLine(to: CGPoint(x: sx, y: hf))
                ctx.strokePath()

                let handleW: CGFloat = 46 * s
                let handleH: CGFloat = 20 * s
                let handleRect = CGRect(x: sx - handleW * 0.5, y: hf * 0.5 - handleH * 0.5, width: handleW, height: handleH)
                drawRoundedRect(
                    ctx: ctx,
                    rect: handleRect,
                    radius: 10 * s,
                    fill: CGColor(red: 0.06, green: 0.08, blue: 0.12, alpha: 0.90),
                    stroke: CGColor(red: 1, green: 1, blue: 1, alpha: 0.65),
                    lineWidth: 1.2 * s
                )
                let hTxt = "A ◄► B"
                let hw = measureWidth(hTxt, font: badgeFont)
                drawText(ctx: ctx, text: hTxt, font: badgeFont, color: CGColor(red: 0.95, green: 0.97, blue: 1, alpha: 1), x: handleRect.midX - hw * 0.5, y: handleRect.midY - 4.0 * s)
            }

            // Numbered probe crosshair markers
            for probe in probes {
                let px = CGFloat(probe.normX) * wf
                let py = (1.0 - CGFloat(probe.normY)) * hf
                let arm: CGFloat = 7.0 * s
                ctx.setStrokeColor(CGColor(red: 0.0, green: 0.0, blue: 0.0, alpha: 0.85))
                ctx.setLineWidth(3.0 * s)
                ctx.move(to: CGPoint(x: px - arm, y: py)); ctx.addLine(to: CGPoint(x: px + arm, y: py))
                ctx.move(to: CGPoint(x: px, y: py - arm)); ctx.addLine(to: CGPoint(x: px, y: py + arm))
                ctx.strokePath()

                ctx.setStrokeColor(CGColor(red: 1.0, green: 0.84, blue: 0.24, alpha: 0.98))
                ctx.setLineWidth(1.5 * s)
                ctx.move(to: CGPoint(x: px - arm, y: py)); ctx.addLine(to: CGPoint(x: px + arm, y: py))
                ctx.move(to: CGPoint(x: px, y: py - arm)); ctx.addLine(to: CGPoint(x: px, y: py + arm))
                ctx.strokePath()

                var tag = "#\(probe.index)"
                if let dxy = probe.dataXY, dxy.count == 2 {
                    tag += " (\(formatCompact(dxy[0])), \(formatCompact(dxy[1])))"
                } else if !probe.label.isEmpty && probe.label != "#\(probe.index)" {
                    tag += " \(probe.label)"
                } else if let rgb = probe.rgba, rgb.count >= 3 {
                    tag += String(format: " [%.2f,%.2f,%.2f]", rgb[0], rgb[1], rgb[2])
                }
                let tw = measureWidth(tag, font: subFont)
                let boxW = tw + 10 * s
                let boxH = 17 * s
                let bx = min(wf - boxW - 4 * s, max(4 * s, px + 9 * s))
                let by = min(hf - boxH - 4 * s, max(4 * s, py + 6 * s))
                drawRoundedRect(
                    ctx: ctx,
                    rect: CGRect(x: bx, y: by, width: boxW, height: boxH),
                    radius: 4 * s,
                    fill: CGColor(red: 0.06, green: 0.07, blue: 0.10, alpha: 0.86),
                    stroke: CGColor(red: 1.0, green: 0.84, blue: 0.24, alpha: 0.72),
                    lineWidth: 1.0 * s
                )
                drawText(ctx: ctx, text: tag, font: subFont, color: CGColor(red: 1.0, green: 0.92, blue: 0.56, alpha: 1.0), x: bx + 5 * s, y: by + 4.5 * s)
            }

            // Subtle centered watermark on empty views
            if isEmpty && wf > 180 * s && hf > 80 * s {
                let msg = "Ready for MCP shader or kernel"
                let mw = measureWidth(msg, font: subFont)
                drawText(
                    ctx: ctx,
                    text: msg,
                    font: subFont,
                    color: CGColor(red: 0.52, green: 0.58, blue: 0.66, alpha: 0.72),
                    x: 0.5 * (wf - mw),
                    y: 0.5 * hf - 5.0 * s
                )
            }

            return true
        }

        guard rendered else { return nil }
        let desc = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .bgra8Unorm,
            width: w,
            height: h,
            mipmapped: false
        )
        desc.usage = [.shaderRead]
        desc.storageMode = .shared
        guard let tex = device.makeTexture(descriptor: desc) else { return nil }
        pixels.withUnsafeBytes { raw in
            if let base = raw.baseAddress {
                tex.replace(
                    region: MTLRegionMake2D(0, 0, w, h),
                    mipmapLevel: 0,
                    withBytes: base,
                    bytesPerRow: bytesPerRow
                )
            }
        }
        return tex
    }

    private static func drawRoundedRect(
        ctx: CGContext,
        rect: CGRect,
        radius: CGFloat,
        fill: CGColor,
        stroke: CGColor?,
        lineWidth: CGFloat
    ) {
        guard rect.width > 0 && rect.height > 0 && rect.width.isFinite && rect.height.isFinite else { return }
        let r = max(0, min(radius, min(rect.width, rect.height) * 0.5))
        let path = CGPath(roundedRect: rect, cornerWidth: r, cornerHeight: r, transform: nil)
        ctx.saveGState()
        ctx.addPath(path)
        ctx.setFillColor(fill)
        ctx.fillPath()
        if let stroke {
            ctx.addPath(path)
            ctx.setStrokeColor(stroke)
            ctx.setLineWidth(lineWidth)
            ctx.strokePath()
        }
        ctx.restoreGState()
    }

    private static func measureWidth(_ text: String, font: CTFont) -> CGFloat {
        let attrs: [CFString: Any] = [kCTFontAttributeName: font]
        let attrStr = CFAttributedStringCreate(nil, text as CFString, attrs as CFDictionary)!
        let line = CTLineCreateWithAttributedString(attrStr)
        return CGFloat(CTLineGetTypographicBounds(line, nil, nil, nil))
    }

    private static func drawText(ctx: CGContext, text: String, font: CTFont, color: CGColor, x: CGFloat, y: CGFloat) {
        let attrs: [CFString: Any] = [
            kCTFontAttributeName: font,
            kCTForegroundColorAttributeName: color,
        ]
        let attrStr = CFAttributedStringCreate(nil, text as CFString, attrs as CFDictionary)!
        let line = CTLineCreateWithAttributedString(attrStr)
        ctx.saveGState()
        ctx.textMatrix = .identity
        ctx.textPosition = CGPoint(x: x, y: y)
        CTLineDraw(line, ctx)
        ctx.restoreGState()
    }

    private static func formatCompact(_ v: Double) -> String {
        let a = abs(v)
        if a == 0 { return "0" }
        if a >= 1000 || a < 1e-2 { return String(format: "%.2e", v) }
        if a >= 10 { return String(format: "%.1f", v) }
        return String(format: "%.2f", v)
    }

    private static func sampleColormap(_ name: String, t raw: Double) -> (CGFloat, CGFloat, CGFloat) {
        let t = max(0, min(1, raw))
        switch name.lowercased() {
        case "coolwarm", "diverging":
            if t < 0.5 {
                let u = t * 2
                return (CGFloat(0.10 + 0.78 * u), CGFloat(0.28 + 0.61 * u), CGFloat(0.76 + 0.15 * u))
            } else {
                let u = (t - 0.5) * 2
                return (CGFloat(0.88 - 0.06 * u), CGFloat(0.89 - 0.75 * u), CGFloat(0.91 - 0.77 * u))
            }
        case "grayscale", "gray":
            let g = CGFloat(t)
            return (g, g, g)
        case "ocean":
            let stops: [(Double, Double, Double)] = [
                (0.02, 0.08, 0.20),
                (0.04, 0.28, 0.52),
                (0.11, 0.58, 0.72),
                (0.62, 0.87, 0.92),
                (0.96, 0.98, 1.00),
            ]
            let scaled = t * 4.0
            let i = min(3, Int(scaled))
            let f = scaled - Double(i)
            let a = stops[i], b = stops[i + 1]
            return (CGFloat(a.0 + (b.0 - a.0) * f), CGFloat(a.1 + (b.1 - a.1) * f), CGFloat(a.2 + (b.2 - a.2) * f))
        case "turbo":
            let r = max(0, min(1, 0.1357 + t * (4.6154 + t * (-42.6603 + t * (132.1311 + t * (-152.9424 + t * 59.2864))))))
            let g = max(0, min(1, 0.0914 + t * (2.1942 + t * (4.8430 + t * (-14.1850 + t * (4.2773 + t * 2.8296))))))
            let b = max(0, min(1, 0.1067 + t * (12.6419 + t * (-60.5820 + t * (110.3628 + t * (-89.9031 + t * 27.3482))))))
            return (CGFloat(r), CGFloat(g), CGFloat(b))
        default: // viridis
            let stops: [(Double, Double, Double)] = [
                (0.267, 0.004, 0.329),
                (0.229, 0.322, 0.545),
                (0.127, 0.566, 0.550),
                (0.369, 0.789, 0.383),
                (0.993, 0.906, 0.144),
            ]
            let scaled = t * 4.0
            let i = min(3, Int(scaled))
            let f = scaled - Double(i)
            let a = stops[i], b = stops[i + 1]
            return (CGFloat(a.0 + (b.0 - a.0) * f), CGFloat(a.1 + (b.1 - a.1) * f), CGFloat(a.2 + (b.2 - a.2) * f))
        }
    }
}
