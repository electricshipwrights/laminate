import AppKit
import CoreGraphics
import CoreText
import Foundation
import Metal

public struct StagePlotSeries: Codable, Sendable, Equatable {
    public var name: String
    /// `"line" | "scatter" | "bar"`
    public var kind: String
    public var x: [Double]
    public var y: [Double]
    public var colorHex: String?

    public init(name: String, kind: String = "line", x: [Double], y: [Double], colorHex: String? = nil) {
        self.name = name
        self.kind = kind
        self.x = x
        self.y = y
        self.colorHex = colorHex
    }

    public func toDictionary() -> [String: Any] {
        var d: [String: Any] = [
            "name": name,
            "kind": kind,
            "count": min(x.count, y.count),
        ]
        if let colorHex { d["color"] = colorHex }
        return d
    }
}

public struct StagePlotSpec: Codable, Sendable, Equatable {
    public var title: String
    public var xLabel: String
    public var yLabel: String
    public var logX: Bool
    public var logY: Bool
    public var xMin: Double?
    public var xMax: Double?
    public var yMin: Double?
    public var yMax: Double?
    public var showGrid: Bool
    public var showLegend: Bool
    public var series: [StagePlotSeries]

    public init(
        title: String = "",
        xLabel: String = "",
        yLabel: String = "",
        logX: Bool = false,
        logY: Bool = false,
        xMin: Double? = nil,
        xMax: Double? = nil,
        yMin: Double? = nil,
        yMax: Double? = nil,
        showGrid: Bool = true,
        showLegend: Bool = true,
        series: [StagePlotSeries] = []
    ) {
        self.title = title
        self.xLabel = xLabel
        self.yLabel = yLabel
        self.logX = logX
        self.logY = logY
        self.xMin = xMin
        self.xMax = xMax
        self.yMin = yMin
        self.yMax = yMax
        self.showGrid = showGrid
        self.showLegend = showLegend
        self.series = series
    }

    public func toDictionary() -> [String: Any] {
        [
            "title": title,
            "xLabel": xLabel,
            "yLabel": yLabel,
            "logX": logX,
            "logY": logY,
            "series": series.map { $0.toDictionary() },
        ]
    }
}

public struct StagePlotBounds: Sendable {
    public let plotRectNorm: CGRect // normalized [0,1] from top-left
    public let txMin: Double
    public let txMax: Double
    public let tyMin: Double
    public let tyMax: Double
    public let logX: Bool
    public let logY: Bool

    public func dataCoords(normX: Double, normY: Double) -> (Double, Double)? {
        guard plotRectNorm.width > 1e-6 && plotRectNorm.height > 1e-6 else { return nil }
        let u = (normX - Double(plotRectNorm.minX)) / Double(plotRectNorm.width)
        let v = 1.0 - (normY - Double(plotRectNorm.minY)) / Double(plotRectNorm.height)
        guard u >= -0.05 && u <= 1.05 && v >= -0.05 && v <= 1.05 else { return nil }
        let tx = txMin + u * (txMax - txMin)
        let ty = tyMin + v * (tyMax - tyMin)
        return (logX ? pow(10.0, tx) : tx, logY ? pow(10.0, ty) : ty)
    }
}

/// Crisp Retina CoreGraphics + CoreText 2D scientific plot renderer (line, scatter, bar/histogram,
/// linear & log10 axes, auto nice ticks, legend) rendering directly into a Metal `MTLTexture`.
public enum StagePlotRenderer {
    private static let palette: [(CGFloat, CGFloat, CGFloat)] = [
        (0.32, 0.76, 1.00), // cyan
        (1.00, 0.56, 0.34), // orange
        (0.42, 0.88, 0.56), // green
        (0.84, 0.52, 0.98), // purple
        (0.98, 0.82, 0.32), // yellow
        (0.98, 0.42, 0.56), // rose
    ]

    public static func render(
        spec: StagePlotSpec,
        device: MTLDevice,
        widthPx: Int,
        heightPx: Int,
        scale: Double
    ) -> (texture: MTLTexture, bounds: StagePlotBounds)? {
        let w = max(64, widthPx)
        let h = max(64, heightPx)
        let bytesPerRow = w * 4
        var pixels = [UInt8](repeating: 0, count: bytesPerRow * h)
        let cs = CGColorSpaceCreateDeviceRGB()
        let bitmapInfo = CGBitmapInfo.byteOrder32Little.rawValue | CGImageAlphaInfo.premultipliedFirst.rawValue

        let s = CGFloat(max(1.0, scale))
        let wf = CGFloat(w)
        let hf = CGFloat(h)

        // Margins (in bottom-up CG coordinates)
        let padL: CGFloat = 68 * s
        let padR: CGFloat = 24 * s
        let padB: CGFloat = 52 * s
        let padT: CGFloat = (spec.title.isEmpty ? 46 : 64) * s
        let plotW = max(32, wf - padL - padR)
        let plotH = max(32, hf - padB - padT)
        let plotRect = CGRect(x: padL, y: padB, width: plotW, height: plotH)

        // Transform data to plotting space (linear or log10)
        func tx(_ v: Double) -> Double? {
            guard v.isFinite else { return nil }
            if spec.logX { return v > 0 ? log10(v) : nil }
            return v
        }
        func ty(_ v: Double) -> Double? {
            guard v.isFinite else { return nil }
            if spec.logY { return v > 0 ? log10(v) : nil }
            return v
        }

        var minX = Double.greatestFiniteMagnitude
        var maxX = -Double.greatestFiniteMagnitude
        var minY = Double.greatestFiniteMagnitude
        var maxY = -Double.greatestFiniteMagnitude
        for ser in spec.series {
            let n = min(ser.x.count, ser.y.count)
            for i in 0..<n {
                if let ux = tx(ser.x[i]), let uy = ty(ser.y[i]) {
                    if ux < minX { minX = ux }
                    if ux > maxX { maxX = ux }
                    if uy < minY { minY = uy }
                    if uy > maxY { maxY = uy }
                }
            }
        }
        if let e = spec.xMin.flatMap(tx) { minX = e }
        if let e = spec.xMax.flatMap(tx) { maxX = e }
        if let e = spec.yMin.flatMap(ty) { minY = e }
        if let e = spec.yMax.flatMap(ty) { maxY = e }

        if !minX.isFinite || !maxX.isFinite || minX > maxX { minX = 0; maxX = 1 }
        if !minY.isFinite || !maxY.isFinite || minY > maxY { minY = 0; maxY = 1 }
        if abs(maxX - minX) < max(1e-12, abs(minX) * 1e-12) {
            let pad = max(0.5, abs(minX) * 0.05)
            minX -= pad; maxX += pad
        }
        if abs(maxY - minY) < max(1e-12, abs(minY) * 1e-12) {
            let pad = max(0.5, abs(minY) * 0.05)
            minY -= pad; maxY += pad
        }
        let padFrac = 0.04
        let dx = (maxX - minX) * padFrac
        let dy = (maxY - minY) * padFrac
        if spec.xMin == nil { minX -= dx }
        if spec.xMax == nil { maxX += dx }
        if spec.yMin == nil { minY -= dy }
        if spec.yMax == nil { maxY += dy }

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
                  ) else { return false }

            ctx.setAllowsAntialiasing(true)
            ctx.setShouldAntialias(true)

            // Dark background
            ctx.setFillColor(CGColor(red: 0.06, green: 0.072, blue: 0.092, alpha: 1.0))
            ctx.fill(CGRect(x: 0, y: 0, width: wf, height: hf))

            // Plot panel background
            ctx.setFillColor(CGColor(red: 0.082, green: 0.096, blue: 0.122, alpha: 1.0))
            ctx.fill(plotRect)

            let tickFont = CTFontCreateWithName("Menlo-Regular" as CFString, 10.0 * s, nil)
            let axisFont = CTFontCreateWithName("SF Pro Text" as CFString, 11.5 * s, nil)
            let legendFont = CTFontCreateWithName("Menlo-Regular" as CFString, 10.0 * s, nil)

            func mapX(_ ux: Double) -> CGFloat {
                plotRect.minX + CGFloat((ux - minX) / (maxX - minX)) * plotRect.width
            }
            func mapY(_ uy: Double) -> CGFloat {
                plotRect.minY + CGFloat((uy - minY) / (maxY - minY)) * plotRect.height
            }

            // Grid & ticks
            let xTicks = niceTicks(minVal: minX, maxVal: maxX, count: 6)
            let yTicks = niceTicks(minVal: minY, maxVal: maxY, count: 5)

            if spec.showGrid {
                ctx.setStrokeColor(CGColor(red: 1, green: 1, blue: 1, alpha: 0.08))
                ctx.setLineWidth(1.0 * s)
                for t in xTicks {
                    let px = mapX(t)
                    ctx.move(to: CGPoint(x: px, y: plotRect.minY))
                    ctx.addLine(to: CGPoint(x: px, y: plotRect.maxY))
                }
                for t in yTicks {
                    let py = mapY(t)
                    ctx.move(to: CGPoint(x: plotRect.minX, y: py))
                    ctx.addLine(to: CGPoint(x: plotRect.maxX, y: py))
                }
                ctx.strokePath()
            }

            // Plot border
            ctx.setStrokeColor(CGColor(red: 1, green: 1, blue: 1, alpha: 0.22))
            ctx.setLineWidth(1.0 * s)
            ctx.stroke(plotRect)

            // Tick labels
            let tickColor = CGColor(red: 0.72, green: 0.76, blue: 0.84, alpha: 1.0)
            for t in xTicks {
                let px = mapX(t)
                let lbl = formatTick(spec.logX ? pow(10.0, t) : t)
                let tw = measureWidth(lbl, font: tickFont)
                drawText(ctx, lbl, at: CGPoint(x: px - tw * 0.5, y: plotRect.minY - 16 * s), font: tickFont, color: tickColor)
            }
            for t in yTicks {
                let py = mapY(t)
                let lbl = formatTick(spec.logY ? pow(10.0, t) : t)
                let tw = measureWidth(lbl, font: tickFont)
                drawText(ctx, lbl, at: CGPoint(x: max(4 * s, plotRect.minX - tw - 8 * s), y: py - 4 * s), font: tickFont, color: tickColor)
            }

            // Axis labels
            let axisColor = CGColor(red: 0.86, green: 0.90, blue: 0.96, alpha: 1.0)
            if !spec.xLabel.isEmpty {
                let xw = measureWidth(spec.xLabel, font: axisFont)
                drawText(ctx, spec.xLabel, at: CGPoint(x: plotRect.midX - xw * 0.5, y: 12 * s), font: axisFont, color: axisColor)
            }
            if !spec.yLabel.isEmpty {
                ctx.saveGState()
                ctx.translateBy(x: 16 * s, y: plotRect.midY)
                ctx.rotate(by: .pi * 0.5)
                let yw = measureWidth(spec.yLabel, font: axisFont)
                drawText(ctx, spec.yLabel, at: CGPoint(x: -yw * 0.5, y: 0), font: axisFont, color: axisColor)
                ctx.restoreGState()
            }

            // Draw series clipped to plotRect
            ctx.saveGState()
            ctx.clip(to: plotRect)
            for (sIdx, ser) in spec.series.enumerated() {
                let col = parseColor(ser.colorHex) ?? {
                    let c = palette[sIdx % palette.count]
                    return CGColor(red: c.0, green: c.1, blue: c.2, alpha: 1.0)
                }()
                let n = min(ser.x.count, ser.y.count)
                if n == 0 { continue }

                switch ser.kind {
                case "bar":
                    let baseY = spec.logY ? plotRect.minY : mapY(max(minY, min(maxY, 0.0)))
                    let barW: CGFloat
                    if n >= 2, let x0 = tx(ser.x[0]), let x1 = tx(ser.x[1]) {
                        barW = max(2.0 * s, abs(mapX(x1) - mapX(x0)) * 0.82)
                    } else {
                        barW = max(4.0 * s, plotRect.width / CGFloat(max(1, n)) * 0.75)
                    }
                    ctx.setFillColor(col.copy(alpha: 0.78) ?? col)
                    for i in 0..<n {
                        guard let ux = tx(ser.x[i]), let uy = ty(ser.y[i]) else { continue }
                        let px = mapX(ux)
                        let py = mapY(uy)
                        let r = CGRect(x: px - barW * 0.5, y: min(baseY, py), width: barW, height: abs(py - baseY))
                        ctx.fill(r)
                    }
                case "scatter":
                    ctx.setFillColor(col)
                    let rad: CGFloat = 3.2 * s
                    for i in 0..<n {
                        guard let ux = tx(ser.x[i]), let uy = ty(ser.y[i]) else { continue }
                        let px = mapX(ux)
                        let py = mapY(uy)
                        ctx.fillEllipse(in: CGRect(x: px - rad, y: py - rad, width: rad * 2, height: rad * 2))
                    }
                default: // "line"
                    ctx.setStrokeColor(col)
                    ctx.setLineWidth(2.0 * s)
                    ctx.setLineJoin(.round)
                    ctx.setLineCap(.round)
                    var started = false
                    for i in 0..<n {
                        guard let ux = tx(ser.x[i]), let uy = ty(ser.y[i]) else {
                            started = false
                            continue
                        }
                        let pt = CGPoint(x: mapX(ux), y: mapY(uy))
                        if !started {
                            ctx.move(to: pt)
                            started = true
                        } else {
                            ctx.addLine(to: pt)
                        }
                    }
                    ctx.strokePath()
                }
            }
            ctx.restoreGState()

            // Legend (top-right inside plotRect)
            if spec.showLegend && spec.series.count >= 1 && spec.series.contains(where: { !$0.name.isEmpty }) {
                let names = spec.series.enumerated().map { ($0.offset, $0.element.name.isEmpty ? "series \($0.offset + 1)" : $0.element.name, $0.element.colorHex) }
                let maxW = names.map { measureWidth($0.1, font: legendFont) }.max() ?? 40 * s
                let rowH = 15.0 * s
                let boxW = maxW + 30.0 * s
                let boxH = CGFloat(names.count) * rowH + 10.0 * s
                let boxRect = CGRect(x: plotRect.maxX - boxW - 10 * s, y: plotRect.maxY - boxH - 10 * s, width: boxW, height: boxH)
                ctx.setFillColor(CGColor(red: 0.05, green: 0.06, blue: 0.08, alpha: 0.82))
                ctx.fill(boxRect)
                ctx.setStrokeColor(CGColor(red: 1, green: 1, blue: 1, alpha: 0.14))
                ctx.setLineWidth(1.0 * s)
                ctx.stroke(boxRect)

                for (idx, name, hex) in names {
                    let col = parseColor(hex) ?? {
                        let c = palette[idx % palette.count]
                        return CGColor(red: c.0, green: c.1, blue: c.2, alpha: 1.0)
                    }()
                    let ry = boxRect.maxY - 6 * s - CGFloat(idx + 1) * rowH + 3 * s
                    ctx.setFillColor(col)
                    ctx.fill(CGRect(x: boxRect.minX + 8 * s, y: ry + 2 * s, width: 10 * s, height: 3 * s))
                    drawText(ctx, name, at: CGPoint(x: boxRect.minX + 23 * s, y: ry), font: legendFont, color: axisColor)
                }
            }

            return true
        }
        guard rendered else { return nil }

        let desc = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .bgra8Unorm, width: w, height: h, mipmapped: false)
        desc.usage = [.shaderRead]
        desc.storageMode = .shared
        guard let tex = device.makeTexture(descriptor: desc) else { return nil }
        pixels.withUnsafeBytes { raw in
            if let base = raw.baseAddress {
                tex.replace(region: MTLRegionMake2D(0, 0, w, h), mipmapLevel: 0, withBytes: base, bytesPerRow: bytesPerRow)
            }
        }
        // Convert bottom-up CG plotRect to top-down normalized rect for probe coordinate mapping
        let topNormY = Double((hf - plotRect.maxY) / hf)
        let normRect = CGRect(
            x: Double(plotRect.minX / wf),
            y: topNormY,
            width: Double(plotRect.width / wf),
            height: Double(plotRect.height / hf)
        )
        let bounds = StagePlotBounds(
            plotRectNorm: normRect,
            txMin: minX,
            txMax: maxX,
            tyMin: minY,
            tyMax: maxY,
            logX: spec.logX,
            logY: spec.logY
        )
        return (tex, bounds)
    }

    private static func niceTicks(minVal: Double, maxVal: Double, count: Int) -> [Double] {
        let span = maxVal - minVal
        guard span > 0 && span.isFinite else { return [minVal] }
        let rawStep = span / Double(max(1, count))
        let mag = pow(10.0, floor(log10(rawStep)))
        let norm = rawStep / mag
        let niceNorm: Double = norm < 1.5 ? 1 : (norm < 3.5 ? 2 : (norm < 7.5 ? 5 : 10))
        let step = niceNorm * mag
        let start = ceil(minVal / step) * step
        var out: [Double] = []
        var v = start
        while v <= maxVal + step * 1e-6 && out.count < 16 {
            out.append(v)
            v += step
        }
        return out.isEmpty ? [minVal, maxVal] : out
    }

    private static func formatTick(_ v: Double) -> String {
        if abs(v) < 1e-12 { return "0" }
        let a = abs(v)
        if a >= 1e4 || a < 1e-2 { return String(format: "%.2g", v) }
        return String(format: "%.4g", v)
    }

    private static func parseColor(_ hex: String?) -> CGColor? {
        guard var s = hex?.trimmingCharacters(in: .whitespacesAndNewlines), !s.isEmpty else { return nil }
        if s.hasPrefix("#") { s.removeFirst() }
        guard s.count == 6, let val = UInt32(s, radix: 16) else { return nil }
        let r = CGFloat((val >> 16) & 0xFF) / 255.0
        let g = CGFloat((val >> 8) & 0xFF) / 255.0
        let b = CGFloat(val & 0xFF) / 255.0
        return CGColor(red: r, green: g, blue: b, alpha: 1.0)
    }

    private static func measureWidth(_ text: String, font: CTFont) -> CGFloat {
        let attr = NSAttributedString(string: text, attributes: [.font: font])
        let line = CTLineCreateWithAttributedString(attr)
        return CGFloat(CTLineGetTypographicBounds(line, nil, nil, nil))
    }

    private static func drawText(_ ctx: CGContext, _ text: String, at origin: CGPoint, font: CTFont, color: CGColor) {
        let attrs: [NSAttributedString.Key: Any] = [
            .font: font,
            .foregroundColor: color,
        ]
        let attr = NSAttributedString(string: text, attributes: attrs)
        let line = CTLineCreateWithAttributedString(attr)
        ctx.textMatrix = .identity
        ctx.textPosition = origin
        CTLineDraw(line, ctx)
    }
}
