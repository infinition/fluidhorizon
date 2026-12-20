import AppKit

let path = CommandLine.arguments[1]
for n in [16, 32, 128, 256, 512] {
  for scale in [1, 2] {
    let w = n * scale
    let image = NSBitmapImageRep(
      bitmapDataPlanes: nil, pixelsWide: w, pixelsHigh: w, bitsPerSample: 8, samplesPerPixel: 4,
      hasAlpha: true, isPlanar: false, colorSpaceName: .deviceRGB, bytesPerRow: 0, bitsPerPixel: 0)!
    NSGraphicsContext.saveGraphicsState()
    NSGraphicsContext.current = NSGraphicsContext(bitmapImageRep: image)
    let context = NSGraphicsContext.current!.cgContext
    let ratio = CGFloat(w) / 1024
    context.scaleBy(x: ratio, y: ratio)
    let shape = NSBezierPath(
      roundedRect: NSRect(x: 53, y: 53, width: 918, height: 918), xRadius: 211, yRadius: 211)
    NSGradient(
      starting: NSColor(srgbRed: 0.14, green: 0.23, blue: 0.34, alpha: 1),
      ending: NSColor(srgbRed: 0.035, green: 0.058, blue: 0.12, alpha: 1))!.draw(
        in: shape, angle: -75)
    for i in 0...2 {
      let y = CGFloat(290 + i * 147)
      let wave = NSBezierPath()
      wave.lineWidth = 68
      wave.lineCapStyle = .round
      wave.move(to: NSPoint(x: 217, y: y))
      wave.curve(
        to: NSPoint(x: 803, y: y + 118), controlPoint1: NSPoint(x: 466, y: y + 312),
        controlPoint2: NSPoint(x: 539, y: y - 144))
      NSColor(
        srgbRed: 0.18 + CGFloat(i) * 0.12, green: 0.7 + CGFloat(i) * 0.12,
        blue: 0.94 - CGFloat(i) * 0.07, alpha: 1
      ).setStroke()
      wave.stroke()
    }
    NSGraphicsContext.restoreGraphicsState()
    let suffix = scale == 2 ? "@2x" : ""
    try image.representation(using: .png, properties: [:])!.write(
      to: URL(fileURLWithPath: "\(path)/icon_\(n)x\(n)\(suffix).png"))
  }
}
