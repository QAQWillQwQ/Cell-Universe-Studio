// Compile alongside macos_growing_glass.swift and macos_link_guide.swift.
import AppKit
import SwiftUI

@available(macOS 26.0, *)
@main
struct GuideInkGeometryCheck {
    static func paintedPoints(_ path: Path) -> Set<Int> {
        var samples: Set<Int> = []
        let outline = path.cgPath
        for y in 0..<60 {
            for x in 0..<100 where outline.contains(CGPoint(x: CGFloat(x) + 0.5, y: CGFloat(y) + 0.5)) {
                samples.insert(y * 100 + x)
            }
        }
        return samples
    }

    @MainActor
    static func checkCaption(_ caption: GuideCaption, on background: Color) {
        let rendered = ImageRenderer(content: caption.frame(width: 44, height: 32).background(background))
        let bitmap = NSBitmapImageRep(cgImage: rendered.cgImage!)
        func brightness(x: Int) -> CGFloat {
            let color = bitmap.colorAt(x: x, y: 16)!.usingColorSpace(.sRGB)!
            return (color.redComponent + color.greenComponent + color.blueComponent) / 3
        }
        // The character itself should read at once even on a black frame.
        // Its dark edge should separate it from even a bright white frame.
        precondition(brightness(x: 7) > 0.9 && brightness(x: 35) > 0.9)
        precondition(brightness(x: 3) < 0.19)
        precondition(abs(brightness(x: 16) - brightness(x: 43)) < 0.02)
    }

    @MainActor
    static func main() {
        let size = CGSize(width: 56, height: 56)
        func cycle(_ elapsed: Double, _ reduceMotion: Bool = false) -> GuideRingCycle {
            GuideRingCycle(elapsed: elapsed, reduceMotion: reduceMotion)
        }
        let half = paintedPoints(cycle(0.6).outline(size: size))
        let full = paintedPoints(cycle(1.2).outline(size: size))
        precondition(half.count > full.count / 3 && half.count < full.count * 2 / 3)
        precondition(!full.contains(28 * 100 + 28), "cell center must remain unobstructed")
        // Hold the complete ring for 1.5s. Keep its shape intact as its opacity fades.
        precondition(cycle(1.2).opacity == 1 && cycle(2.7).opacity > 0.999999)
        precondition(paintedPoints(cycle(2.7).outline(size: size)) == full)
        let fade = [2.70, 2.80, 2.95, 3.10, 3.19].map { cycle($0).opacity }
        precondition(zip(fade, fade.dropFirst()).allSatisfy { $0 > $1 })
        precondition(abs(fade[2] - 0.5) < 0.000001 && fade.last! < 0.002)
        precondition(paintedPoints(cycle(3.19).outline(size: size)) == full)
        precondition(cycle(3.2).outline(size: size).isEmpty)
        precondition(paintedPoints(cycle(3.8).outline(size: size)) == half)
        precondition(cycle(3.1, true).opacity == 1 && paintedPoints(cycle(0, true).outline(size: size)) == full)
        precondition(cycle(1.2).outline(size: .zero).isEmpty)
        let capsule = cycle(1.2).outline(size: CGSize(width: 88, height: 48))
        precondition(capsule.contains(CGPoint(x: 44, y: 3)) && !capsule.contains(CGPoint(x: 44, y: 24)))
        print("PASS ring draw, 1.5s hold, gradual fade and restart; reduced motion stays opaque")

        // O and I are deliberately simple so the same ink and outline pixels
        // can be sampled on multiple backgrounds without font rasterizer differences.
        let caption = GuideCaption([
            [[11,11],[21,11],[21,21],[11,21]],
            [[4,4],[28,4],[28,28],[4,28]],
            [[34,4],[38,4],[38,28],[34,28]],
        ])!
        for background in [Color.black, Color.white, Color(red: 0.1, green: 0.32, blue: 0.66)] {
            checkCaption(caption, on: background)
        }
        print("PASS full caption on first render: near-white fill, dark outline and legible counters on three backgrounds")
    }
}
