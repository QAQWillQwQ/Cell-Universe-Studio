// Compile alongside macos_growing_glass.swift and macos_link_guide.swift.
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

    static func main() {
        let ring = GuideWriting(isRing: true)
        let size = CGSize(width: 56, height: 56)
        func ringInk(_ elapsed: Double, _ reduceMotion: Bool = false) -> Set<Int> {
            let progress = ring.fraction(elapsed: elapsed, repeats: true, reduceMotion: reduceMotion)
            return paintedPoints(GuideWriting.ring(size: size, fraction: progress))
        }
        let half = ringInk(0.6), full = ringInk(1.5)
        precondition(half.count > full.count / 3 && half.count < full.count * 2 / 3)
        precondition(!full.contains(28 * 100 + 28), "cell center must remain unobstructed")
        precondition(ringInk(2.06).count < full.count / 8 && ringInk(2.65) == half)
        precondition(ringInk(0, true) == full && ringInk(2.06, true) == full)
        precondition(GuideWriting.ring(size: .zero, fraction: 1).isEmpty)
        let capsule = GuideWriting.ring(size: CGSize(width: 88, height: 48), fraction: 1)
        precondition(capsule.contains(CGPoint(x: 44, y: 3)) && !capsule.contains(CGPoint(x: 44, y: 24)))
        print("PASS ring drawing, pause, next cycle, reduced motion, empty target and button outline")

        // The O's hole comes first and has the same winding as its outline.
        let caption = GuideCaption([
            [[11,11],[21,11],[21,21],[11,21]],
            [[4,4],[28,4],[28,28],[4,28]],
            [[34,4],[38,4],[38,28],[34,28]],
        ])!
        let text = GuideWriting(isRing: false)
        func textInk(_ elapsed: Double, repeats: Bool = true, reduceMotion: Bool = false) -> Set<Int> {
            let progress = text.fraction(elapsed: elapsed, repeats: repeats, reduceMotion: reduceMotion)
            return paintedPoints(caption.outline(at: progress))
        }
        let early = textInk(0.4), late = textInk(1.65), complete = textInk(3.0)
        precondition(!early.isEmpty && early.isStrictSubset(of: late) && late.isStrictSubset(of: complete))
        precondition(!early.contains(12 * 100 + 35) && complete.contains(12 * 100 + 35))
        precondition(!complete.contains(16 * 100 + 16) && complete.contains(7 * 100 + 16))
        precondition(textInk(5.9) == early && textInk(5.9, repeats: false) == complete)
        precondition(textInk(0, reduceMotion: true) == complete && textInk(5.9, reduceMotion: true) == complete)
        print("PASS writing follows letter contours, preserves holes, repeats, stops on completion and respects reduced motion")
    }
}
