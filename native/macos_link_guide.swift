// Click-through material over the synchronized review canvases.
import AppKit
import SwiftUI

@available(macOS 26.0, *)
struct GuideCaption: View {
    let glyphs: Path
    @Environment(\.accessibilityReduceTransparency) private var reduceTransparency

    init?(_ contours: [[[CGFloat]]]) {
        var path = Path()
        for polygon in contours {
            guard polygon.count >= 3,
                  polygon.allSatisfy({ $0.count == 2 && $0.allSatisfy(\.isFinite) }),
                  let first = polygon.first else { return nil }
            path.move(to: CGPoint(x: first[0], y: first[1]))
            for xy in polygon.dropFirst() {
                path.addLine(to: CGPoint(x: xy[0], y: xy[1]))
            }
            path.closeSubpath()
        }
        guard !path.isEmpty else { return nil }
        // Preserve the holes in letters such as "e" in every material layer.
        glyphs = Path(path.cgPath.normalized(using: .evenOdd))
    }

    var body: some View {
        GeometryReader { proxy in
            ZStack {
                glyphs.stroke(.black.opacity(0.96),
                              style: StrokeStyle(lineWidth: 3, lineJoin: .round))
                if !reduceTransparency {
                    GrowingGlassInk(outline: glyphs, artSize: proxy.size)
                }
                glyphs.fill(.white.opacity(reduceTransparency ? 1 : 0.97))
            }
        }
    }
}

@available(macOS 26.0, *)
struct GuideRingCycle {
    let fraction: CGFloat
    let opacity: Double

    init(elapsed: TimeInterval, reduceMotion: Bool) {
        if reduceMotion {
            fraction = 1
            opacity = 1
            return
        }
        let draw = 1.2, hold = 1.5, fade = 0.5
        let phase = max(0, elapsed).truncatingRemainder(dividingBy: draw + hold + fade)
        fraction = min(1, phase / draw)
        let t = max(0, min(1, (phase - draw - hold) / fade))
        opacity = 1 - t * t * (3 - 2 * t)
    }

    func outline(size: CGSize) -> Path {
        let width = min(5, min(size.width, size.height) / 8)
        let rect = CGRect(origin: .zero, size: size).insetBy(dx: width / 2 + 1, dy: width / 2 + 1)
        guard fraction > 0, !rect.isEmpty else { return Path() }
        let radius = min(rect.width, rect.height) / 2
        let route = Path(roundedRect: rect, cornerRadius: radius)
        return penSweep(fraction == 1 ? route : route.trimmedPath(from: 0, to: fraction), width: width)
    }
}

@available(macOS 26.0, *)
private struct GuideInkView: View {
    let caption: GuideCaption?
    let start = Date()
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    var body: some View {
        Group {
            if let caption {
                caption
            } else {
                GeometryReader { proxy in
                    TimelineView(.animation(minimumInterval: 1 / 30, paused: reduceMotion)) { time in
                        let cycle = GuideRingCycle(elapsed: time.date.timeIntervalSince(start),
                                                   reduceMotion: reduceMotion)
                        GrowingGlassInk(outline: cycle.outline(size: proxy.size), artSize: proxy.size)
                            .opacity(cycle.opacity)
                    }
                }
            }
        }
        .accessibilityHidden(true)
        .allowsHitTesting(false)
        .ignoresSafeArea()
    }
}

@available(macOS 26.0, *)
private final class GuideInkHostingView: NSHostingView<GuideInkView> {
    override var isOpaque: Bool { false }
    override var acceptsFirstResponder: Bool { false }
    override func hitTest(_ point: NSPoint) -> NSView? { nil }
}

// Preserve the bridge ABI. Only rings now run an animation, and they always repeat.
@MainActor
@_cdecl("CGSCreateGuideInkView")
public func CGSCreateGuideInkView(_ ring: Int32, _: Int32,
                                  _ contours: UnsafeMutableRawPointer?) -> UnsafeMutableRawPointer? {
    guard Thread.isMainThread, #available(macOS 26.0, *) else { return nil }
    var caption: GuideCaption?
    if ring == 0 {
        guard let contours,
              let points = Unmanaged<AnyObject>.fromOpaque(contours).takeUnretainedValue() as? [[[CGFloat]]],
              let artwork = GuideCaption(points) else { return nil }
        caption = artwork
    }
    let view = GuideInkHostingView(rootView: GuideInkView(caption: caption))
    view.sizingOptions = []
    view.safeAreaRegions = []
    view.autoresizingMask = [.width, .height]
    view.wantsLayer = true
    view.layer?.backgroundColor = NSColor.clear.cgColor
    view.layer?.isOpaque = false
    return Unmanaged.passRetained(view).toOpaque()
}
