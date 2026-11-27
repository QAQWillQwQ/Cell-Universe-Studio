// Click-through, continuously written guide marks, on the same material as the splash.
import AppKit
import SwiftUI

@available(macOS 26.0, *)
struct GuideCaption {
    struct Loop {
        let path: Path
        let first: CGPoint
        let length: CGFloat
        let bounds: CGRect

        init?(_ polygon: [[CGFloat]]) {
            guard polygon.count >= 3, polygon.allSatisfy({ $0.count == 2 && $0.allSatisfy(\.isFinite) }),
                  let firstPoint = polygon.first else { return nil }
            first = CGPoint(x: firstPoint[0], y: firstPoint[1])
            var vector = Path()
            var distance: CGFloat = 0
            var previous = first
            vector.move(to: first)
            for xy in polygon.dropFirst() {
                let point = CGPoint(x: xy[0], y: xy[1])
                vector.addLine(to: point)
                distance += hypot(point.x - previous.x, point.y - previous.y)
                previous = point
            }
            vector.closeSubpath()
            length = distance + hypot(first.x - previous.x, first.y - previous.y)
            path = vector
            bounds = vector.boundingRect
            if bounds.isEmpty || length == 0 { return nil }
        }
    }

    struct Letter {
        let outline: Path
        let route: Loop
        let prefix: Path
        let end: CGFloat
    }
    let letters: [Letter]
    let complete: Path

    init?(_ contours: [[[CGFloat]]]) {
        let loops = contours.compactMap(Loop.init)
        guard !loops.isEmpty else { return nil }
        // Qt supplies glyph contours in reading order, including holes. Gather
        // nested contours before drawing a letter so its counters stay clear.
        var groups: [Int: Path] = [:]
        var order: [Int] = []
        for (index, loop) in loops.enumerated() {
            var outer = index
            for (candidate, parent) in loops.enumerated() where
                parent.bounds != loops[outer].bounds && parent.bounds.contains(loops[outer].bounds)
                    && parent.path.contains(loop.first) {
                outer = candidate
            }
            if groups[outer] == nil { order.append(outer) }
            groups[outer, default: Path()].addPath(loop.path)
        }
        var previous = Path()
        var distance: CGFloat = 0
        var prepared: [Letter] = []
        for index in order {
            guard let group = groups[index] else { continue }
            let outline = Path(group.cgPath.normalized(using: .evenOdd))
            let route = loops[index]
            distance += route.length
            prepared.append(Letter(outline: outline, route: route, prefix: previous, end: distance))
            previous.addPath(outline)
        }
        letters = prepared
        complete = previous
    }

    func outline(at fraction: Double) -> Path {
        guard fraction < 1, let last = letters.last else { return complete }
        let distance = last.end * fraction
        guard let letter = letters.first(where: { $0.end > distance }) else { return complete }
        let progress = max(0, 1 - (letter.end - distance) / letter.route.length)
        let stroke = letter.route.path.trimmedPath(from: 0, to: progress)
        let ink = penSweep(stroke, width: max(4, letter.route.bounds.height * 0.65))
        var result = letter.prefix
        result.addPath(intersect(letter.outline, ink))
        return result
    }
}

@available(macOS 26.0, *)
struct GuideWriting {
    let drawTime: TimeInterval
    private let dwell: TimeInterval

    init(isRing: Bool) {
        drawTime = isRing ? 1.2 : 2.3
        dwell = isRing ? 0.85 : 3.2
    }

    func fraction(elapsed: TimeInterval, repeats: Bool, reduceMotion: Bool) -> CGFloat {
        if reduceMotion { return 1 }
        let elapsed = max(0, elapsed)
        let phase = repeats ? elapsed.truncatingRemainder(dividingBy: drawTime + dwell) : elapsed
        return min(1, phase / drawTime)
    }

    static func ring(size: CGSize, fraction: Double) -> Path {
        let width = min(5, min(size.width, size.height) / 8)
        let rect = CGRect(origin: .zero, size: size).insetBy(dx: width / 2 + 1, dy: width / 2 + 1)
        guard !rect.isEmpty else { return Path() }
        let radius = min(rect.width, rect.height) / 2
        let route = Path(roundedRect: rect, cornerRadius: radius)
        return penSweep(fraction == 1 ? route : route.trimmedPath(from: 0, to: fraction), width: width)
    }
}

@available(macOS 26.0, *)
private struct GuideInkView: View {
    let caption: GuideCaption?
    let repeats: Bool
    let writing: GuideWriting
    let start = Date()
    @State private var finished = false
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    init(caption: GuideCaption?, repeats: Bool) {
        self.caption = caption
        self.repeats = repeats
        writing = GuideWriting(isRing: caption == nil)
    }

    var body: some View {
        GeometryReader { proxy in
            TimelineView(.animation(minimumInterval: 1 / 30, paused: reduceMotion || finished)) { time in
                let fraction = writing.fraction(elapsed: time.date.timeIntervalSince(start),
                                                repeats: repeats, reduceMotion: reduceMotion || finished)
                let size = proxy.size
                let outline = caption?.outline(at: fraction) ?? GuideWriting.ring(size: size, fraction: fraction)
                GrowingGlassInk(outline: outline, artSize: size)
            }
        }
        .task {
            if !repeats {
                do { try await Task.sleep(for: .seconds(writing.drawTime)) }
                catch { return }
                finished = true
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

// The caller owns the returned NSView. Detaching it ends its SwiftUI timeline.
@MainActor
@_cdecl("CGSCreateGuideInkView")
public func CGSCreateGuideInkView(_ ring: Int32, _ repeats: Int32,
                                  _ contours: UnsafeMutableRawPointer?) -> UnsafeMutableRawPointer? {
    guard Thread.isMainThread, #available(macOS 26.0, *) else { return nil }
    var caption: GuideCaption?
    if ring == 0 {
        guard let contours,
              let points = Unmanaged<AnyObject>.fromOpaque(contours).takeUnretainedValue() as? [[[CGFloat]]],
              let artwork = GuideCaption(points) else { return nil }
        caption = artwork
    }
    let view = GuideInkHostingView(rootView: GuideInkView(caption: caption, repeats: repeats != 0))
    view.sizingOptions = []
    view.safeAreaRegions = []
    view.autoresizingMask = [.width, .height]
    view.wantsLayer = true
    view.layer?.backgroundColor = NSColor.clear.cgColor
    view.layer?.isOpaque = false
    return Unmanaged.passRetained(view).toOpaque()
}
