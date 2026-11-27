// A separate startup renderer. The archived Qt artwork renderer is unchanged.
// Only public AppKit, SwiftUI and Core Graphics APIs are used here.
import AppKit
import SwiftUI
import ObjectiveC
import QuartzCore
import CryptoKit

private struct GlyphDocument: Decodable {
    struct Row: Decodable {
        let bounds: [Double]
        let curves: [[[[Double]]]]
    }
    let size: [Double]
    let rows: [Row]
}

private struct HandwritingDocument: Decodable {
    struct Stroke: Decodable {
        let name: String
        let row: Int
        let width: Double
        let start: [Double]
        let curves: [[Double]]
        let clip: [Double]
        let kind: String?
    }
    let schema: Int
    let size: [Double]
    let row_split: Double
    let pen_lift: Double
    let strokes: [Stroke]
}

private enum GlyphError: Error { case invalidDocument, invalidGeometry, invalidPath }

// SwiftUI's lazy strokedPath can still expose an open centerline to Boolean
// operations. Materialize the closed nib outline with Core Graphics first.
func penSweep(_ route: Path, width: CGFloat) -> Path {
    Path(route.cgPath.copy(strokingWithWidth: width, lineCap: .round,
                          lineJoin: .round, miterLimit: 10))
}

// Keep Boolean operands materialized as CGPaths. SwiftUI's deferred Path
// operations can return the uncut second operand when chained on macOS 26.
// Core Graphics produces the actual closed outline, including letter holes.
func intersect(_ first: Path, _ second: Path) -> Path {
    Path(first.cgPath.intersection(second.cgPath, using: .winding))
}

private func unite(_ first: Path, _ second: Path) -> Path {
    if first.isEmpty { return second }
    if second.isEmpty { return first }
    return Path(first.cgPath.union(second.cgPath, using: .winding))
}

// Cache vector outlines, never rendered glass or screenshots. The system
// still computes the live material against the desktop at every refresh.
// Offline geometry avoids a costly Boolean union on the animation thread.
private struct HandwritingFrames {
    static let magic = Data([67, 71, 83, 73, 78, 75, 49, 0])  // CGSINK1
    let size = CGSize(width: 1672, height: 941)
    let frames: [Path]

    init(path: String) throws {
        let url = URL(fileURLWithPath: path)
        let folder = url.deletingLastPathComponent()
        let geometry = try Data(contentsOf: url)
        let routes = try Data(contentsOf: folder.appendingPathComponent("handwriting_strokes.json"))
        let data = try Data(contentsOf: folder.appendingPathComponent("handwriting_paths.bin"), options: .mappedIfSafe)
        guard data.count >= 48, data.count <= 64*1024*1024,
              data.prefix(8) == Self.magic,
              data[8..<40] == Data(SHA256.hash(data: geometry + routes)) else {
            throw GlyphError.invalidDocument
        }
        var cursor = 40
        func byte() throws -> UInt8 {
            guard cursor < data.count else { throw GlyphError.invalidDocument }
            defer { cursor += 1 }; return data[cursor]
        }
        func word() throws -> UInt32 {
            let a = try byte(), b = try byte(), c = try byte(), d = try byte()
            return UInt32(a) | UInt32(b)<<8 | UInt32(c)<<16 | UInt32(d)<<24
        }
        func point() throws -> CGPoint {
            let x = Float(bitPattern: try word()), y = Float(bitPattern: try word())
            guard x.isFinite, y.isFinite, (-8...1680).contains(x), (-8...949).contains(y) else {
                throw GlyphError.invalidGeometry
            }
            return CGPoint(x: CGFloat(x), y: CGFloat(y))
        }
        let count = Int(try word())
        guard (241...1201).contains(count) else { throw GlyphError.invalidDocument }
        var decoded: [Path] = []; decoded.reserveCapacity(count)
        for _ in 0..<count {
            let commands = Int(try word())
            guard commands <= 30_000 else { throw GlyphError.invalidGeometry }
            var path = Path()
            for _ in 0..<commands {
                switch try byte() {
                case 0: path.move(to: try point())
                case 1: path.addLine(to: try point())
                case 2:
                    let control = try point(), end = try point()
                    path.addQuadCurve(to: end, control: control)
                case 3:
                    let first = try point(), second = try point(), end = try point()
                    path.addCurve(to: end, control1: first, control2: second)
                case 4: path.closeSubpath()
                default: throw GlyphError.invalidGeometry
                }
            }
            decoded.append(path)
        }
        guard cursor == data.count, decoded.first!.isEmpty, !decoded.last!.isEmpty else {
            throw GlyphError.invalidDocument
        }
        frames = decoded
    }

    func outline(progress: Double) -> Path {
        let value = min(1, max(0, progress.isFinite ? progress : 0))
        return frames[min(frames.count-1, Int(value*Double(frames.count-1)))]
    }
}

@available(macOS 26.0, *)
private struct GlyphArtwork {
    struct Row { let outline: Path }
    struct Stroke {
        let name: String
        let route: Path
        let region: Path
        let before: Path
        let after: Path
        let origin: CGPoint
        let width: CGFloat
        let start: Double
        let length: Double
        let dot: Bool
    }
    let size: CGSize
    let rows: [Row]
    let strokes: [[Stroke]]
    let totals: [Double]
    let rowSplit: Double

    init(path: String) throws {
        let url = URL(fileURLWithPath: path)
        let data = try Data(contentsOf: url)
        let routeData = try Data(contentsOf: url.deletingLastPathComponent()
            .appendingPathComponent("handwriting_strokes.json"))
        guard data.count <= 16*1024*1024, routeData.count <= 1024*1024 else {
            throw GlyphError.invalidDocument
        }
        let document = try JSONDecoder().decode(GlyphDocument.self, from: data)
        let handwriting = try JSONDecoder().decode(HandwritingDocument.self, from: routeData)
        guard document.size == [1672, 941], document.rows.count == 2,
              handwriting.schema == 1, handwriting.size == document.size,
              handwriting.row_split > 0, handwriting.row_split < 1,
              handwriting.pen_lift.isFinite, handwriting.pen_lift >= 0,
              handwriting.pen_lift <= 100, (1...100).contains(handwriting.strokes.count) else {
            throw GlyphError.invalidDocument
        }
        size = CGSize(width: document.size[0], height: document.size[1])
        rowSplit = handwriting.row_split
        let canvas = CGRect(origin: .zero, size: size).insetBy(dx: -8, dy: -8)
        func point(_ xy: [Double]) throws -> CGPoint {
            guard xy.count == 2, xy.allSatisfy(\.isFinite) else { throw GlyphError.invalidGeometry }
            let p = CGPoint(x: xy[0], y: xy[1])
            guard canvas.contains(p) else { throw GlyphError.invalidGeometry }
            return p
        }
        var decodedRows: [Row] = [], pointCount = 0
        for row in document.rows {
            var outline = Path()
            guard !row.curves.isEmpty else { throw GlyphError.invalidGeometry }
            for contour in row.curves {
                guard let first = contour.first, first.count == 4 else { throw GlyphError.invalidGeometry }
                let start = try point(first[0])
                outline.move(to: start)
                var previous = start
                for curve in contour {
                    guard curve.count == 4 else { throw GlyphError.invalidGeometry }
                    let p = try curve.map(point)
                    pointCount += 4
                    guard pointCount <= 100_000,
                          hypot(p[0].x-previous.x, p[0].y-previous.y) < 0.0001 else {
                        throw GlyphError.invalidGeometry
                    }
                    outline.addCurve(to: p[3], control1: p[1], control2: p[2])
                    previous = p[3]
                }
                guard hypot(start.x-previous.x, start.y-previous.y) < 0.0001 else {
                    throw GlyphError.invalidGeometry
                }
                outline.closeSubpath()
            }
            decodedRows.append(Row(outline: outline))
        }
        rows = decodedRows
        var prepared: [[Stroke]] = [[], []], distances = [0.0, 0.0]
        for spec in handwriting.strokes {
            guard (0...1).contains(spec.row), !spec.name.isEmpty,
                  spec.width.isFinite, spec.width > 0, spec.width <= 200,
                  spec.clip.count == 4, spec.clip.allSatisfy(\.isFinite),
                  spec.clip[2] > 0, spec.clip[3] > 0,
                  (1...100).contains(spec.curves.count),
                  spec.kind == nil || spec.kind == "dot" else { throw GlyphError.invalidGeometry }
            let origin = try point(spec.start)
            var route = Path(); route.move(to: origin)
            for c in spec.curves {
                guard c.count == 6 else { throw GlyphError.invalidGeometry }
                let p = try stride(from: 0, to: 6, by: 2).map { try point(Array(c[$0..<$0+2])) }
                route.addCurve(to: p[2], control1: p[0], control2: p[1])
            }
            let clip = CGRect(x: spec.clip[0], y: spec.clip[1], width: spec.clip[2], height: spec.clip[3])
            let region = intersect(rows[spec.row].outline, Path(clip))
            let dot = spec.kind == "dot"
            // Measure the route once by dense cubic samples. The native trim
            // follows arc length, so loops don't accelerate at Bezier knots.
            var length = 0.0, previous = origin
            for c in spec.curves {
                let a = previous, b = CGPoint(x: c[0], y: c[1])
                let c2 = CGPoint(x: c[2], y: c[3]), end = CGPoint(x: c[4], y: c[5])
                var last = a
                for index in 1...64 {
                    let t = Double(index)/64, u = 1-t
                    let next = CGPoint(x: u*u*u*a.x + 3*u*u*t*b.x + 3*u*t*t*c2.x + t*t*t*end.x,
                                       y: u*u*u*a.y + 3*u*u*t*b.y + 3*u*t*t*c2.y + t*t*t*end.y)
                    length += hypot(next.x-last.x, next.y-last.y); last = next
                }
                previous = end
            }
            length = dot ? 90 : length
            guard length.isFinite, length > 0 else { throw GlyphError.invalidGeometry }
            let radius = spec.width/2
            let sweep = dot ? Path(ellipseIn: CGRect(x: origin.x-radius, y: origin.y-radius,
                                                     width: spec.width, height: spec.width))
                : penSweep(route, width: spec.width)
            let before = prepared[spec.row].last?.after ?? Path()
            let after = unite(before, intersect(region, sweep))
            prepared[spec.row].append(Stroke(name: spec.name, route: route, region: region,
                before: before, after: after, origin: origin, width: spec.width,
                start: distances[spec.row], length: length, dot: dot))
            distances[spec.row] += length + handwriting.pen_lift
        }
        guard prepared.allSatisfy({ !$0.isEmpty }) else { throw GlyphError.invalidGeometry }
        strokes = prepared; totals = distances
    }

    func outline(progress: Double) -> Path {
        let value = min(1, max(0, progress.isFinite ? progress : 0))
        let fractions = [min(value/rowSplit, 1), max(0, (value-rowSplit)/(1-rowSplit))]
        var result = Path()
        for (index, fraction) in fractions.enumerated() where fraction > 0 {
            if fraction >= 1 { result.addPath(rows[index].outline); continue }
            let distance = fraction*totals[index]
            // Offline preparation changes only the active nib intersection;
            // finished letters and the original smooth wordmark stay fixed.
            for (i, stroke) in strokes[index].enumerated() {
                let local = distance-stroke.start
                let nextStart = i+1 < strokes[index].count ? strokes[index][i+1].start : totals[index]
                if distance >= nextStart { continue }
                if local <= 0 { result.addPath(stroke.before) }
                else if local >= stroke.length { result.addPath(stroke.after) }
                else {
                    let fraction = local/stroke.length
                    let radius = stroke.width/2*sqrt(fraction)
                    let sweep = stroke.dot
                        ? Path(ellipseIn: CGRect(x: stroke.origin.x-radius, y: stroke.origin.y-radius,
                                                width: 2*radius, height: 2*radius))
                        : penSweep(stroke.route.trimmedPath(from: 0, to: fraction), width: stroke.width)
                    // Intersect the actual vector geometry BEFORE glassEffect.
                    // This is never a post-render mask over a glass rectangle.
                    result.addPath(unite(stroke.before, intersect(stroke.region, sweep)))
                }
                break
            }
        }
        return result
    }
}

// A single cached path per display frame. SwiftUI layout can ask for the
// shape repeatedly without repeating geometry construction.
@available(macOS 26.0, *)
private struct GrowingGlyphShape: Shape {
    let outline: Path
    let artSize: CGSize
    func path(in rect: CGRect) -> Path {
        guard artSize.width > 0, artSize.height > 0, !rect.isEmpty else { return Path() }
        let scale = min(rect.width / artSize.width, rect.height / artSize.height)
        return outline.applying(CGAffineTransform(
            a: scale, b: 0, c: 0, d: scale,
            tx: rect.midX - artSize.width * scale / 2,
            ty: rect.midY - artSize.height * scale / 2))
    }
}

// The startup lettering and the linking guide both give SwiftUI the current
// ink outline. The system refracts the backdrop inside that geometry.
@available(macOS 26.0, *)
struct GrowingGlassInk: View {
    let outline: Path
    let artSize: CGSize

    var body: some View {
        Color.clear.glassEffect(.clear, in: GrowingGlyphShape(outline: outline, artSize: artSize))
    }
}

@available(macOS 26.0, *)
@MainActor
private final class GrowingGlassState: ObservableObject {
    @Published var outline = Path()
    @Published var calibration = false
}

private func decorativeRevealTarget(elapsed: Double) -> Double {
    min(1, max(0, elapsed / 2.5))
}

// Exact critically damped integration preserves velocity when retargeting.
// This is visual reveal progress, separate from application readiness.
private struct GrowingMotion {
    var position = 0.0, velocity = 0.0, target = 0.0
    private var completionStart: Double?
    private var completionVelocity = 0.0, completionElapsed = 0.0
    mutating func advance(_ seconds: Double) {
        guard seconds > 0, seconds.isFinite else { return }
        let omega = 12.0, dt = min(seconds, 0.1)
        if target == 1 {
            let duration = 0.22
            if completionStart == nil {
                completionStart = position
                // Monotone Hermite endpoint constraints prevent overshoot.
                completionVelocity = min(max(velocity, 0), 3*(1-position)/duration)
            }
            completionElapsed += seconds
            let t = min(1, completionElapsed/duration), t2 = t*t, t3 = t2*t
            let start = completionStart ?? position
            let next = (2*t3-3*t2+1)*start + (t3-2*t2+t)*duration*completionVelocity + (-2*t3+3*t2)
            position = min(1, max(position, next))
            if t >= 1 { position = 1; velocity = 0 }
            return
        }
        let offset = position - target, term = velocity + omega * offset
        let decay = exp(-omega * dt)
        let next = target + (offset + term * dt) * decay
        velocity = (velocity - omega * term * dt) * decay
        position = min(target, max(position, next))
        if target - position < 0.000002 { position = target; velocity = 0 }
        if target == 1 && target - position < 0.00005 { position = 1; velocity = 0 }
    }
}

@available(macOS 26.0, *)
private struct GrowingGlassContent: View {
    let artwork: HandwritingFrames
    @ObservedObject var state: GrowingGlassState

    var body: some View {
        // A single shape contains both rows, so the system receives their
        // true outlines together instead of unrelated rectangular materials.
        ZStack {
            if state.calibration {
                // Manual acceptance only: known straight lines make real
                // displacement visible. Normal startup has no background.
                Canvas { context, size in
                    context.fill(Path(CGRect(origin: .zero, size: size)), with: .color(.white))
                    var lines = Path()
                    for x in stride(from: 0.0, through: size.width, by: 90) {
                        lines.move(to: CGPoint(x: x, y: 0))
                        lines.addLine(to: CGPoint(x: x, y: size.height))
                    }
                    for y in stride(from: 0.0, through: size.height, by: 90) {
                        lines.move(to: CGPoint(x: 0, y: y))
                        lines.addLine(to: CGPoint(x: size.width, y: y))
                    }
                    context.stroke(lines, with: .color(.black.opacity(0.8)), lineWidth: 1.5)
                }
            }
            GrowingGlassInk(outline: state.outline, artSize: artwork.size)
            if state.calibration {
                VStack {
                    Color.clear.frame(width: 200, height: 58)
                        .glassEffect(.clear, in: Capsule())
                    Spacer()
                }.padding(.top, 14)
            }
        }
            .allowsHitTesting(false)
            .accessibilityHidden(true)
            .ignoresSafeArea()
    }
}

@available(macOS 26.0, *)
@MainActor
private final class GrowingGlassHostingView: NSHostingView<GrowingGlassContent> {
    override var isOpaque: Bool { false }
    override var acceptsFirstResponder: Bool { false }
    override func hitTest(_ point: NSPoint) -> NSView? { nil }
}

@available(macOS 26.0, *)
@MainActor
private final class GrowingGlassAttachment: NSObject {
    weak var host: NSView?
    let hosting: GrowingGlassHostingView
    let artwork: HandwritingFrames
    let state: GrowingGlassState
    private var motion = GrowingMotion()
    private var loadingProgress = 0.0
    private var displayLink: CADisplayLink?
    private var displayTarget: GrowingGlassDisplayTarget?
    private var lastTimestamp = 0.0
    private var revealStarted: Double?
    private var intervals: [Double] = []
    private var pathCosts: [Double] = []
    private var reported = false

    init(host: NSView, artwork: HandwritingFrames) {
        self.host = host
        self.artwork = artwork
        let viewState = GrowingGlassState()
        state = viewState
        hosting = GrowingGlassHostingView(rootView: GrowingGlassContent(artwork: artwork, state: viewState))
        super.init()
        hosting.sizingOptions = []
        hosting.safeAreaRegions = []
        hosting.wantsLayer = true
        hosting.layer?.backgroundColor = NSColor.clear.cgColor
        hosting.layer?.isOpaque = false
        host.postsFrameChangedNotifications = true
        NotificationCenter.default.addObserver(self, selector: #selector(frameChanged(_:)),
                                               name: NSView.frameDidChangeNotification, object: host)
        synchronize()
        let target = GrowingGlassDisplayTarget()
        target.owner = self
        displayTarget = target
        let link = hosting.displayLink(target: target, selector: #selector(GrowingGlassDisplayTarget.tick(_:)))
        link.add(to: .main, forMode: .common)
        displayLink = link
        NSLog("[native-growing-glass] reveal=handwriting clock=displayLink refreshHz=%ld appearance=%@ appActive=%d windowKey=%d windowMain=%d",
              host.window?.screen?.maximumFramesPerSecond ?? 0,
              host.effectiveAppearance.name.rawValue, NSApp.isActive ? 1 : 0,
              host.window?.isKeyWindow == true ? 1 : 0, host.window?.isMainWindow == true ? 1 : 0)
    }

    @objc private func frameChanged(_ notification: Notification) { synchronize() }

    func synchronize() {
        guard let host, let parent = host.superview else { return }
        let views = parent.subviews
        let hostIndex = views.firstIndex(where: { $0 === host })
        let glassIndex = views.firstIndex(where: { $0 === hosting })
        if hosting.superview !== parent || hostIndex == nil || glassIndex == nil ||
            glassIndex! + 1 != hostIndex! {
            hosting.removeFromSuperview()
            parent.addSubview(hosting, positioned: .below, relativeTo: host)
        }
        if hosting.frame != host.frame { hosting.frame = host.frame }
        hosting.isHidden = host.isHidden
    }

    var presentedProgress: Double { motion.position }

    func update(progress requested: Double) {
        guard requested.isFinite else { return }
        // Loading milestones must not skip handwriting when startup is fast.
        loadingProgress = max(loadingProgress, min(1, max(0, requested)))
    }

    func tick(_ link: CADisplayLink) {
        let now = link.timestamp
        let dt = lastTimestamp > 0 ? now - lastTimestamp : link.duration
        lastTimestamp = now
        // Decorative lettering must finish even when the editor is waiting
        // for a macOS file permission decision. Closing is still controlled
        // solely by the editor's ready message, not this visual clock.
        if revealStarted == nil { revealStarted = now }
        let reveal = decorativeRevealTarget(elapsed: now - (revealStarted ?? now))
        motion.target = max(motion.target, reveal)
        guard motion.position < motion.target else { return }
        intervals.append(dt)
        if intervals.count > 20_000 { intervals.removeFirst(10_000) }
        motion.advance(dt)
        let started = CACurrentMediaTime()
        let path = artwork.outline(progress: motion.position)
        pathCosts.append(CACurrentMediaTime() - started)
        var transaction = Transaction()
        transaction.disablesAnimations = true
        withTransaction(transaction) { state.outline = path }
    }

    func setCalibration(_ enabled: Bool) {
        state.calibration = enabled
        NSLog("[native-growing-glass] calibration grid=%d", enabled ? 1 : 0)
    }

    private func reportTiming() {
        guard !reported else { return }; reported = true
        func percentile(_ values: [Double], _ fraction: Double) -> Double {
            let sorted = values.sorted()
            return sorted.isEmpty ? 0 : sorted[min(sorted.count - 1, Int(Double(sorted.count - 1) * fraction))] * 1000
        }
        NSLog("[native-growing-glass] frame_timing samples=%ld interval_p50_ms=%.3f interval_p95_ms=%.3f interval_max_ms=%.3f geometry_p95_ms=%.3f geometry_max_ms=%.3f final_progress=%.6f target=%.6f",
              intervals.count, percentile(intervals, 0.5), percentile(intervals, 0.95),
              percentile(intervals, 1), percentile(pathCosts, 0.95), percentile(pathCosts, 1),
              motion.position, motion.target)
    }

    func remove() {
        reportTiming()
        displayLink?.invalidate(); displayLink = nil; displayTarget = nil
        NotificationCenter.default.removeObserver(self)
        hosting.removeFromSuperview()
    }

    isolated deinit {
        displayLink?.invalidate()
        NotificationCenter.default.removeObserver(self)
        hosting.removeFromSuperview()
    }
}

@available(macOS 26.0, *)
@MainActor
private final class GrowingGlassDisplayTarget: NSObject {
    weak var owner: GrowingGlassAttachment?
    @objc func tick(_ link: CADisplayLink) { owner?.tick(link) }

}

@MainActor private var growingGlassAttachmentKey: UInt8 = 0

// C entry points must be called on the Qt GUI thread. They never activate the
// application, change Dock policy, or manipulate any Studio editor window.
@_cdecl("CGSInstallGrowingGlass")
public func CGSInstallGrowingGlass(_ nativeHost: UnsafeMutableRawPointer?,
                                  _ jsonPath: UnsafePointer<CChar>?) -> Int32 {
    guard Thread.isMainThread, let nativeHost, let jsonPath else { return 0 }
    guard #available(macOS 26.0, *) else { return 0 }
    return MainActor.assumeIsolated {
        guard let host = Unmanaged<AnyObject>.fromOpaque(nativeHost).takeUnretainedValue() as? NSView,
              host.superview != nil, host.window != nil, !host.bounds.isEmpty else { return 0 }
        do {
            let artwork = try HandwritingFrames(path: String(cString: jsonPath))
            if let old = objc_getAssociatedObject(host, &growingGlassAttachmentKey) as? GrowingGlassAttachment {
                old.remove()
            }
            let attachment = GrowingGlassAttachment(host: host, artwork: artwork)
            host.window?.isOpaque = false
            host.window?.backgroundColor = .clear
            objc_setAssociatedObject(host, &growingGlassAttachmentKey, attachment,
                                     .OBJC_ASSOCIATION_RETAIN_NONATOMIC)
            let workspace = NSWorkspace.shared
            NSLog("[native-growing-glass] installed SwiftUI glyph shape; no bitmap overlay; reduceTransparency=%d reduceMotion=%d increaseContrast=%d alpha=%.2f windowOpaque=%d",
                  workspace.accessibilityDisplayShouldReduceTransparency ? 1 : 0,
                  workspace.accessibilityDisplayShouldReduceMotion ? 1 : 0,
                  workspace.accessibilityDisplayShouldIncreaseContrast ? 1 : 0,
                  attachment.hosting.alphaValue, host.window?.isOpaque == true ? 1 : 0)
            return 2
        } catch {
            NSLog("[native-growing-glass] invalid artwork: %@", String(describing: error))
            return 0
        }
    }
}

@_cdecl("CGSUpdateGrowingGlass")
public func CGSUpdateGrowingGlass(_ nativeHost: UnsafeMutableRawPointer?, _ progress: Double) {
    guard Thread.isMainThread, let nativeHost else { return }
    guard #available(macOS 26.0, *) else { return }
    MainActor.assumeIsolated {
        let host = Unmanaged<AnyObject>.fromOpaque(nativeHost).takeUnretainedValue()
        (objc_getAssociatedObject(host, &growingGlassAttachmentKey) as? GrowingGlassAttachment)?
            .update(progress: progress)
    }
}

@_cdecl("CGSGrowingGlassProgress")
public func CGSGrowingGlassProgress(_ nativeHost: UnsafeMutableRawPointer?) -> Double {
    guard Thread.isMainThread, let nativeHost else { return -1 }
    guard #available(macOS 26.0, *) else { return -1 }
    return MainActor.assumeIsolated {
        let host = Unmanaged<AnyObject>.fromOpaque(nativeHost).takeUnretainedValue()
        return (objc_getAssociatedObject(host, &growingGlassAttachmentKey) as? GrowingGlassAttachment)?
            .presentedProgress ?? -1
    }
}

@_cdecl("CGSSetGrowingGlassCalibration")
public func CGSSetGrowingGlassCalibration(_ nativeHost: UnsafeMutableRawPointer?, _ enabled: Int32) {
    guard Thread.isMainThread, let nativeHost else { return }
    guard #available(macOS 26.0, *) else { return }
    MainActor.assumeIsolated {
        let host = Unmanaged<AnyObject>.fromOpaque(nativeHost).takeUnretainedValue()
        (objc_getAssociatedObject(host, &growingGlassAttachmentKey) as? GrowingGlassAttachment)?
            .setCalibration(enabled != 0)
    }
}

@_cdecl("CGSRemoveGrowingGlass")
public func CGSRemoveGrowingGlass(_ nativeHost: UnsafeMutableRawPointer?) {
    guard Thread.isMainThread, let nativeHost else { return }
    guard #available(macOS 26.0, *) else { return }
    MainActor.assumeIsolated {
        let host = Unmanaged<AnyObject>.fromOpaque(nativeHost).takeUnretainedValue()
        (objc_getAssociatedObject(host, &growingGlassAttachmentKey) as? GrowingGlassAttachment)?.remove()
        objc_setAssociatedObject(host, &growingGlassAttachmentKey, nil, .OBJC_ASSOCIATION_RETAIN_NONATOMIC)
    }
}

// Lightweight validation: no NSApplication, windows, screenshots or capture.
// 2 means valid native geometry; it does not mean desktop appearance passed.
@_cdecl("CGSValidateGrowingGlass")
public func CGSValidateGrowingGlass(_ jsonPath: UnsafePointer<CChar>?) -> Int32 {
    guard let jsonPath else { return 0 }
    guard #available(macOS 26.0, *) else { return 0 }
    do {
        let artwork = try GlyphArtwork(path: String(cString: jsonPath))
        let start = artwork.outline(progress: 0)
        let finish = artwork.outline(progress: 1)
        let firstRow = artwork.outline(progress: artwork.rowSplit)
        guard start.isEmpty, !finish.isEmpty, firstRow == artwork.rows[0].outline else {
            NSLog("[native-growing-glass] invalid reveal endpoints"); return 0
        }
        // A C starts at its upper-right curl and returns left. A horizontal
        // reveal cannot include this curl while the left bowl is still absent.
        let beginning = artwork.outline(progress: 0.01)
        guard beginning.contains(CGPoint(x: 286, y: 310)),
              !beginning.contains(CGPoint(x: 82, y: 430)) else {
            NSLog("[native-growing-glass] invalid initial C stroke"); return 0
        }
        // No foreground outside the artwork, no closed counters, no loss of
        // already written material. Include row boundaries and delayed dots.
        let boundary = penSweep(finish, width: 1)
        var previousOutline = Path()
        for progress in [0.01, 0.04, 0.12, 0.3, 0.55, 0.69, 0.7, 0.85, 0.99, 1.0] {
            let current = artwork.outline(progress: progress)
            for y in stride(from: 160.5, through: 875.5, by: 11) {
                for x in stride(from: 43.5, through: 1654.5, by: 11) {
                    let p = CGPoint(x: x, y: y)
                    if current.contains(p) && !finish.contains(p) && !boundary.contains(p) {
                        NSLog("[native-growing-glass] outside artwork p=%.3f x=%.1f y=%.1f", progress,x,y); return 0
                    }
                    if previousOutline.contains(p) && !current.contains(p) && !boundary.contains(p) {
                        NSLog("[native-growing-glass] lost ink p=%.3f x=%.1f y=%.1f", progress,x,y); return 0
                    }
                }
            }
            previousOutline = current
        }
        for row in 0..<2 {
            guard let completed = artwork.strokes[row].last?.after else { return 0 }
            var total = 0, missing = 0
            for y in stride(from: 160.5, through: 875.5, by: 4) {
                for x in stride(from: 43.5, through: 1654.5, by: 4) {
                    let p = CGPoint(x: x, y: y)
                    if artwork.rows[row].outline.contains(p) {
                        total += 1
                        if !completed.contains(p) && !boundary.contains(p) { missing += 1 }
                    }
                }
            }
            guard total > 0, missing == 0 else {
                NSLog("[native-growing-glass] incomplete pen coverage row=%d missing=%d total=%d", row, missing, total)
                return 0
            }
        }
        // Timing integration keeps velocity on retarget and stays independent
        // of 60/120 Hz sampling. Visual completion does not close the panel.
        var slow = GrowingMotion(), fast = GrowingMotion()
        slow.target = 0.6; fast.target = 0.6
        for _ in 0..<60 { slow.advance(1.0/60) }
        for _ in 0..<120 { fast.advance(1.0/120) }
        guard abs(slow.position-fast.position) < 1e-8, slow.position <= 0.6 else { return 0 }
        let velocity = slow.velocity
        slow.target = 0.8
        guard slow.velocity == velocity else { return 0 }
        var previous = slow.position
        for _ in 0..<120 {
            slow.advance(1.0/60)
            guard slow.position >= previous, slow.position <= 0.8 else { return 0 }
            previous = slow.position
        }
        slow.target = 1
        for _ in 0..<14 { slow.advance(1.0/60) }
        guard slow.position == 1 else { return 0 }
        var earlyCompletion = GrowingMotion()
        earlyCompletion.target = 1
        for _ in 0..<14 { earlyCompletion.advance(1.0/60) }
        guard earlyCompletion.position == 1 else { return 0 }

        // A parent blocked on file authorization sends no new milestones.
        // The display clock must still reveal the whole wordmark smoothly.
        for rate in [60, 120] {
            var waiting = GrowingMotion()
            var previousPosition = 0.0
            for frame in 0...(rate * 3) {
                waiting.target = max(waiting.target,
                    decorativeRevealTarget(elapsed: Double(frame) / Double(rate)))
                waiting.advance(1.0 / Double(rate))
                guard waiting.position >= previousPosition,
                      waiting.position <= 1 else { return 0 }
                previousPosition = waiting.position
            }
            guard waiting.position == 1 else { return 0 }
        }

        let cache = try HandwritingFrames(path: String(cString: jsonPath))
        guard cache.frames.count == 481 else { return 0 }
        // Compare stored vectors with regenerated paths, allowing only Float32
        // coordinate rounding. Check curves, counters and stroke boundaries.
        for index in [0, 5, 38, 115, 249, 335, 336, 400, 465, 480] {
            let expected = artwork.outline(progress: Double(index)/480)
            let stored = cache.frames[index]
            let edge = penSweep(expected, width: 0.1)
            for y in stride(from: 160.5, through: 875.5, by: 13) {
                for x in stride(from: 43.5, through: 1654.5, by: 13) {
                    let point = CGPoint(x: x, y: y)
                    if expected.contains(point) != stored.contains(point) && !edge.contains(point) { return 0 }
                }
            }
        }
        return 2
    } catch {
        NSLog("[native-growing-glass] validation failed: %@", String(describing: error))
        return 0
    }
}

@_cdecl("CGSGrowingGlassInstalled")
public func CGSGrowingGlassInstalled(_ nativeHost: UnsafeMutableRawPointer?) -> Int32 {
    guard Thread.isMainThread, let nativeHost else { return 0 }
    guard #available(macOS 26.0, *) else { return 0 }
    return MainActor.assumeIsolated {
        let host = Unmanaged<AnyObject>.fromOpaque(nativeHost).takeUnretainedValue()
        guard let attachment = objc_getAssociatedObject(host, &growingGlassAttachmentKey) as? GrowingGlassAttachment,
              let native = attachment.host, native.window != nil, let parent = native.superview,
              attachment.hosting.superview === parent,
              attachment.hosting.window === native.window,
              attachment.hosting.frame == native.frame,
              let hostIndex = parent.subviews.firstIndex(where: { $0 === native }),
              let glassIndex = parent.subviews.firstIndex(where: { $0 === attachment.hosting }),
              glassIndex + 1 == hostIndex else { return 0 }
        return 2
    }
}

// Non-GUI CPU geometry cost only, not a claim about GPU presentation FPS.
@_cdecl("CGSBenchmarkGrowingGlass")
public func CGSBenchmarkGrowingGlass(_ jsonPath: UnsafePointer<CChar>?, _ samples: Int32) -> Double {
    guard let jsonPath, samples > 0, samples <= 10000 else { return -1 }
    guard #available(macOS 26.0, *) else { return -1 }
    do {
        let artwork = try HandwritingFrames(path: String(cString: jsonPath))
        let started = CACurrentMediaTime()
        var checksum = 0.0
        for index in 1...Int(samples) {
            let path = artwork.outline(progress: Double(index)/Double(samples))
            checksum += path.boundingRect.width
        }
        guard checksum > 0 else { return -1 }
        return (CACurrentMediaTime() - started) * 1000 / Double(samples)
    } catch { return -1 }
}

// Development tool only. Both application package modes ship the same cache;
// their launch path never invokes this expensive geometry preparation.
@_cdecl("CGSExportHandwritingFrames")
public func CGSExportHandwritingFrames(_ jsonPath: UnsafePointer<CChar>?,
                                       _ outputPath: UnsafePointer<CChar>?) -> Int32 {
    guard let jsonPath, let outputPath else { return 0 }
    guard #available(macOS 26.0, *) else { return 0 }
    do {
        let input = String(cString: jsonPath), url = URL(fileURLWithPath: input)
        let artwork = try GlyphArtwork(path: input)
        let geometry = try Data(contentsOf: url)
        let routes = try Data(contentsOf: url.deletingLastPathComponent().appendingPathComponent("handwriting_strokes.json"))
        var data = HandwritingFrames.magic + Data(SHA256.hash(data: geometry + routes))
        func word(_ value: UInt32) {
            var little = value.littleEndian
            withUnsafeBytes(of: &little) { data.append(contentsOf: $0) }
        }
        func point(_ value: CGPoint) {
            word(Float(value.x).bitPattern); word(Float(value.y).bitPattern)
        }
        word(481)
        for index in 0...480 {
            let outline = artwork.outline(progress: Double(index)/480)
            // SwiftUI represents an empty path's CGPath with an infinite
            // sentinel rectangle. Store no commands for an empty stage.
            if outline.isEmpty { word(0); continue }
            let path = outline.cgPath
            var count: UInt32 = 0
            path.applyWithBlock { _ in count += 1 }
            word(count)
            path.applyWithBlock { element in
                let e = element.pointee
                data.append(UInt8(e.type.rawValue))
                let n: Int
                switch e.type {
                case .moveToPoint, .addLineToPoint: n = 1
                case .addQuadCurveToPoint: n = 2
                case .addCurveToPoint: n = 3
                case .closeSubpath: n = 0
                @unknown default: n = 0
                }
                for i in 0..<n { point(e.points[i]) }
            }
        }
        // This is a disposable candidate path. The Python tool validates it
        // before promotion; Foundation's atomic metadata copy fails on exFAT.
        try data.write(to: URL(fileURLWithPath: String(cString: outputPath)))
        return 2
    } catch {
        NSLog("[native-growing-glass] export failed: %@", String(describing: error)); return 0
    }
}
