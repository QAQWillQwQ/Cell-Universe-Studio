// A separate startup renderer. The archived Qt artwork renderer is unchanged.
// Only public AppKit, SwiftUI and Core Graphics APIs are used here.
import AppKit
import SwiftUI
import ObjectiveC
import QuartzCore

private struct GlyphDocument: Decodable {
    struct Row: Decodable {
        let bounds: [Double]
        let contours: [[[Double]]]
        let curves: [[[[Double]]]]?
    }
    let size: [Double]
    let rows: [Row]
}

private enum GlyphError: Error {
    case invalidDocument
    case invalidGeometry
    case invalidPath
}

@available(macOS 26.0, *)
private func glyphOutline(contours: [[CGPoint]], frontier: CGFloat? = nil) -> Path {
    var path = Path()
    for contour in contours where contour.count >= 3 {
        var vertices = contour
        if let frontier {
            // Clip the vector contours before creating the glass shape. A
            // vertical half-plane also handles concave outlines: coincident
            // edges on the frontier cancel when normalized with even-odd fill.
            vertices = []
            var previous = contour[contour.count - 1]
            for current in contour {
                let wasInside = previous.x <= frontier
                let isInside = current.x <= frontier
                if wasInside != isInside {
                    let fraction = (frontier - previous.x) / (current.x - previous.x)
                    vertices.append(CGPoint(x: frontier,
                                            y: previous.y + fraction * (current.y - previous.y)))
                }
                if isInside { vertices.append(current) }
                previous = current
            }
        }
        guard vertices.count >= 3 else { continue }
        path.move(to: vertices[0])
        for point in vertices.dropFirst() { path.addLine(to: point) }
        path.closeSubpath()
    }
    // Give SwiftUI winding geometry, preserving letter counters under both
    // fill rules. No post-render mask or system path intersection is needed.
    return path.normalized(eoFill: true)
}

// Split curves at x extrema once, so each reveal only clips monotone pieces.
// The original cubic tangents survive; no raster stair steps or per-frame
// boolean normalization can introduce new facets in the glass boundary.
private struct GlyphCubic {
    let points: [CGPoint]
    var start: CGPoint { points[0] }
    var end: CGPoint { points[3] }

    func split(_ t: CGFloat) -> (GlyphCubic, GlyphCubic) {
        func mix(_ a: CGPoint, _ b: CGPoint) -> CGPoint {
            CGPoint(x: a.x + (b.x - a.x) * t, y: a.y + (b.y - a.y) * t)
        }
        let a = mix(points[0], points[1]), b = mix(points[1], points[2])
        let c = mix(points[2], points[3]), d = mix(a, b), e = mix(b, c)
        let f = mix(d, e)
        return (GlyphCubic(points: [points[0], a, d, f]),
                GlyphCubic(points: [f, e, c, points[3]]))
    }

    func monotonePieces() -> [GlyphCubic] {
        let p = points.map(\.x)
        let a = -p[0] + 3*p[1] - 3*p[2] + p[3]
        let b = 2*(p[0] - 2*p[1] + p[2]), c = p[1] - p[0]
        var roots: [CGFloat] = []
        if abs(a) < 1e-10 {
            if abs(b) > 1e-10 { roots = [-c/b] }
        } else {
            let discriminant = b*b - 4*a*c
            if discriminant > 0 {
                roots = [(-b - sqrt(discriminant))/(2*a), (-b + sqrt(discriminant))/(2*a)]
            }
        }
        roots = roots.filter { $0 > 1e-8 && $0 < 1-1e-8 }.sorted()
        var previous: CGFloat = 0, remainder = self, result: [GlyphCubic] = []
        for root in roots where root - previous > 1e-8 {
            let pieces = remainder.split((root - previous)/(1 - previous))
            result.append(pieces.0); remainder = pieces.1; previous = root
        }
        result.append(remainder)
        return result
    }

    func clipped(_ frontier: CGFloat) -> GlyphCubic? {
        if min(start.x, end.x) > frontier { return nil }
        if max(start.x, end.x) <= frontier { return self }
        let increasing = end.x > start.x
        var lo: CGFloat = 0, hi: CGFloat = 1
        for _ in 0..<26 {
            let t = (lo + hi)/2, u = 1-t
            let x = u*u*u*points[0].x + 3*u*u*t*points[1].x
                  + 3*u*t*t*points[2].x + t*t*t*points[3].x
            if (x < frontier) == increasing { lo = t } else { hi = t }
        }
        let parts = split((lo + hi)/2)
        return increasing ? parts.0 : parts.1
    }
}

@available(macOS 26.0, *)
private func glyphCurveOutline(_ contours: [[GlyphCubic]], frontier: CGFloat? = nil) -> Path {
    var path = Path()
    for contour in contours {
        var began = false
        for original in contour {
            let candidate = frontier.map { original.clipped($0) } ?? original
            guard let curve = candidate else { continue }
            if !began { path.move(to: curve.start); began = true }
            else if path.currentPoint != curve.start { path.addLine(to: curve.start) }
            path.addCurve(to: curve.end, control1: curve.points[1], control2: curve.points[2])
        }
        if began { path.closeSubpath() }
    }
    return path
}

@available(macOS 26.0, *)
private struct GlyphArtwork {
    struct Row {
        let bounds: CGRect
        let contours: [[CGPoint]]
        let outline: Path
        let curves: [[GlyphCubic]]?
    }
    let size: CGSize
    let rows: [Row]

    init(path: String) throws {
        let data = try Data(contentsOf: URL(fileURLWithPath: path))
        guard data.count <= 16 * 1024 * 1024 else { throw GlyphError.invalidDocument }
        let document = try JSONDecoder().decode(GlyphDocument.self, from: data)
        guard document.size.count == 2,
              document.size.allSatisfy({ $0.isFinite && $0 > 0 && $0 <= 16384 }),
              document.rows.count == 2 else { throw GlyphError.invalidDocument }
        size = CGSize(width: document.size[0], height: document.size[1])
        let canvas = CGRect(origin: .zero, size: size).insetBy(dx: -1, dy: -1)
        var decodedRows: [Row] = []
        var pointCount = 0
        for row in document.rows {
            guard row.bounds.count == 4, row.bounds.allSatisfy(\.isFinite),
                  row.bounds[2] > 0, row.bounds[3] > 0,
                  !row.contours.isEmpty else { throw GlyphError.invalidGeometry }
            let bounds = CGRect(x: row.bounds[0], y: row.bounds[1],
                                width: row.bounds[2], height: row.bounds[3])
            guard canvas.contains(bounds) else { throw GlyphError.invalidGeometry }
            var contours: [[CGPoint]] = []
            for contour in row.contours {
                guard contour.count >= 3 else { throw GlyphError.invalidGeometry }
                pointCount += contour.count
                guard pointCount <= 100_000 else { throw GlyphError.invalidGeometry }
                var points: [CGPoint] = []
                for coordinates in contour {
                    guard coordinates.count == 2, coordinates.allSatisfy(\.isFinite) else {
                        throw GlyphError.invalidGeometry
                    }
                    let point = CGPoint(x: coordinates[0], y: coordinates[1])
                    guard canvas.contains(point), bounds.insetBy(dx: -1, dy: -1).contains(point) else {
                        throw GlyphError.invalidGeometry
                    }
                    points.append(point)
                }
                contours.append(points)
            }
            var curves: [[GlyphCubic]]? = nil
            if let decoded = row.curves {
                guard decoded.count == contours.count else { throw GlyphError.invalidGeometry }
                var prepared: [[GlyphCubic]] = []
                for curveContour in decoded {
                    var pieces: [GlyphCubic] = []
                    guard !curveContour.isEmpty else { throw GlyphError.invalidGeometry }
                    for segment in curveContour {
                        guard segment.count == 4 else { throw GlyphError.invalidGeometry }
                        var points: [CGPoint] = []
                        for xy in segment {
                            guard xy.count == 2, xy.allSatisfy(\.isFinite) else { throw GlyphError.invalidGeometry }
                            let point = CGPoint(x: xy[0], y: xy[1])
                            guard canvas.insetBy(dx: -8, dy: -8).contains(point) else { throw GlyphError.invalidGeometry }
                            points.append(point)
                        }
                        pointCount += 4
                        guard pointCount <= 100_000 else { throw GlyphError.invalidGeometry }
                        pieces.append(contentsOf: GlyphCubic(points: points).monotonePieces())
                    }
                    func joined(_ a: CGPoint, _ b: CGPoint) -> Bool {
                        hypot(a.x - b.x, a.y - b.y) < 0.0001
                    }
                    guard let first = pieces.first, let last = pieces.last,
                          joined(last.end, first.start),
                          zip(pieces, pieces.dropFirst()).allSatisfy({ joined($0.end, $1.start) }) else {
                        throw GlyphError.invalidGeometry
                    }
                    prepared.append(pieces)
                }
                curves = prepared
            }
            let outline = curves.map { glyphCurveOutline($0) } ?? glyphOutline(contours: contours)
            guard !outline.isEmpty, outline.boundingRect.width > 0,
                  outline.boundingRect.height > 0 else { throw GlyphError.invalidPath }
            decodedRows.append(Row(bounds: bounds, contours: contours, outline: outline, curves: curves))
        }
        rows = decodedRows
    }

    func outline(progress: Double) -> Path {
        let value = min(1, max(0, progress.isFinite ? progress : 0))
        let fractions = [min(value / 0.7, 1), max(0, (value - 0.7) / 0.3)]
        var result = Path()
        for (row, fraction) in zip(rows, fractions) where fraction > 0 {
            if fraction >= 1 {
                result.addPath(row.outline)
            } else {
                let frontier = row.bounds.minX + row.bounds.width * fraction
                // This changes the geometry supplied to the glass renderer.
                // It is NOT a mask applied to a rectangular glass surface.
                result.addPath(row.curves.map { glyphCurveOutline($0, frontier: frontier) }
                               ?? glyphOutline(contours: row.contours, frontier: frontier))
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
        let scale = min(rect.width / artSize.width, rect.height / artSize.height)
        return outline.applying(CGAffineTransform(
            a: scale, b: 0, c: 0, d: scale,
            tx: rect.midX - artSize.width * scale / 2,
            ty: rect.midY - artSize.height * scale / 2))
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
    let artwork: GlyphArtwork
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
            Color.clear
                .glassEffect(.clear, in: GrowingGlyphShape(outline: state.outline, artSize: artwork.size))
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
    let artwork: GlyphArtwork
    let state: GrowingGlassState
    private var motion = GrowingMotion()
    private var displayLink: CADisplayLink?
    private var displayTarget: GrowingGlassDisplayTarget?
    private var lastTimestamp = 0.0
    private var revealStarted: Double?
    private var intervals: [Double] = []
    private var pathCosts: [Double] = []
    private var reported = false

    init(host: NSView, artwork: GlyphArtwork) {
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
        NSLog("[native-growing-glass] clock=displayLink refreshHz=%ld appearance=%@ appActive=%d windowKey=%d windowMain=%d",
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
        motion.target = max(motion.target, min(1, max(0, requested)))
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
            let artwork = try GlyphArtwork(path: String(cString: jsonPath))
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
        let firstRow = artwork.outline(progress: 0.7)
        // Compare the exact path at the row boundary. A boolean difference
        // may retain path elements even for equal inputs, so its isEmpty
        // property is not a reliable test of geometric equality.
        guard start.isEmpty, !finish.isEmpty, firstRow == artwork.rows[0].outline else {
            NSLog("[native-growing-glass] validation geometry: startEmpty=%d finishEmpty=%d firstRowEqual=%d",
                  start.isEmpty ? 1 : 0, finish.isEmpty ? 1 : 0,
                  firstRow == artwork.rows[0].outline ? 1 : 0)
            return 0
        }
        let donut: [[CGPoint]] = [
            [CGPoint(x: 0, y: 0), CGPoint(x: 20, y: 0),
             CGPoint(x: 20, y: 20), CGPoint(x: 0, y: 20)],
            [CGPoint(x: 5, y: 5), CGPoint(x: 15, y: 5),
             CGPoint(x: 15, y: 15), CGPoint(x: 5, y: 15)]
        ]
        let normalized = glyphOutline(contours: donut)
        guard normalized.contains(CGPoint(x: 2, y: 2)),
              !normalized.contains(CGPoint(x: 10, y: 10)) else {
            NSLog("[native-growing-glass] validation counter: outer=%d hole=%d",
                  normalized.contains(CGPoint(x: 2, y: 2)) ? 1 : 0,
                  normalized.contains(CGPoint(x: 10, y: 10)) ? 1 : 0)
            return 0
        }
        // Known filled, hole and unrevealed points exercise the same vector
        // clipping used for growth. The sideways U must split into two spans.
        let clipped = glyphOutline(contours: donut, frontier: 12)
        guard clipped.contains(CGPoint(x: 2, y: 2)),
              !clipped.contains(CGPoint(x: 10, y: 10)),
              !clipped.contains(CGPoint(x: 18, y: 2)) else {
            NSLog("[native-growing-glass] validation failed: clipping changed counter geometry")
            return 0
        }
        let sidewaysU = [[CGPoint(x: 0, y: 0), CGPoint(x: 10, y: 0),
                          CGPoint(x: 10, y: 10), CGPoint(x: 0, y: 10),
                          CGPoint(x: 0, y: 7), CGPoint(x: 7, y: 7),
                          CGPoint(x: 7, y: 3), CGPoint(x: 0, y: 3)]]
        let split = glyphOutline(contours: sidewaysU, frontier: 6)
        guard split.contains(CGPoint(x: 2, y: 1)),
              split.contains(CGPoint(x: 2, y: 9)),
              !split.contains(CGPoint(x: 2, y: 5)),
              !split.contains(CGPoint(x: 8, y: 1)) else {
            NSLog("[native-growing-glass] validation failed: concave clipping joined separate spans")
            return 0
        }
        func cubicPolygon(_ points: [CGPoint]) -> [GlyphCubic] {
            zip(points, Array(points.dropFirst()) + [points[0]]).map { a, b in
                GlyphCubic(points: [a,
                    CGPoint(x: a.x + (b.x-a.x)/3, y: a.y + (b.y-a.y)/3),
                    CGPoint(x: a.x + 2*(b.x-a.x)/3, y: a.y + 2*(b.y-a.y)/3), b])
            }
        }
        let curveDonut = [cubicPolygon(donut[0]), cubicPolygon(Array(donut[1].reversed()))]
        let curveClip = glyphCurveOutline(curveDonut, frontier: 12)
        let curveSplit = glyphCurveOutline([cubicPolygon(sidewaysU[0])], frontier: 6)
        guard curveClip.contains(CGPoint(x: 2, y: 2)),
              !curveClip.contains(CGPoint(x: 10, y: 10)),
              !curveClip.contains(CGPoint(x: 18, y: 2)),
              curveSplit.contains(CGPoint(x: 2, y: 1)),
              curveSplit.contains(CGPoint(x: 2, y: 9)),
              !curveSplit.contains(CGPoint(x: 2, y: 5)),
              !curveSplit.contains(CGPoint(x: 8, y: 1)) else { return 0 }
        let turning = GlyphCubic(points: [CGPoint(x: 0, y: 0), CGPoint(x: 15, y: 2),
                                          CGPoint(x: -5, y: 8), CGPoint(x: 10, y: 10)])
        let monotone = turning.monotonePieces()
        guard monotone.count == 3, monotone.first?.start == turning.start,
              monotone.last?.end == turning.end else { return 0 }
        for piece in monotone {
            if let part = piece.clipped(5) {
                guard max(part.start.x, part.end.x) <= 5.00001 else { return 0 }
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

        // Real artwork samples must agree with full glyph membership on the
        // revealed side, and must stay absent beyond either row's frontier.
        for progress in [0.175, 0.35, 0.525, 0.85] {
            let growing = artwork.outline(progress: progress)
            let fractions = [min(progress / 0.7, 1), max(0, (progress - 0.7) / 0.3)]
            for y in 0..<19 {
                for x in 0..<37 {
                    let point = CGPoint(x: artwork.size.width * (CGFloat(x) + 0.37) / 37,
                                        y: artwork.size.height * (CGFloat(y) + 0.41) / 19)
                    let expected = zip(artwork.rows, fractions).contains { row, fraction in
                        fraction > 0 && point.x < row.bounds.minX + row.bounds.width * fraction &&
                            row.outline.contains(point)
                    }
                    guard growing.contains(point) == expected else {
                        NSLog("[native-growing-glass] validation failed: artwork clipping at progress %.3f point %@",
                              progress, NSStringFromPoint(point))
                        return 0
                    }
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
        let artwork = try GlyphArtwork(path: String(cString: jsonPath))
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
