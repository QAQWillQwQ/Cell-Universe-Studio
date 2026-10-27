// A separate startup renderer. The archived Qt artwork renderer is unchanged.
// Only public AppKit, SwiftUI and Core Graphics APIs are used here.
import AppKit
import SwiftUI
import ObjectiveC

private struct GlyphDocument: Decodable {
    struct Row: Decodable {
        let bounds: [Double]
        let contours: [[[Double]]]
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

@available(macOS 26.0, *)
private struct GlyphArtwork {
    struct Row {
        let bounds: CGRect
        let contours: [[CGPoint]]
        let outline: Path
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
            let outline = glyphOutline(contours: contours)
            guard !outline.isEmpty, outline.boundingRect.width > 0,
                  outline.boundingRect.height > 0 else { throw GlyphError.invalidPath }
            decodedRows.append(Row(bounds: bounds, contours: contours, outline: outline))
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
                result.addPath(glyphOutline(contours: row.contours, frontier: frontier))
            }
        }
        return result
    }
}

@available(macOS 26.0, *)
private struct GrowingGlyphShape: Shape {
    let artwork: GlyphArtwork
    var progress: Double

    var animatableData: Double {
        get { progress }
        set { progress = newValue }
    }

    func path(in rect: CGRect) -> Path {
        let scale = min(rect.width / artwork.size.width, rect.height / artwork.size.height)
        let transform = CGAffineTransform(
            a: scale, b: 0, c: 0, d: scale,
            tx: rect.midX - artwork.size.width * scale / 2,
            ty: rect.midY - artwork.size.height * scale / 2)
        return artwork.outline(progress: progress).applying(transform)
    }
}

@available(macOS 26.0, *)
private struct GrowingGlassContent: View {
    let artwork: GlyphArtwork
    let progress: Double
    var calibration = false

    var body: some View {
        // A single shape contains both rows, so the system receives their
        // true outlines together instead of unrelated rectangular materials.
        ZStack {
            if calibration {
                // Manual acceptance only: known straight lines make real
                // displacement visible. Normal startup has no background.
                Canvas { context, size in
                    context.fill(Path(CGRect(origin: .zero, size: size)), with: .color(.white))
                    var lines = Path()
                    for x in stride(from: 0.0, through: size.width, by: 18) {
                        lines.move(to: CGPoint(x: x, y: 0))
                        lines.addLine(to: CGPoint(x: x, y: size.height))
                    }
                    for y in stride(from: 0.0, through: size.height, by: 18) {
                        lines.move(to: CGPoint(x: 0, y: y))
                        lines.addLine(to: CGPoint(x: size.width, y: y))
                    }
                    context.stroke(lines, with: .color(.black.opacity(0.8)), lineWidth: 1.5)
                }
            }
            Color.clear
                .glassEffect(.clear, in: GrowingGlyphShape(artwork: artwork, progress: progress))
            if calibration {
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
    private(set) var progress = 0.0
    private var calibration = false

    init(host: NSView, artwork: GlyphArtwork) {
        self.host = host
        self.artwork = artwork
        hosting = GrowingGlassHostingView(rootView: GrowingGlassContent(artwork: artwork, progress: 0))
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

    func update(progress requested: Double) {
        guard requested.isFinite else { return }
        let next = min(1, max(0, requested))
        synchronize()
        guard next != progress else { return }
        progress = next
        // Python supplies the smooth progress samples. Avoid a second delayed
        // animation that could close the helper before its lettering is full.
        var transaction = Transaction()
        transaction.disablesAnimations = true
        withTransaction(transaction) {
            hosting.rootView = GrowingGlassContent(artwork: artwork, progress: next, calibration: calibration)
        }
    }

    func setCalibration(_ enabled: Bool) {
        calibration = enabled
        hosting.rootView = GrowingGlassContent(artwork: artwork, progress: progress, calibration: enabled)
        NSLog("[native-growing-glass] calibration grid=%d", enabled ? 1 : 0)
    }

    func remove() {
        NotificationCenter.default.removeObserver(self)
        hosting.removeFromSuperview()
    }

    isolated deinit {
        NotificationCenter.default.removeObserver(self)
        hosting.removeFromSuperview()
    }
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
