// WebKit runs the original title animation. Only the animated letter interiors
// use system glass. Both layers use the same glyph bounds in CSS pixels.
import AppKit
import SwiftUI
import WebKit
import ObjectiveC
import QuartzCore

// The bundled authoring tool emits absolute SVG M/L/C/Z commands. The very
// same paths (including counters and disconnected dots) are painted by CSS.
func readStudioHandwritingGlyph(_ record: [String: Any]) -> CGPath? {
    guard let d = record["d"] as? String, let box = record["bounds"] as? [Double],
          box.count == 4, box[2] > 0, box[3] > 0 else { return nil }
    // Read the generated ASCII path directly. Double handles decimal conversion
    // without consulting the user locale for each coordinate.
    let bytes = Array(d.utf8) + [0]
    let digits = UInt8(ascii: "0")...UInt8(ascii: "9")
    var i = 0
    func skipSeparators() {
        while bytes[i] == UInt8(ascii: ",") || (bytes[i] > 0 && bytes[i] <= 32) { i += 1 }
    }
    func skipSign() {
        if bytes[i] == UInt8(ascii: "+") || bytes[i] == UInt8(ascii: "-") { i += 1 }
    }
    func number() -> Double? {
        skipSeparators()
        let start = i
        skipSign()
        while digits.contains(bytes[i]) || bytes[i] == UInt8(ascii: ".") { i += 1 }
        if bytes[i] == UInt8(ascii: "E") || bytes[i] == UInt8(ascii: "e") {
            i += 1
            skipSign()
            while digits.contains(bytes[i]) { i += 1 }
        }
        guard let n = Double(String(decoding: bytes[start..<i], as: UTF8.self)), n.isFinite else { return nil }
        return n
    }
    func point() -> CGPoint? {
        guard let x = number(), let y = number() else { return nil }
        return CGPoint(x: x, y: y)
    }
    var path = Path()
    while true {
        skipSeparators()
        let cmd = bytes[i]
        if i == bytes.count - 1 { break }
        i += 1
        switch cmd {
        case UInt8(ascii: "M"):
            guard let p = point() else { return nil }
            path.move(to: p)
        case UInt8(ascii: "L"):
            guard let p = point() else { return nil }
            path.addLine(to: p)
        case UInt8(ascii: "Q"):
            guard let c = point(), let p = point() else { return nil }
            path.addQuadCurve(to: p, control: c)
        case UInt8(ascii: "C"):
            guard let c1 = point(), let c2 = point(), let p = point() else { return nil }
            path.addCurve(to: p, control1: c1, control2: c2)
        case UInt8(ascii: "Z"):
            path.closeSubpath()
        default:
            return nil
        }
    }
    let local = CGAffineTransform(a: 1 / box[2], b: 0, c: 0, d: 1 / box[3],
                                  tx: -box[0] / box[2] - 0.5, ty: -box[1] / box[3] - 0.5)
    return path.normalized(eoFill: true).applying(local).cgPath
}

// Only cache vector geometry. SwiftUI still samples the live backdrop at each
// new screen position when the desktop or a moving letter changes.
private struct GlyphGeometry {
    let linear: CGAffineTransform
    let bounds: CGRect
    let local: Path

    init(outline: Path, linear: CGAffineTransform) {
        self.linear = linear
        let path = outline.applying(linear)
        bounds = path.boundingRect
        local = path.offsetBy(dx: -bounds.minX, dy: -bounds.minY)
    }
}

private struct MovingGlyph: Identifiable {
    let id: Int
    let geometry: GlyphGeometry
    let center: CGPoint
    let opacity: Double
}

private final class FloatingModel: ObservableObject {
    @Published private(set) var letters: [MovingGlyph] = []
    private var outlines: [Path] = []
    private var lastPoses: [Double] = []
    private var lastScale = CGSize.zero

    func setOutlines(_ paths: [CGPath]) {
        outlines = paths.map { Path($0) }
        lastPoses.removeAll()
    }

    func submit(_ poses: [Double], sx: Double, sy: Double) -> Bool {
        // Each WebKit pose contains x, y, ink width, ink height, the four
        // linear matrix coefficients, opacity and blur, in that order.
        guard !outlines.isEmpty, poses.count == outlines.count * 10 else { return false }
        let scale = CGSize(width: sx, height: sy)
        if scale == lastScale && poses == lastPoses { return true }

        let reusable = !lastPoses.isEmpty && letters.count == outlines.count
        var result: [MovingGlyph] = []
        result.reserveCapacity(outlines.count)
        for i in outlines.indices {
            let k = i * 10
            let w = poses[k + 2], h = poses[k + 3]
            let linear = CGAffineTransform(a: poses[k + 4] * w * sx, b: poses[k + 5] * w * sy,
                                           c: poses[k + 6] * h * sx, d: poses[k + 7] * h * sy,
                                           tx: 0, ty: 0)
            let geometry: GlyphGeometry
            if reusable && letters[i].geometry.linear == linear {
                geometry = letters[i].geometry
            } else {
                geometry = GlyphGeometry(outline: outlines[i], linear: linear)
            }
            let center = CGPoint(x: poses[k] * sx + geometry.bounds.midX,
                                 y: poses[k + 1] * sy + geometry.bounds.midY)
            // Soften the moving lens with the CSS blur amount while keeping
            // the background refraction live.
            let opacity = poses[k + 8] / (1 + max(0, poses[k + 9]) / 6)
            result.append(MovingGlyph(id: i, geometry: geometry, center: center, opacity: opacity))
        }
        lastScale = scale
        lastPoses = poses
        letters = result
        return true
    }
}

private struct GlassOutline: Shape {
    let path: Path
    func path(in rect: CGRect) -> Path { path }
}

@available(macOS 26.0, *)
private struct FloatingGlassContent: View {
    @ObservedObject var model: FloatingModel
    var body: some View {
        ZStack(alignment: .topLeading) {
            ForEach(model.letters) { letter in
                let geometry = letter.geometry
                Color.clear
                    .frame(width: geometry.bounds.width, height: geometry.bounds.height)
                    .glassEffect(.clear.tint(.cyan.opacity(0.10)), in: GlassOutline(path: geometry.local))
                    .opacity(letter.opacity)
                    .position(letter.center)
            }
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
        .transaction { $0.animation = nil }
        .allowsHitTesting(false)
    }
}

@available(macOS 26.0, *)
private final class FloatingHostingView: NSHostingView<FloatingGlassContent> {
    override var isOpaque: Bool { false }
    override func hitTest(_ point: NSPoint) -> NSView? { nil }
}

private final class ClearWebView: WKWebView {
    override var isOpaque: Bool { false }
}

@available(macOS 26.0, *)
@MainActor private final class FloatingScene: NSView, WKScriptMessageHandler, WKNavigationDelegate {
    private let web: ClearWebView
    private let glass: FloatingHostingView
    private let model = FloatingModel()
    private let frameMetrics = FloatingFrameMetrics()
    private var displayHz = 0
    private var lastHover: Bool?
    private(set) var status: Int32 = 1
    private(set) var seconds: Double = -1

    override var isOpaque: Bool { false }

    init(frame: NSRect, page: URL) {
        let config = WKWebViewConfiguration()
        config.websiteDataStore = .nonPersistent()
        web = ClearWebView(frame: .zero, configuration: config)
        glass = FloatingHostingView(rootView: FloatingGlassContent(model: model))
        super.init(frame: frame)

        autoresizingMask = [.width, .height]
        glass.sizingOptions = []
        glass.safeAreaRegions = []
        for layerView in [glass as NSView, web] {
            layerView.frame = bounds
            layerView.autoresizingMask = [.width, .height]
            layerView.wantsLayer = true
            layerView.layer?.isOpaque = false
            layerView.layer?.backgroundColor = NSColor.clear.cgColor
            addSubview(layerView)
        }

        web.underPageBackgroundColor = .clear
        // WebKit for macOS can still paint its default white canvas beneath
        // transparent HTML. This existing WebKit setting suppresses the canvas.
        if web.responds(to: NSSelectorFromString("_setDrawsBackground:")) ||
            web.responds(to: NSSelectorFromString("setDrawsBackground:")) {
            web.setValue(false, forKey: "drawsBackground")
        }
        web.navigationDelegate = self
        web.configuration.userContentController.add(self, name: "floatingGlass")
        web.loadFileURL(page, allowingReadAccessTo: page.deletingLastPathComponent())
    }

    required init?(coder: NSCoder) { fatalError("FloatingScene is constructed from a local page") }

    func detach() {
        frameMetrics.finish(displayHz: window?.screen?.maximumFramesPerSecond ?? displayHz)
        web.configuration.userContentController.removeScriptMessageHandler(forName: "floatingGlass")
        web.navigationDelegate = nil
        web.stopLoading()
        removeFromSuperview()
    }

    func webView(_ webView: WKWebView, didFailProvisionalNavigation navigation: WKNavigation!,
                 withError error: Error) { status = -1 }
    func webView(_ webView: WKWebView, didFail navigation: WKNavigation!,
                 withError error: Error) { status = -1 }
    func webViewWebContentProcessDidTerminate(_ webView: WKWebView) { status = -1 }

    func userContentController(_ userContentController: WKUserContentController,
                               didReceive message: WKScriptMessage) {
        let arrivalSeconds = CACurrentMediaTime()
        guard message.frameInfo.isMainFrame,
              let frame = message.body as? [String: Any],
              let width = frame["width"] as? Double, width > 0,
              let height = frame["height"] as? Double, height > 0,
              let time = frame["time"] as? Double, time.isFinite,
              let timestamp = frame["timestamp"] as? Double, timestamp.isFinite,
              let poses = frame["poses"] as? [Double] else { return }
        if let glyphs = frame["glyphs"] as? [[String: Any]] {
            model.setOutlines(glyphs.compactMap(readStudioHandwritingGlyph))
        }
        guard model.submit(poses, sx: bounds.width / width, sy: bounds.height / height) else {
            status = -1
            return
        }
        if displayHz == 0 { displayHz = window?.screen?.maximumFramesPerSecond ?? 0 }
        frameMetrics.record(pageSeconds: timestamp, arrivalSeconds: arrivalSeconds)
        seconds = time
        status = 2
        if let window {
            let screenRect = window.convertToScreen(convert(bounds, to: nil))
            let hover = screenRect.contains(NSEvent.mouseLocation)
            if hover != lastHover {
                lastHover = hover
                web.evaluateJavaScript("document.documentElement.classList.toggle('desktop-hover', \(hover))",
                                       completionHandler: nil)
            }
        }
    }
}

private var floatingKey: UInt8 = 0

@_cdecl("CGSInstallFloatingScene")
public func CGSInstallFloatingScene(_ handle: UnsafeMutableRawPointer?,
                                    _ pagePath: UnsafePointer<CChar>?) -> Int32 {
    guard Thread.isMainThread, let handle, let pagePath else { return 0 }
    guard #available(macOS 26.0, *) else { return 0 }
    return MainActor.assumeIsolated {
        guard let host = Unmanaged<AnyObject>.fromOpaque(handle).takeUnretainedValue() as? NSView,
              let window = host.window, !host.bounds.isEmpty else { return 0 }
        let page = URL(fileURLWithPath: String(cString: pagePath))
        guard FileManager.default.fileExists(atPath: page.path) else { return 0 }
        CGSRemoveFloatingGlass(handle)
        window.hasShadow = false
        window.invalidateShadow()
        window.isOpaque = false
        window.backgroundColor = .clear
        let scene = FloatingScene(frame: host.bounds, page: page)
        host.addSubview(scene)
        objc_setAssociatedObject(host, &floatingKey, scene, .OBJC_ASSOCIATION_RETAIN_NONATOMIC)
        return 2
    }
}

@available(macOS 26.0, *)
@MainActor private func sceneFor(_ handle: UnsafeMutableRawPointer) -> FloatingScene? {
    let host = Unmanaged<AnyObject>.fromOpaque(handle).takeUnretainedValue()
    return objc_getAssociatedObject(host, &floatingKey) as? FloatingScene
}

@_cdecl("CGSFloatingSceneState")
public func CGSFloatingSceneState(_ handle: UnsafeMutableRawPointer?) -> Int32 {
    guard Thread.isMainThread, let handle else { return 0 }
    guard #available(macOS 26.0, *) else { return 0 }
    return MainActor.assumeIsolated { sceneFor(handle)?.status ?? 0 }
}

@_cdecl("CGSFloatingSceneTime")
public func CGSFloatingSceneTime(_ handle: UnsafeMutableRawPointer?) -> Double {
    guard Thread.isMainThread, let handle else { return -1 }
    guard #available(macOS 26.0, *) else { return -1 }
    return MainActor.assumeIsolated { sceneFor(handle)?.seconds ?? -1 }
}

@_cdecl("CGSRemoveFloatingGlass")
public func CGSRemoveFloatingGlass(_ handle: UnsafeMutableRawPointer?) {
    guard Thread.isMainThread, let handle else { return }
    guard #available(macOS 26.0, *) else { return }
    MainActor.assumeIsolated {
        let host = Unmanaged<AnyObject>.fromOpaque(handle).takeUnretainedValue()
        sceneFor(handle)?.detach()
        objc_setAssociatedObject(host, &floatingKey, nil, .OBJC_ASSOCIATION_RETAIN_NONATOMIC)
    }
}
