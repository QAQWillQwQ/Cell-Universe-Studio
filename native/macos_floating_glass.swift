// WebKit runs the original title animation. Only the animated letter interiors
// use system glass. Both layers use the same glyph bounds in CSS pixels.
import AppKit
import SwiftUI
import WebKit
import ObjectiveC

// The bundled authoring tool emits absolute SVG M/L/C/Z commands. The very
// same paths (including counters and disconnected dots) are painted by CSS.
private func readGlyph(_ record: [String: Any]) -> CGPath? {
    guard let d = record["d"] as? String, let box = record["bounds"] as? [Double],
          box.count == 4, box[2] > 0, box[3] > 0 else { return nil }
    let scanner = Scanner(string: d)
    scanner.locale = Locale(identifier: "en_US_POSIX")
    scanner.charactersToBeSkipped = CharacterSet.whitespacesAndNewlines.union(CharacterSet(charactersIn: ","))
    var path = Path()
    func point() -> CGPoint? {
        guard let x = scanner.scanDouble(), let y = scanner.scanDouble(),
              x.isFinite, y.isFinite else { return nil }
        return CGPoint(x: x, y: y)
    }
    while !scanner.isAtEnd {
        switch scanner.scanCharacter() {
        case "M":
            guard let p = point() else { return nil }
            path.move(to: p)
        case "L":
            guard let p = point() else { return nil }
            path.addLine(to: p)
        case "Q":
            guard let c = point(), let p = point() else { return nil }
            path.addQuadCurve(to: p, control: c)
        case "C":
            guard let c1 = point(), let c2 = point(), let p = point() else { return nil }
            path.addCurve(to: p, control1: c1, control2: c2)
        case "Z":
            path.closeSubpath()
        default:
            return nil
        }
    }
    let local = CGAffineTransform(a: 1 / box[2], b: 0, c: 0, d: 1 / box[3],
                                  tx: -box[0] / box[2] - 0.5, ty: -box[1] / box[3] - 0.5)
    return path.normalized(eoFill: true).applying(local).cgPath
}

private struct MovingGlyph: Identifiable {
    let id: Int
    let outline: CGPath
    let transform: CGAffineTransform
    let opacity: Double
}

private final class FloatingModel: ObservableObject {
    @Published var letters: [MovingGlyph] = []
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
                // Transform the *shape* in desktop coordinates before applying
                // glass. Moving a rasterized, previously refracted layer would
                // drag yesterday's background along with the letter.
                let path = Path(letter.outline).applying(letter.transform)
                let box = path.boundingRect
                Color.clear
                    .frame(width: box.width, height: box.height)
                    .glassEffect(.clear.tint(.cyan.opacity(0.10)),
                                 in: GlassOutline(path: path.offsetBy(dx: -box.minX, dy: -box.minY)))
                    .opacity(letter.opacity)
                    .position(x: box.midX, y: box.midY)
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
    private var outlines: [CGPath] = []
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
        guard message.frameInfo.isMainFrame,
              let frame = message.body as? [String: Any],
              let width = frame["width"] as? Double, width > 0,
              let height = frame["height"] as? Double, height > 0,
              let time = frame["time"] as? Double, time.isFinite,
              let letters = frame["letters"] as? [[String: Any]], !letters.isEmpty else { return }
        if let glyphs = frame["glyphs"] as? [[String: Any]] {
            outlines = glyphs.compactMap(readGlyph)
        }
        guard outlines.count == letters.count else {
            status = -1
            return
        }
        let sx = bounds.width / width, sy = bounds.height / height
        var result: [MovingGlyph] = []
        result.reserveCapacity(letters.count)
        for (i, item) in letters.enumerated() {
            guard let w = item["inkWidth"] as? Double, let h = item["inkHeight"] as? Double,
                  let x = item["x"] as? Double, let y = item["y"] as? Double,
                  let a = item["a"] as? Double, let b = item["b"] as? Double,
                  let c = item["c"] as? Double, let d = item["d"] as? Double,
                  let opacity = item["opacity"] as? Double else { return }
            let m = CGAffineTransform(a: a * w * sx, b: b * w * sy,
                                      c: c * h * sx, d: d * h * sy, tx: x * sx, ty: y * sy)
            // CSS blurs the moving outlines. Soften the lens at those same
            // instants without applying an image filter that flattens it.
            let blur = max(0, item["blur"] as? Double ?? 0)
            let glassOpacity = opacity / (1 + blur / 6)
            result.append(MovingGlyph(id: i, outline: outlines[i], transform: m, opacity: glassOpacity))
        }
        model.letters = result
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
