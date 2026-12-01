// Retained outlines share geometry with the Qt highlights. Every glyph has its
// own glass material and moves independently over the live desktop.
import AppKit
import SwiftUI
import ObjectiveC

private struct LetterOutline: Shape {
    let outline: Path
    let width: Double
    let height: Double

    func path(in rect: CGRect) -> Path {
        outline.applying(CGAffineTransform(scaleX: rect.width / width,
                                           y: rect.height / height))
    }
}

private struct FloatingLetter {
    let shape: LetterOutline

    init?(commands: [[Double]]) {
        var path = Path()
        for coords in commands {
            switch coords.count {
            case 3 where coords[0] == 0:
                path.move(to: CGPoint(x: coords[1], y: coords[2]))
            case 3 where coords[0] == 1:
                path.addLine(to: CGPoint(x: coords[1], y: coords[2]))
            case 7 where coords[0] == 2:
                path.addCurve(to: CGPoint(x: coords[5], y: coords[6]),
                              control1: CGPoint(x: coords[1], y: coords[2]),
                              control2: CGPoint(x: coords[3], y: coords[4]))
            default: return nil
            }
        }
        let bounds = path.boundingRect
        guard bounds.width > 0, bounds.height > 0 else { return nil }
        shape = LetterOutline(outline: path.offsetBy(dx: -bounds.minX, dy: -bounds.minY),
                              width: bounds.width, height: bounds.height)
    }
}

private struct LetterPose {
    var x = 0.0, y = 0.0, angle = 0.0, scale = 1.0, opacity = 0.0
}

private final class FloatingWordmark: ObservableObject {
    let letters: [FloatingLetter]
    @Published var poses: [LetterPose]
    init(_ letters: [FloatingLetter]) {
        self.letters = letters
        poses = Array(repeating: LetterPose(), count: letters.count)
    }
}

@available(macOS 26.0, *)
private struct FloatingGlassContent: View {
    @ObservedObject var wordmark: FloatingWordmark
    var body: some View {
        GeometryReader { box in
            let s = min(box.size.width / 1000, box.size.height / 510)
            ZStack(alignment: .topLeading) {
                ForEach(wordmark.letters.indices, id: \.self) { index in
                    let shape = wordmark.letters[index].shape
                    let pose = wordmark.poses[index]
                    Color.clear
                        .frame(width: shape.width * s, height: shape.height * s)
                        .glassEffect(.clear.tint(.cyan.opacity(0.20)), in: shape)
                        .scaleEffect(pose.scale)
                        .rotationEffect(.degrees(pose.angle))
                        .opacity(pose.opacity)
                        .position(x: (box.size.width - 1000 * s) / 2 + pose.x * s,
                                  y: (box.size.height - 510 * s) / 2 + pose.y * s)
                }
            }
            .frame(width: box.size.width, height: box.size.height, alignment: .topLeading)
        }
        .allowsHitTesting(false)
    }
}

@available(macOS 26.0, *)
private final class FloatingHostingView: NSHostingView<FloatingGlassContent> {
    override var isOpaque: Bool { false }
    override func hitTest(_ point: NSPoint) -> NSView? { nil }
}

private var floatingKey: UInt8 = 0

@_cdecl("CGSInstallFloatingGlass")
public func CGSInstallFloatingGlass(_ handle: UnsafeMutableRawPointer?,
                                    _ json: UnsafePointer<CChar>?) -> Int32 {
    guard Thread.isMainThread, let handle, let json else { return 0 }
    guard #available(macOS 26.0, *) else { return 0 }
    return MainActor.assumeIsolated {
        guard let host = Unmanaged<AnyObject>.fromOpaque(handle).takeUnretainedValue() as? NSView,
              let parent = host.superview, host.window != nil, !host.bounds.isEmpty,
              let outlines = try? JSONDecoder().decode([[[Double]]].self,
                                                        from: Data(String(cString: json).utf8))
        else { return 0 }
        let letters = outlines.compactMap { FloatingLetter(commands: $0) }
        guard !letters.isEmpty, letters.count == outlines.count else { return 0 }
        CGSRemoveFloatingGlass(handle)
        let hosting = FloatingHostingView(rootView: FloatingGlassContent(wordmark: FloatingWordmark(letters)))
        hosting.sizingOptions = []
        hosting.safeAreaRegions = []
        hosting.frame = host.frame
        hosting.autoresizingMask = [.width, .height]
        hosting.wantsLayer = true
        hosting.layer?.backgroundColor = NSColor.clear.cgColor
        hosting.layer?.isOpaque = false
        host.window?.isOpaque = false
        host.window?.backgroundColor = .clear
        parent.addSubview(hosting, positioned: .below, relativeTo: host)
        objc_setAssociatedObject(host, &floatingKey, hosting, .OBJC_ASSOCIATION_RETAIN_NONATOMIC)
        return hosting.window === host.window ? 2 : 0
    }
}

@_cdecl("CGSUpdateFloatingGlass")
public func CGSUpdateFloatingGlass(_ handle: UnsafeMutableRawPointer?,
                                    _ data: UnsafePointer<Double>?, _ count: Int32) {
    guard Thread.isMainThread, let handle, let data else { return }
    guard #available(macOS 26.0, *) else { return }
    MainActor.assumeIsolated {
        let host = Unmanaged<AnyObject>.fromOpaque(handle).takeUnretainedValue()
        guard let view = objc_getAssociatedObject(host, &floatingKey) as? FloatingHostingView else { return }
        let model = view.rootView.wordmark
        guard model.letters.count == Int(count) else { return }
        model.poses = (0..<Int(count)).map { index in
            let p = data.advanced(by: index * 5)
            return LetterPose(x: p[0], y: p[1], angle: p[2], scale: p[3], opacity: p[4])
        }
    }
}

@_cdecl("CGSRemoveFloatingGlass")
public func CGSRemoveFloatingGlass(_ handle: UnsafeMutableRawPointer?) {
    guard Thread.isMainThread, let handle else { return }
    MainActor.assumeIsolated {
        let host = Unmanaged<AnyObject>.fromOpaque(handle).takeUnretainedValue()
        (objc_getAssociatedObject(host, &floatingKey) as? NSView)?.removeFromSuperview()
        objc_setAssociatedObject(host, &floatingKey, nil, .OBJC_ASSOCIATION_RETAIN_NONATOMIC)
    }
}
