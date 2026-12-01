import AppKit
import SwiftUI
import QuartzCore
import ObjectiveC

private struct HomeDestination: Decodable {
    let name: String
    let symbol: String
    let accent: String

    var color: Color {
        let rgb = UInt32(accent.dropFirst(), radix: 16) ?? 0x38d6be
        return Color(red: Double(rgb >> 16) / 255, green: Double((rgb >> 8) & 255) / 255,
                     blue: Double(rgb & 255) / 255)
    }
}

private struct HomeInk: Shape {
    let outline: Path      // normalized in the unit square
    func path(in rect: CGRect) -> Path {
        outline.applying(CGAffineTransform(a: rect.width, b: 0, c: 0, d: rect.height,
                                           tx: rect.minX, ty: rect.minY))
    }
}

private struct HomeGlyph {
    let shape: HomeInk
    let inkBounds: CGRect
}

private struct HomeWordmark {
    let heading: HomeInk
    let headingBounds: CGRect
    let studio: [HomeGlyph]
    let studioBounds: CGRect

    init?(asset: URL) {
        // The existing startup asset is a JS assignment to a plain JSON object.
        guard let text = try? String(contentsOf: asset, encoding: .utf8),
              let start = text.range(of: "window.floatingGlyphs = "),
              let end = text.range(of: "}", options: .backwards),
              let data = text[start.upperBound..<end.upperBound].data(using: .utf8),
              let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let records = json["letters"] as? [[String: Any]],
              records.compactMap({ $0["char"] as? String }).joined() == "CellUniverseStudio"
        else { return nil }

        var wholeHeading = Path(), headingRect = CGRect.null, studioRect = CGRect.null
        var glyphs: [HomeGlyph] = []
        for (index, record) in records.enumerated() {
            guard let bounds = record["bounds"] as? [Double], bounds.count == 4,
                  let centered = readStudioHandwritingGlyph(record) else { return nil }
            let wordSpace: CGFloat = (4..<12).contains(index) ? 65 : 0
            let rect = CGRect(x: bounds[0] + wordSpace, y: bounds[1], width: bounds[2], height: bounds[3])
            let unit = Path(centered).offsetBy(dx: 0.5, dy: 0.5)
            let shape = HomeInk(outline: unit)
            if index < 12 {
                wholeHeading.addPath(shape.path(in: rect))
                headingRect = headingRect.union(rect)
            } else {
                studioRect = studioRect.union(rect)
                glyphs.append(HomeGlyph(shape: shape, inkBounds: rect))
            }
        }
        guard !headingRect.isEmpty, !studioRect.isEmpty else { return nil }
        let transform = CGAffineTransform(a: 1/headingRect.width, b: 0, c: 0, d: 1/headingRect.height,
                                         tx: -headingRect.minX/headingRect.width, ty: -headingRect.minY/headingRect.height)
        heading = HomeInk(outline: wholeHeading.applying(transform))
        headingBounds = headingRect
        studio = glyphs
        studioBounds = studioRect
    }
}

@MainActor private final class HomeInteraction: ObservableObject {
    @Published var violet = true
    private(set) var pointer: CGPoint?
    @Published var pressed: Int?
    @Published var keyboard: Int?
    @Published private(set) var animating = false
    let pages: [HomeDestination]
    let ink: HomeWordmark
    let open: (Int) -> Void
    private var start = 0.0, target = 0.0, startTime = 0.0
    private var completion: DispatchWorkItem?

    init(pages: [HomeDestination], ink: HomeWordmark, open: @escaping (Int) -> Void) {
        self.pages = pages
        self.ink = ink
        self.open = open
    }

    var progress: Double {
        guard animating else { return target }
        let travel = min(abs(target-start), max(0, CACurrentMediaTime()-startTime) / HomeCardLayout.duration)
        return start + (target >= start ? travel : -travel)
    }

    func reveal(_ expanded: Bool) {
        let next = expanded ? 1.0 : 0.0
        guard target != next else { return }
        start = progress
        target = next
        startTime = CACurrentMediaTime()
        completion?.cancel()
        if NSWorkspace.shared.accessibilityDisplayShouldReduceMotion {
            animating = false
            return
        }
        animating = true
        let done = DispatchWorkItem { [weak self] in self?.animating = false }
        completion = done
        DispatchQueue.main.asyncAfter(deadline: .now() + abs(target-start)*HomeCardLayout.duration, execute: done)
    }

    func movePointer(_ point: CGPoint?, layout: HomeCardLayout) {
        let previous = pointer.flatMap { layout.page(at: $0) }
        let next = point.flatMap { layout.page(at: $0) }
        // The timeline already reevaluates the pointer while plates move. A settled
        // plate only needs a repaint when the highlight enters or leaves it.
        if previous != next { objectWillChange.send() }
        pointer = point
        reveal(point != nil || keyboard != nil)
    }

    func focus(_ index: Int) {
        keyboard = pages.indices.contains(index) ? index : nil
        reveal(keyboard != nil || pointer != nil)
    }
}

@available(macOS 26.0, *)
private struct HomeLens: View {
    let ink: HomeInk
    var body: some View {
        ink.fill(Color(red: 0.14, green: 0.49, blue: 0.57).opacity(0.19))
            .glassEffect(.clear.tint(.white.opacity(0.19)), in: ink)
            .overlay { ink.stroke(.white.opacity(0.84), lineWidth: 0.6) }
            .shadow(color: Color(red: 0.06, green: 0.26, blue: 0.33).opacity(0.46), radius: 2, y: 1)
    }
}

@available(macOS 26.0, *)
private struct HomePlate: View {
    let page: HomeDestination
    let boardSize: CGFloat
    let width: CGFloat
    let height: CGFloat
    let highlighted: Bool
    let pressed: Bool
    let focused: Bool
    let activate: () -> Void

    var body: some View {
        let shape = HomePlateShape()
        let inset = boardSize*0.026
        let icon = min(26, max(12, boardSize*0.041))
        let color = page.color
        ZStack(alignment: .topLeading) {
            shape.fill(.white.opacity(0.23))
            shape.fill(RadialGradient(colors: [color.opacity(0.45), color, color.mix(with: .indigo, by: 0.44)],
                                      center: .bottomLeading, startRadius: 0, endRadius: width * 1.12))
                .opacity(highlighted ? 1 : 0)
                .animation(.easeInOut(duration: 0.35), value: highlighted)
            Color.clear.glassEffect(.clear.tint(.white.opacity(0.13)), in: shape)
            shape.stroke(.white.opacity(pressed ? 1 : 0.83), lineWidth: pressed ? 2.8 : 1.25)
            if focused {
                shape.stroke(Color(red: 0.07, green: 0.20, blue: 0.30),
                             style: StrokeStyle(lineWidth: 2.2, dash: [4, 2]))
            }
            HStack(alignment: .center, spacing: 3) {
                Text(page.name)
                    .font(.system(size: min(17, max(10, boardSize * 0.026)), weight: .semibold))
                    .foregroundStyle(Color(red: 0.06, green: 0.19, blue: 0.28))
                    .lineLimit(2).minimumScaleFactor(0.73)
                Spacer(minLength: 0)
                Image(systemName: page.symbol)
                    .font(.system(size: icon, weight: .semibold))
                    .foregroundStyle(.white)
                    .shadow(color: highlighted ? .white : color.opacity(0.8), radius: highlighted ? 4 : 1)
            }
            .padding([.horizontal, .top], inset)
            .scaleEffect(pressed ? 0.97 : 1, anchor: .topTrailing)
        }
        .frame(width: width, height: height)
        .shadow(color: Color(red: 0.07, green: 0.20, blue: 0.30).opacity(0.15), radius: 7, x: -3, y: 4)
        .contentShape(shape)
        .accessibilityElement(children: .ignore)
        .accessibilityLabel(Text(page.name))
        .accessibilityAddTraits(.isButton)
        .accessibilityAction { activate() }
    }
}

private struct HomeAurora: View {
    let size: CGSize
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    var body: some View {
        TimelineView(.animation(minimumInterval: 1.0/30, paused: reduceMotion)) { tick in
            let phase = reduceMotion ? 0 : tick.date.timeIntervalSinceReferenceDate * 2 * Double.pi / 24
            RadialGradient(colors: [
                Color(red: 0.49, green: 0.88, blue: 0.32),
                Color(red: 0.12, green: 0.58, blue: 0.32),
                Color(red: 0.15, green: 0.31, blue: 0.26),
                Color(red: 0.25, green: 0.09, blue: 0.40),
                Color(red: 0.12, green: 0.04, blue: 0.23)
            ], center: UnitPoint(x: 0.76 + 0.19*cos(phase), y: 0.57 + 0.29*sin(phase)),
               startRadius: 0, endRadius: hypot(size.width, size.height)*0.74)
        }
    }
}

@available(macOS 26.0, *)
private struct LayeredHome: View {
    @ObservedObject var input: HomeInteraction

    @ViewBuilder func wordmark(size: CGSize, phase: CGFloat) -> some View {
        let side = min(size.width, size.height)
        let art = input.ink
        let titleWidth = side * (0.74 - 0.27*phase)
        let headingHeight = titleWidth * art.headingBounds.height / art.headingBounds.width
        HomeLens(ink: art.heading)
            .frame(width: titleWidth, height: headingHeight)
            .position(x: size.width/2, y: size.height*(0.43 - 0.345*phase))
        let scale = side * 0.43 / art.studioBounds.width
        ForEach(art.studio.indices, id: \.self) { index in
            let glyph = art.studio[index]
            let box = glyph.inkBounds
            let x = size.width/2 + (box.midX-art.studioBounds.midX)*scale
            let y = size.height*0.62 + (box.midY-art.studioBounds.midY)*scale
            let finalScale = min(side*0.078/box.width, side*0.068/box.height)
            let s = scale + (finalScale-scale)*phase
            HomeLens(ink: glyph.shape)
                .frame(width: box.width*s, height: box.height*s)
                .position(x: x + (size.width*0.923-x)*phase,
                          y: y + (size.height*(0.531 + 0.075*CGFloat(index))-y)*phase)
        }
    }

    var body: some View {
        GeometryReader { proxy in
            TimelineView(.animation(paused: !input.animating)) { _ in
                let layout = HomeCardLayout(size: proxy.size, progress: input.progress)
                let side = min(layout.board.width, layout.board.height)
                let hovered = input.pointer.flatMap { layout.page(at: $0) }
                ZStack(alignment: .topLeading) {
                    if input.violet {
                        HomeAurora(size: layout.board.size)
                    } else {
                    RadialGradient(stops: [
                        .init(color: Color(red: 1, green: 0.54, blue: 0.80), location: 0),
                        .init(color: Color(red: 0.61, green: 0.72, blue: 0.93), location: 0.30),
                        .init(color: Color(red: 0.00, green: 1, blue: 0.93), location: 0.60),
                        .init(color: Color(red: 0.38, green: 0.76, blue: 1), location: 1)
                    ], center: UnitPoint(x: 1, y: 1.07), startRadius: 0, endRadius: hypot(layout.board.width, layout.board.height*1.07))
                    }
                    ForEach(input.pages.indices, id: \.self) { i in
                        let plate = layout.plate(i)
                        HomePlate(page: input.pages[i], boardSize: side, width: plate.width, height: plate.height,
                                  highlighted: i == hovered || (hovered == nil && i == input.keyboard),
                                  pressed: i == input.pressed && i == hovered, focused: i == input.keyboard,
                                  activate: { input.open(i) })
                            .position(x: plate.midX-layout.board.minX, y: plate.midY-layout.board.minY)
                    }
                    wordmark(size: layout.board.size, phase: layout.titleProgress)
                        .accessibilityHidden(true)
                }
                .frame(width: layout.board.width, height: layout.board.height)
                .clipped()
                .position(x: layout.board.midX, y: layout.board.midY)
            }
        }
    }
}

@available(macOS 26.0, *)
@MainActor private final class HomeHosting: NSHostingView<LayeredHome> {
    let input: HomeInteraction
    private var tracking: NSTrackingArea?
    override var isOpaque: Bool { false }
    override var acceptsFirstResponder: Bool { true }
    private var layoutNow: HomeCardLayout { HomeCardLayout(size: bounds.size, progress: input.progress) }

    init(frame: CGRect, input: HomeInteraction) {
        self.input = input
        super.init(rootView: LayeredHome(input: input))
        self.frame = frame
        sizingOptions = []
        safeAreaRegions = []
        autoresizingMask = [.width, .height]
        wantsLayer = true
        layer?.isOpaque = false
        layer?.backgroundColor = NSColor.clear.cgColor
    }

    required init(rootView: LayeredHome) { fatalError("Use frame and input") }
    @MainActor required dynamic init?(coder: NSCoder) { fatalError("Home is created in code") }

    override func updateTrackingAreas() {
        super.updateTrackingAreas()
        if let tracking { removeTrackingArea(tracking) }
        let area = NSTrackingArea(rect: .zero, options: [.activeInKeyWindow, .inVisibleRect, .mouseEnteredAndExited, .mouseMoved], owner: self)
        tracking = area
        addTrackingArea(area)
    }

    override func hitTest(_ point: NSPoint) -> NSView? {
        super.hitTest(point) == nil ? nil : self
    }

    private func position(_ event: NSEvent) -> CGPoint {
        let p = convert(event.locationInWindow, from: nil)
        return CGPoint(x: p.x - bounds.minX, y: isFlipped ? p.y - bounds.minY : bounds.maxY - p.y)
    }

    private func moved(_ event: NSEvent) {
        let p = position(event)
        let layout = layoutNow
        input.movePointer(layout.onCard(p) ? p : nil, layout: layout)
        let index = input.pointer.flatMap { layout.page(at: $0) }
        let help = index.map { input.pages[$0].name }
        if toolTip != help { toolTip = help }
        (index == nil ? NSCursor.arrow : NSCursor.pointingHand).set()
    }

    override func mouseEntered(with event: NSEvent) { moved(event) }
    override func mouseMoved(with event: NSEvent) { moved(event) }
    override func mouseDragged(with event: NSEvent) { moved(event) }
    override func mouseExited(with event: NSEvent) {
        input.movePointer(nil, layout: layoutNow)
        toolTip = nil
        NSCursor.arrow.set()
    }

    override func mouseDown(with event: NSEvent) {
        moved(event)
        input.pressed = layoutNow.page(at: position(event))
    }

    override func mouseUp(with event: NSEvent) {
        let down = input.pressed
        input.pressed = nil
        if let down, down == layoutNow.page(at: position(event)) { input.open(down) }
    }

    override func becomeFirstResponder() -> Bool {
        let ok = super.becomeFirstResponder()
        if ok { input.focus(input.keyboard ?? 0) }
        return ok
    }

    override func resignFirstResponder() -> Bool {
        let ok = super.resignFirstResponder()
        if ok { input.focus(-1) }
        return ok
    }

    override func keyDown(with event: NSEvent) {
        let count = input.pages.count
        let current = input.keyboard ?? input.pointer.flatMap { layoutNow.page(at: $0) } ?? 0
        let forward: Bool
        switch event.keyCode {
        case 36, 49, 76: input.open(current); return
        case 53: input.focus(-1); return
        case 123, 126: forward = false
        case 124, 125: forward = true
        case 48:
            forward = !event.modifierFlags.contains(.shift)
            if (forward && current == count-1) || (!forward && current == 0) {
                super.keyDown(with: event)
                return
            }
        default: super.keyDown(with: event); return
        }
        input.focus((current + (forward ? 1 : -1) + count) % count)
    }
}

private var homeKey: UInt8 = 0
public typealias HomeOpenCallback = @convention(c) (Int32) -> Void

@_cdecl("CGSInstallHomeGlass")
public func CGSInstallHomeGlass(_ handle: UnsafeMutableRawPointer?, _ pagesJSON: UnsafePointer<CChar>?,
                                _ glyphFile: UnsafePointer<CChar>?, _ open: HomeOpenCallback?) -> Int32 {
    guard Thread.isMainThread, let handle, let pagesJSON, let glyphFile, let open else { return 0 }
    guard #available(macOS 26.0, *) else { return 0 }
    return MainActor.assumeIsolated {
        guard let host = Unmanaged<AnyObject>.fromOpaque(handle).takeUnretainedValue() as? NSView,
              host.window != nil, !host.bounds.isEmpty,
              let pages = try? JSONDecoder().decode([HomeDestination].self, from: Data(String(cString: pagesJSON).utf8)),
              pages.count == HomeCardLayout.plateFractions.count,
              let ink = homeInk(at: URL(fileURLWithPath: String(cString: glyphFile))) else { return 0 }
        CGSRemoveHomeGlass(handle)
        let input = HomeInteraction(pages: pages, ink: ink, open: { open(Int32($0)) })
        let child = HomeHosting(frame: host.bounds, input: input)
        host.addSubview(child)
        objc_setAssociatedObject(host, &homeKey, child, .OBJC_ASSOCIATION_RETAIN_NONATOMIC)
        return 2
    }
}

@MainActor private var cachedHomeInk: (URL, HomeWordmark)?
@MainActor private func homeInk(at url: URL) -> HomeWordmark? {
    if let cachedHomeInk, cachedHomeInk.0 == url { return cachedHomeInk.1 }
    guard let ink = HomeWordmark(asset: url) else { return nil }
    cachedHomeInk = (url, ink)
    return ink
}

@_cdecl("CGSHomeFocus")
public func CGSHomeFocus(_ handle: UnsafeMutableRawPointer?, _ index: Int32) {
    guard Thread.isMainThread, let handle else { return }
    guard #available(macOS 26.0, *) else { return }
    MainActor.assumeIsolated {
        let host = Unmanaged<AnyObject>.fromOpaque(handle).takeUnretainedValue()
        (objc_getAssociatedObject(host, &homeKey) as? HomeHosting)?.input.focus(Int(index))
    }
}

@_cdecl("CGSHomeFocusIndex")
public func CGSHomeFocusIndex(_ handle: UnsafeMutableRawPointer?) -> Int32 {
    guard Thread.isMainThread, let handle else { return -1 }
    guard #available(macOS 26.0, *) else { return -1 }
    return MainActor.assumeIsolated {
        let host = Unmanaged<AnyObject>.fromOpaque(handle).takeUnretainedValue()
        let home = objc_getAssociatedObject(host, &homeKey) as? HomeHosting
        return Int32(home?.input.keyboard ?? -1)
    }
}

@_cdecl("CGSRemoveHomeGlass")
public func CGSRemoveHomeGlass(_ handle: UnsafeMutableRawPointer?) {
    guard Thread.isMainThread, let handle else { return }
    guard #available(macOS 26.0, *) else { return }
    MainActor.assumeIsolated {
        let host = Unmanaged<AnyObject>.fromOpaque(handle).takeUnretainedValue()
        (objc_getAssociatedObject(host, &homeKey) as? HomeHosting)?.removeFromSuperview()
        objc_setAssociatedObject(host, &homeKey, nil, .OBJC_ASSOCIATION_RETAIN_NONATOMIC)
    }
}
@_cdecl("CGSHomePalette")
public func CGSHomePalette(_ handle: UnsafeMutableRawPointer?, _ violet: Int32) {
    guard Thread.isMainThread, let handle else { return }
    guard #available(macOS 26.0, *) else { return }
    MainActor.assumeIsolated {
        let host = Unmanaged<AnyObject>.fromOpaque(handle).takeUnretainedValue()
        (objc_getAssociatedObject(host, &homeKey) as? HomeHosting)?.input.violet = violet != 0
    }
}
