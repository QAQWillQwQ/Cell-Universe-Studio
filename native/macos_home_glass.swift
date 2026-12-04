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

// The views animate stable transforms. Picking follows the same clock and cubic
// as the compositor, including when the pointer reverses an unfinished reveal.
private struct HomeSlide: Equatable {
    let start: Double
    let target: Double
    let time: Double

    var progress: Double {
        let distance = min(abs(target-start), max(0, CACurrentMediaTime()-time) / HomeCardLayout.duration)
        return start + (target >= start ? distance : -distance)
    }

    func animation(delay: Double, span: Double) -> Animation? {
        let t = start * HomeCardLayout.duration
        let a = min(1, max(0, (t-delay)/span))
        let b = min(1, max(0, (target*HomeCardLayout.duration-delay)/span))
        guard a != b else { return nil }
        let wait = max(0, b > a ? delay-t : t-(delay+span))
        // Restrict the original smoothstep cubic to the remaining interval.
        let middle = (a+b)*0.5
        let da = a*(1-a), db = b*(1-b)
        let sum = da + 4*middle*(1-middle) + db
        let y1 = 2*da/sum, y2 = 1-2*db/sum
        return .timingCurve(1/3, y1, 2/3, y2, duration: abs(b-a)*span).delay(wait)
    }
}

private enum HomeTheme: Int32 {
    case original, violet, aurora, cellGIF
}

@MainActor private final class HomeInteraction: ObservableObject {
    @Published var theme = HomeTheme.aurora
    @Published var windowVisible = true
    let cellGIF: URL
    @Published var navigationInset: CGFloat = 0
    private(set) var pointer: CGPoint?
    @Published private(set) var hovered: Int?
    @Published var pressed: Int?
    @Published var keyboard: Int?
    @Published private(set) var slide = HomeSlide(start: 0, target: 0, time: 0)
    let pages: [HomeDestination]
    let ink: HomeWordmark
    let open: (Int) -> Void
    var viewport = CGSize.zero
    private var hoverTimer: Timer?
    private var outlineSize: CGSize?
    private var outlines: [Path] = []

    init(pages: [HomeDestination], ink: HomeWordmark, cellGIF: URL, open: @escaping (Int) -> Void) {
        self.cellGIF = cellGIF
        self.pages = pages
        self.ink = ink
        self.open = open
    }

    var layout: HomeCardLayout {
        HomeCardLayout(size: viewport, progress: slide.progress, navigationInset: navigationInset)
    }

    func reveal(_ expanded: Bool) {
        let next = expanded ? 1.0 : 0.0
        guard slide.target != next else { return }
        let start = NSWorkspace.shared.accessibilityDisplayShouldReduceMotion ? next : slide.progress
        slide = HomeSlide(start: start, target: next, time: CACurrentMediaTime())
    }

    func page(at point: CGPoint) -> Int? {
        let current = layout
        if outlineSize != current.board.size {
            outlines = current.plateOutlines()
            outlineSize = current.board.size
        }
        return current.page(at: point, outlines: outlines)
    }

    func syncHover() {
        let index = pointer.flatMap(page(at:))
        if index != hovered { hovered = index }
        if pointer == nil || slide.progress == slide.target {
            hoverTimer?.invalidate()
            hoverTimer = nil
        } else if hoverTimer == nil {
            // A moving plate may cross a stationary mouse. Updating the index
            // only at a boundary leaves the glass animations on their own clock.
            let timer = Timer(timeInterval: 1/60, repeats: true) { [weak self] timer in
                MainActor.assumeIsolated {
                    guard let self else { timer.invalidate(); return }
                    self.syncHover()
                }
            }
            RunLoop.main.add(timer, forMode: .common)
            hoverTimer = timer
        }
    }

    func movePointer(_ point: CGPoint?) {
        pointer = point
        reveal(point != nil || keyboard != nil)
        syncHover()
    }

    func focus(_ index: Int) {
        let next = pages.indices.contains(index) ? index : nil
        if keyboard != next { keyboard = next }
        reveal(keyboard != nil || pointer != nil)
    }
}

@available(macOS 26.0, *)
private struct HomeLens: View {
    let ink: HomeInk
    var body: some View {
        Color.clear
            .glassEffect(.clear, in: ink)
            .clipShape(ink)
            .overlay {
                ink.stroke(LinearGradient(colors: [.white.opacity(0.68), .white.opacity(0.12), .white.opacity(0.48)],
                                          startPoint: .topLeading, endPoint: .bottomTrailing), lineWidth: 0.7)
            }
            .shadow(color: .black.opacity(0.24), radius: 1.4, y: 1)
    }
}

@available(macOS 26.0, *)
private struct HomePlate: View {
    let page: HomeDestination
    let boardSize: CGFloat
    let width: CGFloat
    let height: CGFloat
    let pressed: Bool
    let focused: Bool
    let activate: () -> Void

    var body: some View {
        let shape = HomePlateShape()
        let rim = HomePlateShape(rimOnly: true)
        let glassRim = rim.stroke(lineWidth: min(12, max(6, boardSize * 0.014)))
        let top = max(6, boardSize*0.026)
        // At this height the quadratic corner is still inset from the bounding box.
        let corner = pow(1 - sqrt(min(1, top / max(1, height*0.12))), 2)
        let trailing = width*0.13*corner + 10
        let icon = min(36, max(17, boardSize*0.052))
        let symbol = Image(systemName: page.symbol)
            .renderingMode(.template)
            .symbolRenderingMode(.monochrome)
            .font(.system(size: icon, weight: .semibold))
        let backing = Color(red: 0.025, green: 0.041, blue: 0.075).opacity(0.80)
        ZStack(alignment: .topLeading) {
            Color.clear.glassEffect(.clear, in: glassRim).clipShape(glassRim)
            rim.stroke(pressed ? page.color : .white.opacity(0.25), lineWidth: pressed ? 1.8 : 0.65)
            if focused {
                rim.stroke(page.color, style: StrokeStyle(lineWidth: 2.2, dash: [4, 2]))
            }
            HStack(alignment: .center, spacing: 3) {
                Text(page.name)
                    .font(.system(size: min(23, max(14, boardSize * 0.034)), weight: .semibold))
                    .lineLimit(2).minimumScaleFactor(0.73)
                    .padding(.horizontal, 6).padding(.vertical, 2)
                    .background(backing, in: RoundedRectangle(cornerRadius: 5))
                Spacer(minLength: 0)
                // Some symbols carry their own foreground. Use their alpha as
                // the template so every destination gets its exact tab color.
                symbol.hidden().overlay { page.color.mask(symbol) }
                    .padding(4)
                    .background(backing, in: RoundedRectangle(cornerRadius: 7))
            }
            .foregroundStyle(page.color)
            .padding(.leading, width*0.10*corner + 10)
            .padding(.trailing, trailing)
            .padding(.top, top)
            .scaleEffect(pressed ? 0.97 : 1, anchor: .topTrailing)
        }
        .frame(width: width, height: height)
        .clipShape(shape)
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

    @State private var horizontal: CGFloat = 1
    @State private var vertical: CGFloat = 0
    private let sweep = Animation.timingCurve(0.37, 0, 0.63, 1, duration: 12).repeatForever(autoreverses: true)

    var body: some View {
        let dx = size.width*0.19, dy = size.height*0.29
        let w = size.width+2*dx, h = size.height+2*dy
        // Overscan keeps the same radial field visible right up to every edge.
        // Only its translation animates. The glass samples the moving field.
        RadialGradient(colors: [
            Color(red: 0.49, green: 0.88, blue: 0.32),
            Color(red: 0.12, green: 0.58, blue: 0.32),
            Color(red: 0.15, green: 0.31, blue: 0.26),
            Color(red: 0.25, green: 0.09, blue: 0.40),
            Color(red: 0.12, green: 0.04, blue: 0.23)
        ], center: UnitPoint(x: (0.76+0.19)/1.38, y: (0.57+0.29)/1.58), startRadius: 0,
           endRadius: hypot(size.width, size.height)*0.74)
        .frame(width: w, height: h)
        .offset(x: dx*horizontal)
        .animation(reduceMotion ? nil : sweep, value: horizontal)
        .offset(y: dy*vertical)
        .animation(reduceMotion || vertical == 0 ? nil : (vertical == 1
            ? .timingCurve(0.31, 0.49, 0.64, 1, duration: 6) : sweep), value: vertical)
        .frame(width: size.width, height: size.height)
        .clipped()
        .task(id: reduceMotion) {
            var reset = Transaction()
            reset.disablesAnimations = true
            withTransaction(reset) {
                horizontal = 1
                vertical = 0
            }
            guard !reduceMotion else { return }
            // Start at the rightmost point, with Y a quarter cycle ahead of X.
            await Task.yield()
            guard !Task.isCancelled else { return }
            horizontal = -1
            vertical = 1
            do { try await Task.sleep(for: .seconds(6)) } catch { return }
            vertical = -1
        }
    }
}

// The three stops are half cycles of the reference's 25 s alternating drift.
// Only gradient transforms and compositor effects change between stops.
@available(macOS 26.0, *)
private struct HomeAuroraField: View {
    let size: CGSize
    let moving: Bool
    private let violet = Color(red: 138/255, green: 43/255, blue: 226/255)
    private let cyan = Color(red: 0, green: 191/255, blue: 1)
    private let lime = Color(red: 50/255, green: 205/255, blue: 50/255)
    private let dusk = Color(red: 10/255, green: 5/255, blue: 32/255)

    private func glow(_ color: Color, opacity: Double, reach: CGFloat,
                      x: CGFloat, y: CGFloat) -> some View {
        EllipticalGradient(colors: [color.opacity(opacity), color.opacity(0)],
                           center: .center, startRadiusFraction: 0, endRadiusFraction: 0.5)
            .frame(width: size.width * 2 * reach, height: size.height * 2 * reach)
            .position(x: size.width*x, y: size.height*y)
    }

    private var grid: some View {
        // Both diagonals advance by whole periods, hiding the 20 s loop seam.
        let dx = 300 * sqrt(2.0), dy = 180 * sqrt(2.0)
        let width = size.width + dx, height = size.height + dy
        return Canvas { context, canvas in
            for (pitch, slope, alpha) in [(40.0, -1.0, 0.02), (60.0, 1.0, 0.03)] {
                var path = Path()
                for y in stride(from: -canvas.width-100, through: canvas.height+canvas.width+100,
                                by: pitch*sqrt(2.0)) {
                    path.move(to: CGPoint(x: 0, y: y))
                    path.addLine(to: CGPoint(x: canvas.width, y: y + slope*canvas.width))
                }
                context.stroke(path, with: .color(.white.opacity(alpha)), lineWidth: 1)
            }
        }
        .frame(width: width, height: height)
        .phaseAnimator(moving ? [false, true] : [false]) { layer, end in
            layer.offset(x: end ? -dx : 0, y: end ? -dy : 0)
        } animation: { end in end ? .linear(duration: 20) : nil }
    }

    var body: some View {
        ZStack(alignment: .topLeading) {
            Color.clear
                .phaseAnimator(moving ? [0, 1, 2, 1] : [0]) { _, phase in
                    let purpleX: [CGFloat] = [0.20, 0.10, 0.25], purpleY: [CGFloat] = [0.30, 0.25, 0.40]
                    let blueX: [CGFloat] = [0.80, 0.85, 0.70], blueY: [CGFloat] = [0.50, 0.60, 0.45]
                    let greenX: [CGFloat] = [0.50, 0.50, 0.65], greenY: [CGFloat] = [0.80, 0.95, 0.80]
                    ZStack(alignment: .topLeading) {
                        LinearGradient(colors: [.black, dusk], startPoint: .topLeading, endPoint: .bottomTrailing)
                        glow(lime, opacity: 0.6, reach: 0.65, x: greenX[phase], y: greenY[phase]).blendMode(.hardLight)
                        glow(cyan, opacity: 0.7, reach: 0.70, x: blueX[phase], y: blueY[phase]).blendMode(.screen)
                        // Overlay alone cannot lift black. A violet underglow
                        // keeps the purple lobe visible on Studio's dark base.
                        glow(violet, opacity: 0.45, reach: 0.60, x: purpleX[phase], y: purpleY[phase])
                        glow(violet, opacity: 0.8, reach: 0.60, x: purpleX[phase], y: purpleY[phase]).blendMode(.overlay)
                    }
                    .compositingGroup()
                    .hueRotation(.degrees(Double(phase)*30))
                    .contrast(phase == 1 ? 1.2 : 1)
                    .brightness(phase == 1 ? 0.1 : 0)
                } animation: { _ in .easeInOut(duration: 12.5) }
            grid
            RadialGradient(stops: [.init(color: .clear, location: 0.70),
                                   .init(color: dusk.opacity(0.9), location: 1)],
                           center: .center, startRadius: 0, endRadius: max(1, hypot(size.width, size.height)/2))
                .phaseAnimator(moving ? [false, true] : [false]) { layer, pulse in
                    layer.opacity(pulse ? 0.5 : 0.8).scaleEffect(pulse ? 1.05 : 1)
                } animation: { _ in .easeInOut(duration: 4) }
        }
        .frame(width: size.width, height: size.height, alignment: .topLeading)
        .clipped()
        .accessibilityHidden(true)
    }
}

private struct HomeCellFilm: NSViewRepresentable {
    let url: URL
    let moving: Bool

    func makeNSView(context: Context) -> NSImageView {
        let view = NSImageView()
        view.imageScaling = .scaleAxesIndependently
        view.image = NSImage(contentsOf: url)
        return view
    }

    func updateNSView(_ view: NSImageView, context: Context) {
        if view.animates != moving { view.animates = moving }
    }

    static func dismantleNSView(_ view: NSImageView, coordinator: ()) {
        view.animates = false
        view.image = nil
    }
}

@available(macOS 26.0, *)
private struct LayeredHome: View {
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @ObservedObject var input: HomeInteraction

    @ViewBuilder func wordmark(size: CGSize, phase: CGFloat) -> some View {
        let side = min(size.width, size.height)
        let art = input.ink
        let titleWidth = side * 0.74
        let animation = input.slide.animation(delay: 0, span: 0.6)
        let headingHeight = titleWidth * art.headingBounds.height / art.headingBounds.width
        HomeLens(ink: art.heading)
            .frame(width: titleWidth, height: headingHeight)
            .scaleEffect(1 - (0.27/0.74)*phase)
            .offset(x: (size.width-titleWidth)/2, y: size.height*(0.43 - 0.345*phase)-headingHeight/2)
            .animation(animation, value: input.slide)
        let scale = side * 0.43 / art.studioBounds.width
        ForEach(art.studio.indices, id: \.self) { index in
            let glyph = art.studio[index]
            let box = glyph.inkBounds
            let x = size.width/2 + (box.midX-art.studioBounds.midX)*scale
            let y = size.height*0.62 + (box.midY-art.studioBounds.midY)*scale
            let finalScale = min(side*0.078/box.width, side*0.068/box.height)
            let ratio = scale > 0 ? finalScale/scale : 1
            HomeLens(ink: glyph.shape)
                .frame(width: box.width*scale, height: box.height*scale)
                .scaleEffect(1+(ratio-1)*phase)
                .offset(x: x + (size.width*0.923-x)*phase-box.width*scale/2,
                        y: y + (size.height*(0.531 + 0.075*CGFloat(index))-y)*phase-box.height*scale/2)
                .animation(animation, value: input.slide)
        }
    }

    // Every pass uses the same compositor animation so foreground cutouts follow
    // the visible silhouettes, even if a partially opened stack reverses.
    @ViewBuilder private func plates<Content: View>(_ layout: HomeCardLayout,
                                  @ViewBuilder content: @escaping (Int, CGRect) -> Content) -> some View {
        ForEach(input.pages.indices, id: \.self) { i in
            let rect = layout.plate(i)
            content(i, rect)
                .frame(width: rect.width, height: rect.height)
                .offset(x: rect.minX-layout.board.minX, y: rect.minY-layout.board.minY)
                .animation(input.slide.animation(delay: Double(i)*0.20, span: 1), value: input.slide)
        }
    }

    private func plateStack(layout: HomeCardLayout, side: CGFloat) -> some View {
        let active = input.hovered ?? input.keyboard
        let accent = active.map { input.pages[$0].color } ?? .clear
        let outer = layout.plate(0)
        return ZStack(alignment: .topLeading) {
            // All pages share one clear optical body. Each inner curve below
            // has its own native glass rim without brightening the interior.
            Color.clear.glassEffect(.clear, in: HomePlateShape())
                .clipShape(HomePlateShape())
                .frame(width: outer.width, height: outer.height)
                .offset(x: outer.minX-layout.board.minX, y: outer.minY-layout.board.minY)
                .animation(input.slide.animation(delay: 0, span: 1), value: input.slide)

            // Remove occluded areas from this alpha mask only. The eraser
            // never participates in compositing the live backdrop.
            RadialGradient(colors: [accent.opacity(0.29), accent.opacity(0.12)],
                           center: .topTrailing, startRadius: 0, endRadius: layout.board.width)
                .mask(alignment: .topLeading) {
                    ZStack(alignment: .topLeading) {
                        plates(layout) { i, _ in
                            HomePlateShape().fill(.white).blendMode(.destinationOut)
                            HomePlateShape().fill(.white).opacity(i == active ? 1 : 0)
                                .animation(.easeOut(duration: 0.16), value: active)
                        }
                    }
                    .frame(width: layout.board.width, height: layout.board.height, alignment: .topLeading)
                    .compositingGroup()
                }
                .accessibilityHidden(true)

            plates(layout) { i, rect in
                HomePlate(page: input.pages[i], boardSize: side, width: rect.width, height: rect.height,
                          pressed: i == input.pressed && i == input.hovered, focused: i == input.keyboard,
                          activate: { input.open(i) })
            }
        }
        .frame(width: layout.board.width, height: layout.board.height, alignment: .topLeading)
    }

    var body: some View {
        GeometryReader { proxy in
            let layout = HomeCardLayout(size: proxy.size, progress: input.slide.target, navigationInset: input.navigationInset)
            let side = min(layout.board.width, layout.board.height)
            ZStack(alignment: .topLeading) {
                switch input.theme {
                case .aurora:
                    HomeAuroraField(size: proxy.size, moving: input.windowVisible && !reduceMotion)
                case .cellGIF:
                    HomeCellFilm(url: input.cellGIF, moving: input.windowVisible && !reduceMotion)
                        .aspectRatio(16/9, contentMode: .fill)
                        .frame(width: proxy.size.width, height: proxy.size.height)
                        .clipped().accessibilityHidden(true)
                case .violet:
                    HomeAurora(size: proxy.size)
                case .original:
                    RadialGradient(stops: [
                        .init(color: Color(red: 1, green: 0.54, blue: 0.80), location: 0),
                        .init(color: Color(red: 0.61, green: 0.72, blue: 0.93), location: 0.30),
                        .init(color: Color(red: 0.00, green: 1, blue: 0.93), location: 0.60),
                        .init(color: Color(red: 0.38, green: 0.76, blue: 1), location: 1)
                    ], center: UnitPoint(x: 1, y: 1.07), startRadius: 0, endRadius: hypot(proxy.size.width, proxy.size.height*1.07))
                }
                ZStack(alignment: .topLeading) {
                    plateStack(layout: layout, side: side)
                    wordmark(size: layout.board.size, phase: layout.titleProgress)
                        .accessibilityHidden(true)
                }
                .frame(width: layout.board.width, height: layout.board.height, alignment: .topLeading)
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
    private var layoutNow: HomeCardLayout { input.layout }

    override func layout() {
        super.layout()
        if input.viewport != bounds.size {
            input.viewport = bounds.size
            input.syncHover()
        }
    }

    init(frame: CGRect, input: HomeInteraction) {
        self.input = input
        input.viewport = frame.size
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

    override func viewDidMoveToWindow() {
        super.viewDidMoveToWindow()
        NotificationCenter.default.removeObserver(self, name: NSWindow.didChangeOcclusionStateNotification, object: nil)
        if let window {
            NotificationCenter.default.addObserver(self, selector: #selector(updateWallpaperVisibility),
                                                   name: NSWindow.didChangeOcclusionStateNotification, object: window)
        }
        updateWallpaperVisibility()
    }

    @objc private func updateWallpaperVisibility() {
        let visible = window?.occlusionState.contains(.visible) == true
        if input.windowVisible != visible { input.windowVisible = visible }
    }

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
        input.movePointer(layout.onCard(p) ? p : nil)
        let index = input.hovered
        let help = index.map { input.pages[$0].name }
        if toolTip != help { toolTip = help }
        (index == nil ? NSCursor.arrow : NSCursor.pointingHand).set()
    }

    override func mouseEntered(with event: NSEvent) { moved(event) }
    override func mouseMoved(with event: NSEvent) { moved(event) }
    override func mouseDragged(with event: NSEvent) { moved(event) }
    override func mouseExited(with event: NSEvent) {
        input.movePointer(nil)
        toolTip = nil
        NSCursor.arrow.set()
    }

    override func mouseDown(with event: NSEvent) {
        moved(event)
        input.pressed = input.page(at: position(event))
    }

    override func mouseUp(with event: NSEvent) {
        let down = input.pressed
        input.pressed = nil
        if let down, down == input.page(at: position(event)) { input.open(down) }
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
        let current = input.keyboard ?? input.hovered ?? 0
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
        let resources = URL(fileURLWithPath: String(cString: glyphFile)).deletingLastPathComponent().deletingLastPathComponent()
        let input = HomeInteraction(pages: pages, ink: ink, cellGIF: resources.appendingPathComponent("cell_background/all_cells.gif"), open: { open(Int32($0)) })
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
public func CGSHomePalette(_ handle: UnsafeMutableRawPointer?, _ palette: Int32) {
    guard Thread.isMainThread, let handle else { return }
    guard #available(macOS 26.0, *) else { return }
    MainActor.assumeIsolated {
        let host = Unmanaged<AnyObject>.fromOpaque(handle).takeUnretainedValue()
        let theme = HomeTheme(rawValue: palette) ?? .aurora
        if let input = (objc_getAssociatedObject(host, &homeKey) as? HomeHosting)?.input, input.theme != theme {
            input.theme = theme
        }
    }
}

@_cdecl("CGSHomeSetNavigationInset")
public func CGSHomeSetNavigationInset(_ handle: UnsafeMutableRawPointer?, _ inset: Double) {
    guard Thread.isMainThread, let handle, inset.isFinite else { return }
    guard #available(macOS 26.0, *) else { return }
    MainActor.assumeIsolated {
        let host = Unmanaged<AnyObject>.fromOpaque(handle).takeUnretainedValue()
        if let home = objc_getAssociatedObject(host, &homeKey) as? HomeHosting,
           home.input.navigationInset != inset {
            home.input.navigationInset = inset
            home.input.syncHover()
        }
    }
}
