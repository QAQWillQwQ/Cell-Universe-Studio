import SwiftUI

// Use the rendered outline for picking, including its large bottom-right curve.
struct HomePlateShape: Shape {
    func path(in r: CGRect) -> Path {
        let w = r.width, h = r.height
        func p(_ x: CGFloat, _ y: CGFloat) -> CGPoint {
            CGPoint(x: r.minX + w*x, y: r.minY + h*y)
        }
        var path = Path()
        path.move(to: p(0, 1))
        path.addLine(to: p(0, 0.10))
        path.addQuadCurve(to: p(0.10, 0), control: p(0, 0))
        path.addLine(to: p(0.87, 0))
        path.addQuadCurve(to: p(1, 0.12), control: p(1, 0))
        path.addLine(to: p(1, 0.25))
        path.addCurve(to: p(0.58, 1), control1: p(1, 0.6642), control2: p(0.812, 1))
        path.closeSubpath()
        return path
    }
}

struct HomeCardLayout {
    static let plateFractions: [CGFloat] = [0.83, 0.72, 0.61, 0.50, 0.39, 0.28]
    static let duration = 2.0
    let board: CGRect
    let progress: CGFloat

    static func ease(_ value: CGFloat) -> CGFloat {
        let t = min(1, max(0, value))
        return t*t*(3 - 2*t)
    }

    init(size: CGSize, progress: CGFloat) {
        self.progress = progress
        let resting = min(680, min(size.width, size.height) * 0.88)
        let side = resting * (1 + 0.10 * Self.ease(progress * Self.duration))
        board = CGRect(x: (size.width-side)/2, y: (size.height-side)/2, width: side, height: side)
    }

    var titleProgress: CGFloat { Self.ease(progress * Self.duration / 0.6) }

    func plate(_ index: Int) -> CGRect {
        let span = board.width * Self.plateFractions[index]
        let travel = Self.ease(progress * Self.duration - CGFloat(index) * 0.20)
        return CGRect(x: board.minX - (1-travel)*span, y: board.maxY - travel*span,
                      width: span, height: span)
    }

    func onCard(_ p: CGPoint) -> Bool {
        RoundedRectangle(cornerRadius: board.width * 0.14, style: .continuous)
            .path(in: board).contains(p)
    }

    func page(at p: CGPoint) -> Int? {
        guard onCard(p) else { return nil }
        return Self.plateFractions.indices.reversed().first {
            HomePlateShape().path(in: plate($0)).contains(p)
        }
    }
}
