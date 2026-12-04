// Compile alongside native/macos_home_layout.swift.
import SwiftUI

@main
struct HomeLayoutChecks {
    static func main() {
        let sizes = [CGSize(width: 320, height: 340), CGSize(width: 1920, height: 1080), CGSize(width: 590, height: 980),
                     CGSize(width: 1700, height: 940)]
        for size in sizes {
            let closed = HomeCardLayout(size: size, progress: 0)
            let open = HomeCardLayout(size: size, progress: 1)
            precondition(open.board.width <= size.width && open.board.height <= size.height)
            precondition(open.board == CGRect(origin: .zero, size: size) && open.board == closed.board)
            precondition(abs(open.board.width/open.board.height - size.width/size.height) < 0.00001)
            for i in HomeCardLayout.plateFractions.indices {
                let plate = open.plate(i)
                let inset = min(open.board.width, open.board.height) * 0.046
                let icon = CGPoint(x: plate.maxX-inset, y: plate.minY+inset)
                precondition(open.page(at: icon) == i, "All six visible page icons must be clickable")
                precondition(open.page(at: icon, outlines: open.plateOutlines()) == i)
                let band = CGPoint(x: plate.midX, y: plate.minY+inset)
                precondition(open.page(at: band) == i, "Each name and exposed band lead to the same page")
                let curve = CGPoint(x: plate.maxX-1, y: plate.maxY-1)
                precondition(open.page(at: curve) != i, "Transparent corners must pass through")
                precondition(closed.page(at: icon) == nil)
                let justBefore = HomeCardLayout(size: size, progress: Double(i)*0.20/HomeCardLayout.duration)
                precondition(abs(justBefore.plate(i).maxX - justBefore.board.minX) < 0.0001)
                let completed = HomeCardLayout(size: size, progress: (Double(i)*0.20+1)/HomeCardLayout.duration)
                precondition(abs(completed.plate(i).minX - completed.board.minX) < 0.0001)
            }
            let underToolbar = HomeCardLayout(size: size, progress: 1, navigationInset: 68)
            precondition(underToolbar.board.maxY == size.height && underToolbar.board.minY == 68)
            precondition(!underToolbar.onCard(CGPoint(x: 10, y: 67)))
            for index in HomeCardLayout.plateFractions.indices {
                let plate = underToolbar.plate(index)
                precondition(underToolbar.page(at: CGPoint(x: plate.midX, y: plate.minY+5)) == index)
            }
            let short = HomeCardLayout(size: size, progress: 1, navigationInset: size.height+10)
            precondition(short.board.height == 1)
            precondition(open.onCard(CGPoint(x: open.board.minX, y: open.board.minY)))
            precondition(open.page(at: CGPoint(x: open.board.midX, y: open.board.minY+10)) == nil)
        }
        print("PASS: six native paths, icon and band clicks, transparent corners, full coverage and stagger across window sizes")
    }
}
