// Count animation callbacks separately from their arrival in the native glass
// view. Neither clock can tell when a composited frame reached the display.
import Foundation
import QuartzCore

private struct FrameIntervals {
    private var first = 0.0
    private var previous: Double?
    private var total = 0.0
    private var count = 0
    private var worst = 0.0
    private var longestAt = 0.0
    private var above25ms = 0
    private var above50ms = 0
    private var slowIntervals: [[String: Double]] = []
    private var intervals: [Double] = []

    mutating func sample(_ time: Double) {
        guard time.isFinite else { return }
        guard let last = previous else {
            first = time
            previous = time
            return
        }
        guard time > last else { return }
        previous = time
        let delta = time - last
        total += delta
        count += 1
        if delta > worst {
            worst = delta
            longestAt = total
        }
        if delta > 0.025 { above25ms += 1 }
        if delta > 0.050 {
            above50ms += 1
            if slowIntervals.count < 32 {
                slowIntervals.append(["at_seconds": time - first, "gap_ms": delta * 1000])
            }
        }
        // Even very long launches keep bounded memory. The average and worst
        // include the whole launch; percentile counts are reported separately.
        if intervals.count < 8192 { intervals.append(delta) }
    }

    var summary: [String: Any] {
        guard count > 0 else { return ["intervals": 0] }
        let sorted = intervals.sorted()
        func ms(_ fraction: Double) -> Double {
            let index = Int(ceil(fraction * Double(sorted.count))) - 1
            return sorted[index] * 1000
        }
        return ["intervals": count, "seconds": total, "fps": Double(count) / total,
                "percentile_samples": sorted.count, "p50_ms": ms(0.50),
                "p95_ms": ms(0.95), "p99_ms": ms(0.99), "worst_ms": worst * 1000,
                "worst_at_seconds": longestAt, "over_25ms": above25ms, "over_50ms": above50ms,
                "first_timestamp_seconds": first, "slow_intervals": slowIntervals]
    }
}

final class FloatingFrameMetrics {
    private var page = FrameIntervals()
    private var arrivals = FrameIntervals()
    private var finished = false

    func record(pageSeconds: Double, arrivalSeconds: Double = CACurrentMediaTime()) {
        page.sample(pageSeconds)
        arrivals.sample(arrivalSeconds)
    }

    func finish(displayHz: Int) {
        guard !finished else { return }
        finished = true
        let report: [String: Any] = ["event": "floating_frame_pacing",
                                     "screen_max_hz": displayHz,
                                     "web_animation": page.summary,
                                     "native_delivery": arrivals.summary]
        if let json = try? JSONSerialization.data(withJSONObject: report),
           let line = String(data: json, encoding: .utf8) {
            FileHandle.standardError.write(Data(("[startup-window] " + line + "\n").utf8))
        }
    }
}
