// Cut the existing handwriting at the narrow joins between letters. Each
// divider passes through a join once. Holes and detached dots stay with the ink.
import Foundation
import CoreGraphics

struct Artwork: Decodable {
    struct Row: Decodable { let curves: [[[[Double]]]] }
    let rows: [Row]
    let size: [Int]
}
struct Glyph: Encodable { let char: String; let bounds: [Double]; let d: String }
struct Wordmark: Encodable { let size: [Int]; let letters: [Glyph] }

func point(_ xy: [Double]) -> CGPoint { CGPoint(x: xy[0], y: xy[1]) }
func outline(_ row: Artwork.Row, _ contours: [Int]) -> CGPath {
    let path = CGMutablePath()
    for index in contours {
        let curve = row.curves[index]
        path.move(to: point(curve[0][0]))
        for segment in curve {
            path.addCurve(to: point(segment[3]), control1: point(segment[1]), control2: point(segment[2]))
        }
        path.closeSubpath()
    }
    return path
}
func leftOf(_ divider: [[Double]]) -> CGPath {
    let polygon = CGMutablePath()
    polygon.move(to: CGPoint(x: 0, y: 0))
    for p in divider { polygon.addLine(to: point(p)) }
    polygon.addLine(to: CGPoint(x: 0, y: 950))
    polygon.closeSubpath()
    return polygon
}
func pieces(_ source: CGPath, at dividers: [[[Double]]]) -> [CGPath] {
    var rest = source
    var output: [CGPath] = []
    for divider in dividers {
        let left = leftOf(divider)
        output.append(rest.intersection(left, using: .evenOdd))
        rest = rest.subtracting(left, using: .evenOdd)
    }
    return output + [rest]
}
func svg(_ path: CGPath, char: Character) -> Glyph {
    var segments: [String] = []
    path.applyWithBlock { pointer in
        let e = pointer.pointee
        func xy(_ i: Int) -> String {
            String(format: "%.3f %.3f", e.points[i].x, e.points[i].y)
        }
        switch e.type {
        case .moveToPoint: segments.append("M" + xy(0))
        case .addLineToPoint: segments.append("L" + xy(0))
        case .addQuadCurveToPoint: segments.append("Q" + xy(0) + " " + xy(1))
        case .addCurveToPoint: segments.append("C" + xy(0) + " " + xy(1) + " " + xy(2))
        case .closeSubpath: segments.append("Z")
        @unknown default: fatalError("Unsupported wordmark segment")
        }
    }
    let b = path.boundingBoxOfPath
    precondition(!b.isEmpty && !segments.isEmpty)
    return Glyph(char: String(char), bounds: [b.minX,b.minY,b.width,b.height], d: segments.joined(separator: " "))
}
func addDot(to path: CGPath, _ dot: CGPath) -> CGPath {
    let joined = CGMutablePath()
    joined.addPath(path)
    joined.addPath(dot)
    return joined
}

let artwork = try JSONDecoder().decode(Artwork.self, from: Data(contentsOf: URL(fileURLWithPath: CommandLine.arguments[1])))
let main = artwork.rows[0], sub = artwork.rows[1]
let cell = pieces(outline(main,[7,8,9,10]), at: [
    [[435,0],[435,353],[340,365],[298,462],[303,501],[299,950]],
    [[605,0],[545,175],[444,360],[425,449],[430,492],[426,950]],
    [[640,0],[604,225],[570,299],[538,369],[523,449],[520,481],[521,510],[520,950]]
])
let capitalU = outline(main,[6])
var niverse = pieces(outline(main,[0,1,2,3,4]), at: [
    [[1112,0],[1112,385],[1096,465],[1100,501],[1092,950]],
    [[1172,0],[1172,390],[1168,451],[1174,490],[1167,950]],
    [[1240,0],[1241,380],[1244,430],[1257,459],[1264,475],[1252,511],[1248,950]],
    [[1376,0],[1376,381],[1381,416],[1387,429],[1397,440],[1365,492],[1364,950]],
    [[1466,0],[1466,418],[1450,472],[1450,501],[1446,950]],
    [[1540,0],[1540,432],[1533,469],[1535,505],[1532,950]]
])
niverse[1] = addDot(to: niverse[1], outline(main,[5]))
var studio = pieces(outline(sub,[1,2,3,4]), at: [
    [[792,0],[789,634],[719,658],[710,693],[717,764],[704,807],[698,950]],
    [[979,0],[976,687],[871,697],[828,694],[803,754],[796,789],[795,823],[790,950]],
    [[1025,0],[999,667],[950,700],[940,752],[933,790],[933,816],[923,950]],
    [[1152,0],[1151,642],[1118,694],[1099,747],[1086,792],[1085,819],[1080,950]],
    [[1191,0],[1190,687],[1175,744],[1159,790],[1160,813],[1156,950]]
])
studio[4] = addDot(to: studio[4], outline(sub,[0]))
let letters = zip(cell + [capitalU] + niverse + studio, "CellUniverseStudio").map { svg($0.0, char: $0.1) }
precondition(letters.count == 18)
let encoder = JSONEncoder()
encoder.outputFormatting = [.sortedKeys]
let json = try encoder.encode(Wordmark(size: artwork.size,letters: letters))
let header = "// Generated from the original Studio handwriting by prepare_floating_glyphs.swift.\nwindow.floatingGlyphs = "
try (Data(header.utf8) + json + Data(";\n".utf8)).write(to: URL(fileURLWithPath: CommandLine.arguments[2]), options: .atomic)
