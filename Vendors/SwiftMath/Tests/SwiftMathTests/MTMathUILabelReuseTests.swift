import XCTest

@testable import SwiftMath

final class MTMathUILabelReuseTests: XCTestCase {
  func testSmallMatrixSurvivesRepeatedLabelRoundTrips() throws {
    let input = "\\begin{smallmatrix}a&\\displaystyle b\\\\\\scriptstyle c&d\\end{smallmatrix}"
    var list = try XCTUnwrap(MTMathListBuilder.build(fromString: input))
    let label = MTMathUILabel()
    let font = try XCTUnwrap(MTFontManager.fontManager.defaultFont)
    let original = try XCTUnwrap(MTTypesetter.createLineForMathList(list, font: font, style: .text))
    var previousLatex: String?

    for _ in 0..<2 {
      label.mathList = list
      let encoded = label.latex
      XCTAssertTrue(encoded.hasPrefix("\\begin{smallmatrix}"), encoded)
      if let previousLatex { XCTAssertEqual(encoded, previousLatex) }
      previousLatex = encoded
      label.latex = encoded
      list = try XCTUnwrap(label.mathList)
      let table = try XCTUnwrap(list.atoms.first as? MTMathTable)
      XCTAssertEqual(table.environment, "smallmatrix")
      XCTAssertEqual(table.interColumnSpacing, 6)
      let styles = table.cells.map { row in
        row.map { cell in cell.atoms.compactMap { ($0 as? MTMathStyle)?.style } }
      }
      XCTAssertEqual(styles, [[[.script], [.script, .display]], [[.script, .script], [.script]]])
      let layout = try XCTUnwrap(MTTypesetter.createLineForMathList(list, font: font, style: .text))
      XCTAssertEqual(layout.width, original.width, accuracy: 0.001)
      XCTAssertEqual(layout.ascent, original.ascent, accuracy: 0.001)
      XCTAssertEqual(layout.descent, original.descent, accuracy: 0.001)
    }
  }

  #if os(macOS)
    func testUnconstrainedReuseDoesNotInheritPreviousFormulaWidth() throws {
      let label = MTMathUILabel()
      label.labelMode = .text
      label.latex = "x+y"
      label.layoutSubtreeIfNeeded()
      let short = try XCTUnwrap(label.displayList)
      label.frame = CGRect(
        origin: .zero, size: CGSize(width: short.width, height: short.ascent + short.descent))

      let latex = "\\text{one two three four}"
      label.latex = latex
      label.layoutSubtreeIfNeeded()
      let reused = try XCTUnwrap(label.displayList)

      let fresh = MTMathUILabel()
      fresh.labelMode = .text
      fresh.latex = latex
      fresh.layoutSubtreeIfNeeded()
      let expected = try XCTUnwrap(fresh.displayList)

      XCTAssertGreaterThan(
        expected.width, label.bounds.width, "The second formula must exceed the old frame")
      XCTAssertEqual(reused.width, expected.width, accuracy: 0.001)
      XCTAssertEqual(reused.ascent, expected.ascent, accuracy: 0.001)
      XCTAssertEqual(reused.descent, expected.descent, accuracy: 0.001)
      XCTAssertEqual(reused.width, label.intrinsicContentSize.width, accuracy: 0.001)
    }
  #endif

  func testLayoutKeepsExplicitPreferredWidth() throws {
    let label = MTMathUILabel(frame: CGRect(x: 0, y: 0, width: 500, height: 100))
    label.labelMode = .text
    label.latex = "\\text{one two three four}"
    label.preferredMaxLayoutWidth = 100
    label._layoutSubviews()
    let actual = try XCTUnwrap(label.displayList)
    let expected = try XCTUnwrap(
      MTTypesetter.createLineForMathList(
        label.mathList, font: label.font, style: .text, maxWidth: 100))

    XCTAssertEqual(actual.width, expected.width, accuracy: 0.001)
    XCTAssertEqual(actual.ascent, expected.ascent, accuracy: 0.001)
    XCTAssertEqual(actual.descent, expected.descent, accuracy: 0.001)
    XCTAssertGreaterThan(actual.ascent + actual.descent, try XCTUnwrap(label.font).fontSize)
  }
}
