from __future__ import annotations

import csv
import tempfile
import unittest
from pathlib import Path

from scripts.verify_cell_lumen_backend import compare_csv_files


class CellLumenCsvComparisonTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary_directory.name)

    def tearDown(self) -> None:
        self.temporary_directory.cleanup()

    def _write_csv(self, name: str, rows: list[list[str]]) -> Path:
        path = self.root / name
        with path.open("w", encoding="utf-8", newline="") as handle:
            csv.writer(handle).writerows(rows)
        return path

    def test_matches_same_structure_order_and_close_numeric_values(self) -> None:
        reference = self._write_csv(
            "reference.csv",
            [["name", "x", "score"], ["AB", "1.0", "2.5"], ["P1", "3", "4"]],
        )
        packaged = self._write_csv(
            "packaged.csv",
            [["name", "x", "score"], ["AB", "1.0000000005", "2.500"], ["P1", "3.0", "4e0"]],
        )

        comparison = compare_csv_files(reference, packaged, absolute_tolerance=1e-9)

        self.assertTrue(comparison.matches)
        self.assertEqual(comparison.difference_count, 0)
        self.assertEqual(comparison.data_rows_compared, 2)
        self.assertEqual(comparison.columns_compared, 3)

    def test_rejects_changed_column_order(self) -> None:
        reference = self._write_csv("reference.csv", [["name", "x"], ["AB", "1"]])
        packaged = self._write_csv("packaged.csv", [["x", "name"], ["1", "AB"]])

        comparison = compare_csv_files(reference, packaged)

        self.assertFalse(comparison.matches)
        self.assertTrue(any("Header or column order differs" in item for item in comparison.differences))

    def test_rejects_changed_row_order(self) -> None:
        reference = self._write_csv(
            "reference.csv",
            [["name", "x"], ["AB", "1"], ["P1", "2"]],
        )
        packaged = self._write_csv(
            "packaged.csv",
            [["name", "x"], ["P1", "2"], ["AB", "1"]],
        )

        comparison = compare_csv_files(reference, packaged)

        self.assertFalse(comparison.matches)
        self.assertGreaterEqual(comparison.difference_count, 2)
        self.assertTrue(any("CSV row 2" in item for item in comparison.differences))

    def test_rejects_numeric_difference_outside_tolerance(self) -> None:
        reference = self._write_csv("reference.csv", [["name", "x"], ["AB", "1.0"]])
        packaged = self._write_csv("packaged.csv", [["name", "x"], ["AB", "1.00001"]])

        comparison = compare_csv_files(reference, packaged, absolute_tolerance=1e-9)

        self.assertFalse(comparison.matches)
        self.assertTrue(any("numeric value differs" in item for item in comparison.differences))

    def test_relative_tolerance_can_accept_large_close_values(self) -> None:
        reference = self._write_csv("reference.csv", [["value"], ["1000000"]])
        packaged = self._write_csv("packaged.csv", [["value"], ["1000000.5"]])

        comparison = compare_csv_files(
            reference,
            packaged,
            absolute_tolerance=0,
            relative_tolerance=1e-6,
        )

        self.assertTrue(comparison.matches)

    def test_rejects_different_row_width(self) -> None:
        reference = self._write_csv("reference.csv", [["name", "x"], ["AB", "1"]])
        packaged = self._write_csv("packaged.csv", [["name", "x"], ["AB"]])

        comparison = compare_csv_files(reference, packaged)

        self.assertFalse(comparison.matches)
        self.assertTrue(any("header has 2 columns" in item for item in comparison.differences))

    def test_rejects_empty_csv_files(self) -> None:
        reference = self._write_csv("reference.csv", [])
        packaged = self._write_csv("packaged.csv", [])

        comparison = compare_csv_files(reference, packaged)

        self.assertFalse(comparison.matches)
        self.assertEqual(comparison.difference_count, 2)

    def test_rejects_negative_tolerance(self) -> None:
        reference = self._write_csv("reference.csv", [["x"], ["1"]])
        packaged = self._write_csv("packaged.csv", [["x"], ["1"]])

        with self.assertRaisesRegex(ValueError, "absolute_tolerance"):
            compare_csv_files(reference, packaged, absolute_tolerance=-1)


if __name__ == "__main__":
    unittest.main()
