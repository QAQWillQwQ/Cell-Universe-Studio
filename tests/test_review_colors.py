from __future__ import annotations

import copy
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from celluniverse_napari_app.annotations.annotation_metadata import UNMARKED_COLOR, annotation_color
from celluniverse_napari_app.ui.review_colors import ReviewColorPalette, founder_palette, review_color


def cell(name, color=None, **kwargs):
    values = dict(name=name, source_node_id=name, lineage_root_id=name,
                  lineage_color_rgb=color, manual_lineage_linked=False,
                  lineage_color_mode="", object_category="")
    values.update(kwargs)
    return SimpleNamespace(**values)


class ReviewColorTests(unittest.TestCase):
    def test_observations_without_family_or_category_metadata_are_gray(self):
        prediction = cell("daughter", (1., .5, 0.))
        self.assertEqual(annotation_color(prediction), UNMARKED_COLOR)
        self.assertEqual(review_color(prediction, frame_index=1, first_frame_index=0), UNMARKED_COLOR)
        self.assertFalse(prediction.manual_lineage_linked)
        self.assertEqual(prediction.lineage_color_mode, "")

    def test_saved_algorithm_family_survives_without_manual_confirmation(self):
        founder = cell("root", (71/255., 125/255., 1.), lineage_color_mode="family")
        daughter = cell("branch0", founder.lineage_color_rgb, lineage_root_id="root",
                        source_parent_id="root", lineage_color_mode="family")
        before = copy.deepcopy(vars(daughter))
        color = review_color(daughter, frame_index=26, first_frame_index=0,
                             founders=[founder])
        self.assertEqual(color, annotation_color(daughter))
        self.assertEqual(color, founder.lineage_color_rgb)
        self.assertEqual(vars(daughter), before)
        self.assertFalse(daughter.manual_lineage_linked)
        # Partial imports still retain explicitly saved family display colors.
        self.assertEqual(review_color(daughter, frame_index=26, first_frame_index=0), color)

    def test_starting_founders_distinct_and_order_stable_without_metadata_edits(self):
        founders = [cell("B", (.2, .9, .3)), cell("A", (.2, .9, .3)), cell("C", (float("nan"), 0., 0.))]
        before = copy.deepcopy([vars(founder) for founder in founders])
        colors = founder_palette(founders)
        self.assertEqual(len(set(colors)), 3)
        reordered = list(reversed(founders))
        self.assertEqual(founder_palette(reordered), tuple(reversed(colors)))
        for i, founder in enumerate(founders):
            self.assertEqual(review_color(founder, frame_index=0, first_frame_index=0, founders=founders), colors[i])
            self.assertEqual(founder.name, before[i]["name"])
            self.assertFalse(founder.manual_lineage_linked)
        self.assertEqual(founders[0].lineage_color_rgb, (.2, .9, .3))

    def test_reviewed_descendants_inherit_displayed_founder_color(self):
        founders = [cell("A", (.2, .9, .3)), cell("B", (.2, .9, .3))]
        daughter = cell("B0", (.9, .1, .1), lineage_root_id="B", manual_lineage_linked=True)
        color = review_color(daughter, frame_index=27, first_frame_index=0, founders=founders)
        self.assertEqual(color, founder_palette(founders)[1])
        self.assertEqual(daughter.lineage_color_rgb, (.9, .1, .1))
        # A partial dataset with no loaded founder retains the saved family.
        self.assertEqual(review_color(daughter, frame_index=27, first_frame_index=0), (.9, .1, .1))

    def test_unlinked_category_keeps_category_color_and_linked_family_wins(self):
        categorized = cell("unlinked", (1., .2, .2), object_category="Debris")
        color = review_color(categorized, frame_index=2, first_frame_index=0)
        self.assertEqual(color, annotation_color(SimpleNamespace(object_category="Debris")))
        self.assertNotEqual(color, UNMARKED_COLOR)
        categorized.manual_lineage_linked = True
        self.assertEqual(review_color(categorized, frame_index=2, first_frame_index=0), (1., .2, .2))

    def test_cached_palette_is_reused_for_all_frame_cells(self):
        founders = [cell("A", (.2, .9, .3)), cell("B", (.8, .2, .9))]
        with patch('celluniverse_napari_app.ui.review_colors.founder_palette', wraps=founder_palette) as build:
            palette = ReviewColorPalette(founders)
            for i in range(100):
                daughter = cell(f"daughter{i}", (1., 0., 0.), lineage_root_id="B",
                                manual_lineage_linked=True)
                self.assertEqual(review_color(daughter, frame_index=27,
                    first_frame_index=0, palette=palette), (.8, .2, .9))
            build.assert_called_once()


if __name__ == "__main__":
    unittest.main()
