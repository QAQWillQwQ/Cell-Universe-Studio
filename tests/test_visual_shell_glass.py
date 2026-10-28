from __future__ import annotations

import os
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt5 import QtWidgets

from celluniverse_napari_app.ui.visual_shell import PageGlassController


class PageGlassControllerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def test_page_glass_retries_when_cached_native_host_is_stale(self) -> None:
        page = QtWidgets.QWidget()
        card = QtWidgets.QFrame(page)
        card.setObjectName("HomeCard")
        controller = PageGlassController()
        controller._results[card] = 2

        with patch(
            "celluniverse_napari_app.ui.visual_shell.synchronize_macos_vibrancy",
            return_value=False,
        ), patch.object(controller, "prepare_page") as prepare:
            controller.synchronize_page(page)

        self.assertEqual(controller._results[card], 0)
        prepare.assert_called_once_with(page)


if __name__ == "__main__":
    unittest.main()
