from __future__ import annotations

import os
import unittest
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt5 import QtCore, QtWidgets

from celluniverse_napari_app.app.bootstrap import (
    APP_NAME,
    application_icon_path,
    configure_application,
    create_startup_splash,
)


class StartupBrandingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def test_packaged_icon_is_available_to_python(self) -> None:
        icon_path = application_icon_path()
        self.assertIsNotNone(icon_path)
        self.assertEqual(icon_path.name, "CellGenesisStudio.png")
        self.assertGreater(icon_path.stat().st_size, 100_000)

    def test_application_identity_is_kept_with_the_new_wide_splash(self) -> None:
        icon_path = application_icon_path()
        configure_application(self.app, icon_path)
        splash = create_startup_splash(icon_path)
        try:
            self.assertEqual(self.app.applicationName(), "Cell Genesis Studio")
            self.assertEqual(self.app.applicationDisplayName(), "Cell Universe Studio")
            self.assertFalse(self.app.windowIcon().isNull())
            self.assertIsNotNone(splash)
            self.assertFalse(splash.windowIcon().isNull())
            self.assertGreater(splash.width(), splash.height())
            self.assertFalse(splash.grab().isNull())
        finally:
            if splash is not None:
                splash.close()
                splash.deleteLater()

    def test_build_script_requires_a_complete_mac_icon(self) -> None:
        script = (
            Path(__file__).resolve().parents[1] / "scripts" / "build_macos_app.sh"
        ).read_text(encoding="utf-8")
        self.assertIn("CFBundleIconFile", script)
        self.assertIn("CellGenesisStudio.icns", script)
        self.assertIn("iconutil -c iconset", script)
        self.assertIn("icon_512x512@2x.png", script)
        self.assertNotIn('"\\${CONDA_PREFIX:-}/bin/python"', script)
        self.assertIn('if [ ! -s "${RESOURCES_DIR}/CellGenesisStudio.icns" ]', script)
        self.assertLess(script.index("find_napari_python"), script.index("find_conda"))

    def test_packaged_python_cannot_modify_signed_bytecode(self) -> None:
        script = (
            Path(__file__).resolve().parents[1] / "scripts" / "build_macos_app.sh"
        ).read_text(encoding="utf-8")
        self.assertIn("export PYTHONDONTWRITEBYTECODE=1", script)
        self.assertIn("-name '__pycache__'", script)
        self.assertIn("-name '*.pyc'", script)

    def test_packaged_recovery_uses_a_runtime_user_data_folder(self) -> None:
        script = (
            Path(__file__).resolve().parents[1] / "scripts" / "build_macos_app.sh"
        ).read_text(encoding="utf-8")
        self.assertIn(
            'CELL_GENESIS_RECOVERY_DIR="\\${HOME}/Library/Application Support/Cell Genesis Studio/recovery"',
            script,
        )
        self.assertNotIn('CELL_GENESIS_RECOVERY_DIR="${APP_DIR}/.recovery"', script)

    def test_macos_bundle_uses_native_launchers(self) -> None:
        root = Path(__file__).resolve().parents[1]
        script = (root / "scripts" / "build_macos_app.sh").read_text(
            encoding="utf-8"
        )
        launcher_source = (root / "native" / "macos_app_launcher.c").read_text(
            encoding="utf-8"
        )

        self.assertIn('MACOS_LAUNCHER_SOURCE="${APP_DIR}/native/macos_app_launcher.c"', script)
        self.assertIn('LAUNCHER_SCRIPT="${RESOURCES_DIR}/launcher.zsh"', script)
        self.assertIn('cp "${LAUNCHER}" "${helper_launcher}"', script)
        self.assertIn('grep -q "Mach-O"', script)
        self.assertIn('clear_bundle_metadata "${BUNDLE_DIR}"', script)
        self.assertIn("_NSGetExecutablePath", launcher_source)
        self.assertIn('Resources/launcher.zsh', launcher_source)


if __name__ == "__main__":
    unittest.main()
