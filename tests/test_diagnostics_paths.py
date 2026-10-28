from __future__ import annotations

import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from celluniverse_napari_app.diagnostics.diagnostics import diagnostics


class DiagnosticsPathTests(unittest.TestCase):
    def test_windows_uses_profile_data_not_mac_library(self):
        actual = diagnostics._user_data_directory(
            environ={"LOCALAPPDATA": "/profiles/Local", "APPDATA": "/profiles/Roaming"},
            system="win32", home=Path("/profiles/home"),
        )
        self.assertEqual(actual, Path("/profiles/Local/Cell Genesis Studio"))

    def test_windows_missing_environment_has_profile_fallback(self):
        actual = diagnostics._user_data_directory(environ={}, system="win32", home=Path("/profile"))
        self.assertEqual(actual, Path("/profile/AppData/Local/Cell Genesis Studio"))

    def test_macos_uses_user_application_support(self):
        actual = diagnostics._user_data_directory(environ={}, system="darwin", home=Path("/profile"))
        self.assertEqual(actual, Path("/profile/Library/Application Support/Cell Genesis Studio"))

    def test_linux_honors_only_absolute_xdg_data_directory(self):
        profile = Path.cwd() / "example-profile"
        for value, expected in ((str(profile / "data"), profile / "data"), ("relative", profile / ".local/share"), ("", profile / ".local/share")):
            actual = diagnostics._user_data_directory(environ={"XDG_DATA_HOME": value}, system="linux", home=profile)
            self.assertEqual(actual, expected / "Cell Genesis Studio")

    def test_explicit_diagnostics_and_recovery_choices_are_preserved(self):
        with mock.patch.dict(os.environ, {"CELL_GENESIS_DIAGNOSTICS_DIR": "/chosen/reports", "CELL_GENESIS_RECOVERY_DIR": "/chosen/recovery"}):
            self.assertEqual(diagnostics.diagnostics_root(), Path("/chosen/reports"))
        with mock.patch.dict(os.environ, {"CELL_GENESIS_DIAGNOSTICS_DIR": "", "CELL_GENESIS_RECOVERY_DIR": "/chosen/recovery"}):
            self.assertEqual(diagnostics.diagnostics_root(), Path("/chosen/diagnostics"))

    def test_read_only_checkout_uses_user_data(self):
        with tempfile.TemporaryDirectory() as directory:
            project = Path(directory)
            module = project / "src/celluniverse_napari_app/diagnostics/diagnostics.py"
            module.parent.mkdir(parents=True)
            (project / "pyproject.toml").write_text("[project]\n")
            with mock.patch.dict(os.environ, {"CELL_GENESIS_DIAGNOSTICS_DIR": "", "CELL_GENESIS_RECOVERY_DIR": ""}), \
                 mock.patch.object(diagnostics, "__file__", str(module)), \
                 mock.patch.object(diagnostics.os, "access", return_value=False), \
                 mock.patch.object(diagnostics, "_user_data_directory", return_value=project / "profile"):
                self.assertEqual(diagnostics.diagnostics_root(), project / "profile/diagnostics")
            self.assertFalse((project / ".diagnostics").exists())

    def test_frozen_app_never_writes_inside_resources(self):
        with tempfile.TemporaryDirectory() as directory:
            project = Path(directory)
            module = project / "src/celluniverse_napari_app/diagnostics/diagnostics.py"
            module.parent.mkdir(parents=True)
            (project / "pyproject.toml").write_text("[project]\n")
            with mock.patch.dict(os.environ, {"CELL_GENESIS_DIAGNOSTICS_DIR": "", "CELL_GENESIS_RECOVERY_DIR": ""}), \
                 mock.patch.object(diagnostics, "__file__", str(module)), \
                 mock.patch.object(diagnostics.sys, "frozen", True, create=True), \
                 mock.patch.object(diagnostics, "_user_data_directory", return_value=project / "profile"):
                self.assertEqual(diagnostics.diagnostics_root(), project / "profile/diagnostics")


if __name__ == "__main__":
    unittest.main()
