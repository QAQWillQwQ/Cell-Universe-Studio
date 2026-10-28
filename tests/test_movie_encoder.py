from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from celluniverse_napari_app.export import movie_pipeline as movie


class MovieEncoderTests(unittest.TestCase):
    def test_explicit_encoder_wins_over_path(self):
        with patch.dict(os.environ, {"IMAGEIO_FFMPEG_EXE": "C:/Studio tools/ffmpeg.exe"}), patch.object(movie.shutil, "which") as which:
            self.assertEqual(movie.resolve_ffmpeg(), "C:/Studio tools/ffmpeg.exe")
        which.assert_not_called()

    def test_path_encoder_is_used_before_imageio(self):
        with patch.dict(os.environ, {}, clear=True), patch.object(movie.shutil, "which", return_value="/tools/ffmpeg"):
            self.assertEqual(movie.resolve_ffmpeg(), "/tools/ffmpeg")

    def test_packaged_encoder_is_used_without_homebrew(self):
        helper = SimpleNamespace(get_ffmpeg_exe=Mock(return_value="C:/Studio/_internal/imageio_ffmpeg/ffmpeg.exe"))
        with patch.dict(os.environ, {}, clear=True), patch.object(movie.shutil, "which", return_value=None), patch.dict("sys.modules", {"imageio_ffmpeg": helper}):
            self.assertEqual(movie.resolve_ffmpeg(), helper.get_ffmpeg_exe.return_value)
        helper.get_ffmpeg_exe.assert_called_once()

    def test_missing_encoder_fails_before_rendering_or_creating_output(self):
        helper = SimpleNamespace(get_ffmpeg_exe=Mock(side_effect=RuntimeError("missing")))
        with patch.dict(os.environ, {}, clear=True), patch.object(movie.shutil, "which", return_value=None), patch.dict("sys.modules", {"imageio_ffmpeg": helper}), patch.object(movie, "resolve_sources") as sources:
            with self.assertRaisesRegex(RuntimeError, "FFmpeg is unavailable"):
                movie.make_mp4(manifest=Path("missing.csv"), gt_csv=Path("missing_gt.csv"), output=Path("not-created/movie.mp4"), first_frame=1, last_frame=1)
        sources.assert_not_called()


if __name__ == "__main__":
    unittest.main()
