from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from celluniverse_napari_app.runtime import full_pipeline_engine as engine


class FullPipelineEngineTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.addCleanup(self.tmp.cleanup)

    def make_engine(self, root):
        for name in (engine.ENGINE_SCRIPT, engine.ENGINE_PROFILE, 'scripts/run_cell_universe_pipeline.py'):
            p = root / name
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text('{}')
        return root

    def test_default_uses_studio_resources_not_neighbor_repository(self):
        bundled = self.make_engine(self.root / 'Studio/algorithms/FullPipeline/engine')
        self.make_engine(self.root / 'C++')
        with patch.object(engine, 'STUDIO_ROOT', self.root / 'Studio'), patch.dict(engine.os.environ, {}, clear=True):
            self.assertEqual(engine.resolve_engine_root(), bundled.resolve())

    def test_missing_bundle_does_not_fall_back_to_unrelated_repository(self):
        self.make_engine(self.root / 'C++')
        with patch.object(engine, 'STUDIO_ROOT', self.root / 'Studio'), patch.dict(engine.os.environ, {}, clear=True):
            with self.assertRaises(FileNotFoundError):
                engine.resolve_engine_root()

    def test_explicit_external_profile_is_still_supported(self):
        external = self.make_engine(self.root / 'research')
        with patch.dict(engine.os.environ, {}, clear=True):
            self.assertEqual(engine.resolve_engine_root(str(external / engine.ENGINE_PROFILE)), external)

    def test_frozen_resource_layout_matches_source(self):
        bundled = self.make_engine(self.root / 'frozen/algorithms/FullPipeline/engine')
        with patch.object(engine.sys, 'frozen', True, create=True), patch.object(engine.sys, '_MEIPASS', str(self.root / 'frozen'), create=True):
            self.assertEqual(engine.bundled_engine_root(), bundled)

    def test_wrapper_selects_actual_interpreter_and_rejects_cycles(self):
        root = self.make_engine(self.root / 'engine')
        child = root / 'inner.yaml'
        child.write_text('python: ' + engine.sys.executable + '\n')
        wrapper = root / 'wrapper.yaml'
        wrapper.write_text('engine_yaml: celluniverse://inner.yaml\n')
        self.assertEqual(engine.runtime_python(root, str(wrapper)), engine.sys.executable)
        child.write_text('engine_yaml: celluniverse://wrapper.yaml\n')
        with self.assertRaises(ValueError):
            engine.runtime_python(root, str(wrapper))

    def test_frozen_gui_is_never_invoked_as_python(self):
        root = self.make_engine(self.root / 'engine')
        profile = root / engine.ENGINE_PROFILE
        profile.write_text('python: ' + engine.sys.executable + '\n')
        with patch.object(engine.sys, 'frozen', True, create=True):
            with self.assertRaises(ValueError):
                engine.runtime_python(root, str(profile))

    def test_frozen_reader_uses_on_disk_source_payload_not_checkout(self):
        frozen = self.root / 'frozen'
        expected = frozen / 'pipeline_studio_source'
        reader = expected / 'celluniverse_napari_app/tracking/auto_lineage_io.py'
        reader.parent.mkdir(parents=True)
        reader.write_text('# pinned source')
        with patch.object(engine.sys, 'frozen', True, create=True), \
             patch.object(engine.sys, '_MEIPASS', str(frozen), create=True), \
             patch.object(engine, 'STUDIO_ROOT', self.root / 'other_checkout'):
            self.assertEqual(engine.studio_source_root(), expected.resolve())
            reader.unlink()
            with self.assertRaises(FileNotFoundError):
                engine.studio_source_root()

    def test_local_reader_uses_app_source_tree(self):
        reader = self.root / 'src/celluniverse_napari_app/tracking/auto_lineage_io.py'
        reader.parent.mkdir(parents=True)
        reader.write_text('# source')
        with patch.object(engine.sys, 'frozen', False, create=True), patch.object(engine, 'STUDIO_ROOT', self.root):
            self.assertEqual(engine.studio_source_root(), (self.root / 'src').resolve())
