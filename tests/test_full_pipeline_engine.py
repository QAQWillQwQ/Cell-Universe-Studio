from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from celluniverse_napari_app.runtime import full_pipeline_engine as engine


class FullPipelineEngineTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name).resolve()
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

    def test_detached_local_workflow_uses_bundled_resources_and_active_interpreter(self):
        root = self.make_engine(self.root / 'Studio/algorithms/FullPipeline/engine')
        selected = self.root / 'renamed workflow.yaml'
        import yaml
        profile = dict(schema='cell_universe_full_pipeline_v1', session_inputs_required=True,
                       runner='celluniverse://scripts/run_cell_universe_pipeline.py',
                       baseline_runner='celluniverse://' + engine.ENGINE_SCRIPT,
                       baseline_profile='celluniverse://' + engine.ENGINE_PROFILE,
                       final_profile='celluniverse://' + engine.ENGINE_PROFILE,
                       python='/other/computer/python')
        selected.write_text(yaml.safe_dump(profile))
        with patch.object(engine, 'STUDIO_ROOT', self.root / 'Studio'), patch.dict(engine.os.environ, {}, clear=True):
            self.assertEqual(engine.resolve_engine_root(str(selected)), root)
            self.assertEqual(engine.runtime_python(root, str(selected)), engine.sys.executable)
            profile['final_profile'] = 'celluniverse://../outside.yaml'
            selected.write_text(yaml.safe_dump(profile))
            with self.assertRaisesRegex(ValueError, 'final_profile'):
                engine.resolve_engine_root(str(selected))
            selected.write_text('schema: cell_universe_assisted_v1\nengine_yaml: /outside/config.yml\n')
            with self.assertRaisesRegex(ValueError, 'portable full workflow'):
                engine.runtime_python(root, str(selected))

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

    def test_frozen_monitor_uses_its_worker_even_when_preset_names_the_build_machine(self):
        frozen = self.root / 'Moved app/Contents/Frameworks'
        root = self.make_engine(frozen / 'algorithms/FullPipeline/engine')
        (root / engine.ENGINE_PROFILE).write_text('python: /machine/without/this/T9/python')
        worker = frozen.parent / 'MacOS/CellGenesisWorker'
        worker.parent.mkdir()
        worker.touch(mode=0o755)
        with patch.object(engine.sys, 'frozen', True, create=True), patch.object(engine.sys, '_MEIPASS', str(frozen), create=True), \
             patch.object(engine.sys, 'executable', str(worker.with_name('Studio'))):
            self.assertEqual(engine.runtime_python(root, str(root / engine.ENGINE_PROFILE)), str(worker))
            selected = self.root / 'my parameters.yaml'
            selected.write_text((root / engine.ENGINE_PROFILE).read_text())
            self.assertEqual(engine.resolve_engine_root(str(selected)), root)
            self.assertEqual(engine.runtime_python(root, str(selected)), str(worker))
            with self.assertRaises(ValueError):
                engine.resolve_engine_root(str(self.root / 'missing.yaml'))
            worker.unlink()
            with self.assertRaises(FileNotFoundError):
                engine.runtime_python(root, str(root / engine.ENGINE_PROFILE))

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
