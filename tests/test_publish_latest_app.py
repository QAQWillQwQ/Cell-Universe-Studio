import sys
import tempfile
import unittest
import plistlib
import zipfile
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import publish_latest_macos_app as publisher


class LatestAppTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        self.target = self.root / 'Dist/Cell Universe Studio.app'

    def bundle(self, folder, name='Old Studio.app', app_id=publisher.installer.APP_ID):
        bundle = self.root / folder / name
        (bundle / 'Contents').mkdir(parents=True)
        (bundle / 'Contents/Info.plist').write_bytes(plistlib.dumps({'CFBundleIdentifier': app_id}))
        return bundle

    def test_legacy_publisher_cannot_replace_a_self_contained_app(self):
        target = self.bundle('Dist', self.target.name)
        worker = target / 'Contents/MacOS/CellGenesisWorker'
        worker.parent.mkdir()
        worker.write_bytes(b'installed standalone worker')
        with (patch.object(publisher, 'select_build') as select,
              patch.object(publisher.installer, 'install') as install):
            with self.assertRaisesRegex(RuntimeError, 'legacy launcher publisher'):
                publisher.publish(self.root)
        select.assert_not_called()
        install.assert_not_called()
        self.assertEqual(worker.read_bytes(), b'installed standalone worker')

    def test_only_studio_top_level_bundles_are_cleanup_targets(self):
        target = self.bundle('Dist', self.target.name)
        old = self.bundle('output/builds')
        other = self.bundle('output/builds', 'Other.app', 'other.application')
        self.assertEqual(publisher.cleanup_candidates(self.root, target), [old])
        self.assertTrue(other.exists())

    def test_source_match_checks_entire_python_package(self):
        local = self.root / 'src/celluniverse_napari_app'
        local.mkdir(parents=True)
        (local / 'main.py').write_text('latest')
        bundle = self.bundle('output/builds')
        packaged = bundle / 'Contents/Resources/app/src/celluniverse_napari_app'
        packaged.mkdir(parents=True)
        (packaged / 'main.py').write_text('old')
        self.assertFalse(publisher.source_matches(bundle, self.root))
        (packaged / 'main.py').write_text('latest')
        self.assertTrue(publisher.source_matches(bundle, self.root))
        (packaged / 'obsolete.py').write_text('old')
        self.assertFalse(publisher.source_matches(bundle, self.root))

    def test_unique_source_archived_without_binary_or_app_bundle(self):
        target = self.bundle('Dist', self.target.name)
        old = self.bundle('output/builds')
        for bundle in (target, old):
            (bundle / 'Contents/same.py').write_text('unchanged')
        (old / 'Contents/unique.py').write_text('historical work')
        (old / 'Contents/executable').write_bytes(b'old binary')
        archive = self.root / 'history.zip'
        publisher.preserve_sources([old], target, archive)
        with zipfile.ZipFile(archive) as saved:
            self.assertEqual(len(saved.namelist()), 1)
            self.assertEqual(saved.read(saved.namelist()[0]), b'historical work')
        self.assertTrue(old.exists())  # Archiving itself never deletes anything.

    def test_failed_install_never_starts_cleanup(self):
        source = self.bundle('output/builds')
        with (patch.object(publisher, 'select_build', return_value=source),
              patch.object(publisher.installer, 'freeze'),
              patch.object(publisher.installer, 'digest', return_value='pin'),
              patch.object(publisher.installer, 'install', side_effect=RuntimeError('running')),
              patch.object(publisher, 'cleanup_candidates') as cleanup):
            with self.assertRaisesRegex(RuntimeError, 'running'):
                publisher.publish(self.root)
        cleanup.assert_not_called()
        self.assertTrue(source.exists())

    def test_install_again_succeeds_when_installed_source_is_current(self):
        self.bundle('Dist', self.target.name)
        with (patch.object(publisher, 'source_matches', return_value=True),
              patch.object(publisher.installer, 'verify_signature') as verify,
              patch.object(publisher, 'select_build') as select):
            result = publisher.publish(self.root)
        self.assertEqual(result['status'], 'already_current')
        verify.assert_called_once_with(self.target)
        select.assert_not_called()

    def test_missing_and_stale_build_have_distinct_messages(self):
        with self.assertRaisesRegex(RuntimeError, 'No prepared app'):
            publisher.select_build(self.root)
        self.bundle('output/builds')
        with self.assertRaisesRegex(RuntimeError, 'older than current source'):
            publisher.select_build(self.root)

    def test_current_app_resumes_cleanup_after_interrupted_install(self):
        self.bundle('Dist', self.target.name)
        backup = self.bundle('output/install-backups')
        (backup / 'Contents/unique.py').write_text('keep this source')
        with (patch.object(publisher, 'source_matches', return_value=True),
              patch.object(publisher.installer, 'verify_signature'),
              patch.object(publisher.installer, 'require_closed') as closed,
              patch.object(publisher, 'refresh_dock'),
              patch.object(publisher, 'select_build') as select):
            result = publisher.publish(self.root)
        self.assertEqual(result['status'], 'publication_complete')
        closed.assert_called_once()
        select.assert_not_called()
        self.assertTrue(self.target.exists())
        self.assertFalse(backup.exists())
        with zipfile.ZipFile(result['historical_source']) as saved:
            self.assertIn(b'keep this source', [saved.read(k) for k in saved.namelist()])

    def test_remaining_cleanup_refuses_when_studio_is_open(self):
        self.bundle('Dist', self.target.name)
        backup = self.bundle('output/install-backups')
        with (patch.object(publisher, 'source_matches', return_value=True),
              patch.object(publisher.installer, 'verify_signature'),
              patch.object(publisher.installer, 'require_closed', side_effect=RuntimeError('running')),
              patch.object(publisher, 'refresh_dock') as dock):
            with self.assertRaisesRegex(RuntimeError, 'running'):
                publisher.publish(self.root)
        dock.assert_not_called()
        self.assertTrue(backup.exists())

    def test_partial_staging_only_removed_when_its_files_are_backed_up(self):
        self.bundle('Dist', self.target.name)
        backup = self.bundle('output/install-backups')
        (backup / 'Contents/old.py').write_text('historical source')
        partial = self.root / 'Dist/.Studio-install-abcd.app'
        (partial / 'Contents').mkdir(parents=True)
        source = partial / 'Contents/old.py'
        source.write_text('historical source')
        self.assertIn(partial, publisher.cleanup_candidates(self.root, self.target))
        source.write_text('unique content not in backup')
        self.assertNotIn(partial, publisher.cleanup_candidates(self.root, self.target))

    def test_dock_keeps_other_icons_and_resets_only_studio_bookmark(self):
        other = {'tile-data': {'bundle-identifier': 'other.app', 'book': b'keep'}}
        old = {'GUID': 123, 'tile-data': {'bundle-identifier': publisher.installer.APP_ID,
               'book': b'stale', 'file-data': {'_CFURLString': 'file:///old.app/'}}}
        tiles = [other, old, old]
        result = publisher.dock_tiles(tiles, self.target)
        self.assertEqual(result[0], other)
        self.assertEqual(len(result), 2)
        self.assertEqual(result[1]['GUID'], 123)
        self.assertNotIn('book', result[1]['tile-data'])
        self.assertIn('book', old['tile-data'])  # Input is never mutated.
        self.assertEqual(result[1]['tile-data']['file-data']['_CFURLString'], self.target.as_uri() + '/')


if __name__ == '__main__':
    unittest.main()
