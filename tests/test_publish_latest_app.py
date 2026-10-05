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
        self.target = self.root / 'Dist/Cell Genesis Studio.app'

    def bundle(self, folder, name='Old Studio.app', app_id=publisher.installer.APP_ID):
        bundle = self.root / folder / name
        (bundle / 'Contents').mkdir(parents=True)
        (bundle / 'Contents/Info.plist').write_bytes(plistlib.dumps({'CFBundleIdentifier': app_id}))
        return bundle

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
