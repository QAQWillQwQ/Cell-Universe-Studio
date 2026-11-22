"""Safe refresh behavior for the checked-in scientific implementation."""
from pathlib import Path
import importlib.util
import json
import tempfile
import unittest
from unittest.mock import patch

SCRIPT = Path(__file__).resolve().parents[1] / 'scripts/vendor_full_pipeline.py'
spec = importlib.util.spec_from_file_location('vendor_full_pipeline', SCRIPT)
vendor = importlib.util.module_from_spec(spec)
spec.loader.exec_module(vendor)


class VendorRefreshTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.engine = self.root / 'package/engine'
        self.engine.mkdir(parents=True)
        self.source = self.engine / 'stage.py'
        self.source.write_bytes(b'original scientific source')
        self.records = {'stage.py': {'sha256': vendor.digest(self.source)}}

    def tearDown(self):
        self.tmp.cleanup()

    def test_local_edit_blocks_refresh(self):
        self.source.write_bytes(b'local scientific change')
        with self.assertRaisesRegex(ValueError, 'Preserve edited'):
            vendor.validate_refresh(self.engine, self.records, ['stage.py'])
        self.assertEqual(self.source.read_bytes(), b'local scientific change')

    def test_missing_file_blocks_refresh(self):
        self.source.unlink()
        with self.assertRaisesRegex(ValueError, 'missing or extra'):
            vendor.validate_refresh(self.engine, self.records, ['stage.py'])
        self.assertFalse(self.source.exists())

    def test_extra_file_blocks_refresh_without_deletion(self):
        extra = self.engine / 'local_work.py'
        extra.write_bytes(b'uncommitted work')
        with self.assertRaisesRegex(ValueError, 'missing or extra'):
            vendor.validate_refresh(self.engine, self.records, ['stage.py'])
        self.assertEqual(extra.read_bytes(), b'uncommitted work')

    def test_dependency_removal_requires_review(self):
        with self.assertRaisesRegex(ValueError, 'removals require manual review'):
            vendor.validate_refresh(self.engine, self.records, [])
        self.assertEqual(self.source.read_bytes(), b'original scientific source')

    def test_unchanged_inventory_allows_new_dependency(self):
        vendor.validate_refresh(self.engine, self.records, ['stage.py', 'new_stage.py'])
        self.assertFalse((self.engine / 'new_stage.py').exists())

    def test_failed_source_validation_leaves_package_unchanged(self):
        cpp = self.root / 'cpp'
        cpp.mkdir()
        (cpp / 'stage.py').write_bytes(b'invalid scientific update')
        manifest = self.engine.parent / 'SOURCE_IMPORT.json'
        manifest.write_text(json.dumps({'files': self.records}))
        before = manifest.read_bytes()
        with patch('sys.argv', [str(SCRIPT), '--cpp-root', str(cpp), '--destination', str(self.engine.parent)]), \
             patch.object(vendor, 'collect', return_value=(['stage.py'], [])), \
             patch.object(vendor, 'validate_source', side_effect=ValueError('bad pinned source')):
            with self.assertRaisesRegex(ValueError, 'bad pinned source'):
                vendor.main()
        self.assertEqual(self.source.read_bytes(), b'original scientific source')
        self.assertEqual(manifest.read_bytes(), before)


if __name__ == '__main__':
    unittest.main()
