import importlib.util
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

spec = importlib.util.spec_from_file_location('store_check', Path(__file__).resolve().parents[1] / 'scripts/check_store_readiness.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class StorePreflightTests(unittest.TestCase):
    def report(self):
        return {'status': 'completed', 'source_inputs': {'unchanged': True},
                'frozen_python_source': {'passed': True}, 'native_dependencies': {'errors': []},
                'self_test': {'codecs': {'passed': True}}, 'gui_self_test': {'status': 'passed'},
                'dataset_reads': {'status': 'passed', 'frozen': True, 'cases': [{'id': 'sample'}]}}

    def test_complete_common_checks_do_not_mean_store_approval(self):
        report = self.report()
        self.assertEqual(module.common_checks(report), [])
        with patch.object(module, 'macos_checks', return_value=[]):
            value = module.inspect('macos', Path('test.app'), report)
        self.assertFalse(value['submission_ready'])
        self.assertTrue(value['manual_requirements'])

    def test_missing_codec_dataset_source_or_gui_evidence_blocks(self):
        for key in ('self_test', 'dataset_reads', 'source_inputs', 'gui_self_test', 'native_dependencies'):
            report = self.report()
            del report[key]
            self.assertTrue(module.common_checks(report), key)

    def test_macos_check_on_other_os_never_claims_pass(self):
        with patch.object(module.sys, 'platform', 'win32'):
            self.assertIn('native macOS', module.macos_checks(Path('app'))[0])

    def test_windows_missing_invalid_and_placeholder_msix_block(self):
        self.assertTrue(module.msix_checks(None))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'test.msix'
            path.write_bytes(b'bad zip')
            self.assertIn('Cannot inspect', module.msix_checks(path)[0])
            with zipfile.ZipFile(path, 'w') as archive:
                archive.writestr('AppxManifest.xml', '<Package><Identity Name="YOUR_ID" Publisher="CN=PLACEHOLDER"/></Package>')
            self.assertIn('placeholder', module.msix_checks(path)[0])

    def test_real_msix_identity_still_requires_windows_tests(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'test.msix'
            with zipfile.ZipFile(path, 'w') as archive:
                archive.writestr('AppxManifest.xml', '<Package><Identity Name="Real.Name" Publisher="CN=Real"/></Package>')
            self.assertIn('WACK', module.msix_checks(path)[0])


if __name__ == '__main__':
    unittest.main()
