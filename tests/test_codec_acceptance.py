import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import imagecodecs
import numpy as np
import tifffile

from celluniverse_napari_app.validation.codec_acceptance import verify_codecs
from celluniverse_napari_app.validation.dataset_acceptance import (
    compare_dataset_reads, run_dataset_read_test, verify_dataset_reads,
)
from celluniverse_napari_app.datasets.biohub_data import _decode_chunk_bytes


class CodecAcceptanceTests(unittest.TestCase):
    def test_actual_codecs_decode_not_just_import(self):
        result = verify_codecs()
        self.assertTrue(result['passed'])
        self.assertEqual(result['backend'], 'imagecodecs')
        self.assertEqual(result['checks'], ['tiff_none', 'tiff_lzw', 'tiff_deflate',
                                           'tiff_packbits', 'zarr_zstd', 'zarr_blosc'])
        self.assertTrue(any(name.startswith('imagecodecs._') for name in result['module_origins']))

    def test_missing_decoder_fails_preflight_instead_of_reporting_success(self):
        with patch.object(imagecodecs, 'zstd_decode', side_effect=ImportError('missing native codec')):
            with self.assertRaisesRegex(ImportError, 'missing native codec'):
                verify_codecs()

    def test_codec_failure_is_not_silently_returned_as_raw_bytes(self):
        with self.assertRaises(Exception):
            _decode_chunk_bytes(b'not a zstd stream', {'codecs': [{'name': 'zstd'}]})
        with self.assertRaisesRegex(ValueError, 'Unsupported Zarr'):
            _decode_chunk_bytes(b'abc', {'codecs': [{'name': 'unknown'}]})

    def test_blosc_shuffle_modes_match_numcodecs_when_available(self):
        try:
            from numcodecs import Blosc, Zstd
        except ImportError:
            self.skipTest('Reference numcodecs is optional, not a runtime requirement')
        raw = np.arange(2048, dtype=np.uint16).tobytes()
        for shuffle in (Blosc.NOSHUFFLE, Blosc.SHUFFLE, Blosc.BITSHUFFLE):
            encoded = Blosc(cname='zstd', shuffle=shuffle).encode(np.frombuffer(raw, dtype=np.uint16))
            self.assertEqual(_decode_chunk_bytes(encoded, {'codecs': [{'name': 'blosc'}]}), raw)
        self.assertEqual(_decode_chunk_bytes(Zstd().encode(raw), {'codecs': [{'name': 'zstd'}]}), raw)


class DatasetAcceptanceTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.image = self.root / 'image.tif'
        self.labels = self.root / 'labels.tif'
        image = np.arange(3 * 8 * 9, dtype=np.uint16).reshape(3, 8, 9)
        labels = np.zeros_like(image)
        labels[1, 2, 3] = 11
        labels[2, 4, 5] = 22
        tifffile.imwrite(self.image, image, compression='lzw', photometric='minisblack')
        tifffile.imwrite(self.labels, labels, compression='lzw', photometric='minisblack')
        self.geff = self.root / 'test.geff'
        self.geff.mkdir()
        (self.geff / 'zarr.json').write_text(json.dumps({'attributes': {'geff': {'axes': []}}}))
        for key, values in [('ids', [11, 22]), ('props/t/values', [0, 1]),
                            ('props/z/values', [1, 2]), ('props/y/values', [2, 4]),
                            ('props/x/values', [3, 5])]:
            array = np.asarray(values, dtype='<u8')
            folder = self.geff / 'nodes' / key
            (folder / 'c').mkdir(parents=True)
            (folder / 'zarr.json').write_text(json.dumps({
                'zarr_format': 3, 'node_type': 'array', 'shape': [2], 'data_type': 'uint64',
                'chunk_grid': {'configuration': {'chunk_shape': [2]}},
                'codecs': [{'name': 'bytes', 'configuration': {'endian': 'little'}}, {'name': 'zstd'}],
            }))
            (folder / 'c/0').write_bytes(imagecodecs.zstd_encode(array.tobytes()))
        self.document = {'schema': 'studio_dataset_read_cases_v1', 'cases': [
            {'id': 'real paths', 'image': str(self.image), 'label': str(self.labels), 'geff': str(self.geff)},
        ]}

    def test_full_pixel_and_geff_reads_are_repeatable_and_leave_inputs_unchanged(self):
        before = {str(p): p.read_bytes() for p in self.root.rglob('*') if p.is_file()}
        expected = verify_dataset_reads(self.document)
        actual = verify_dataset_reads(self.document)
        compare_dataset_reads(expected, actual)
        self.assertEqual(expected['cases'][0]['label']['objects'], 2)
        self.assertEqual(expected['cases'][0]['geff']['nodes'], 2)
        self.assertEqual(expected['cases'][0]['image']['compression'], 5)
        self.assertEqual(before, {str(p): p.read_bytes() for p in self.root.rglob('*') if p.is_file()})

    def test_mismatched_pixels_or_missing_case_cannot_pass(self):
        expected = verify_dataset_reads(self.document)
        for kind in ('pixels', 'case', 'status'):
            actual = copy.deepcopy(expected)
            if kind == 'pixels':
                actual['cases'][0]['image']['sha256'] = 'wrong'
            elif kind == 'case':
                actual['cases'] = []
            else:
                actual['status'] = 'failed'
            with self.assertRaisesRegex(RuntimeError, 'differ'):
                compare_dataset_reads(expected, actual)

    def test_empty_duplicate_and_invalid_cases_fail(self):
        for document in ({}, {'schema': self.document['schema'], 'cases': []},
                         {'schema': self.document['schema'], 'cases': self.document['cases'] * 2},
                         {'schema': self.document['schema'], 'cases': [{'id': 'missing'}]}):
            with self.assertRaises(ValueError):
                verify_dataset_reads(document)

    def test_corrupt_tiff_reports_exact_case_not_success(self):
        self.image.write_bytes(b'broken TIFF')
        with self.assertRaisesRegex(RuntimeError, 'real paths failed'):
            verify_dataset_reads(self.document)

    def test_cli_writes_success_and_failure_reports(self):
        cases = self.root / 'cases.json'
        report = self.root / 'reports/result.json'
        cases.write_text(json.dumps(self.document))
        args = ['--studio-dataset-read-test', '--cases', str(cases), '--report', str(report)]
        self.assertEqual(run_dataset_read_test(args), 0)
        self.image.unlink()
        self.assertEqual(run_dataset_read_test(args), 1)
        self.assertEqual(json.loads(report.read_text())['status'], 'failed')

    def test_cli_requires_explicit_inputs_and_report(self):
        with self.assertRaises(ValueError):
            run_dataset_read_test(['--studio-dataset-read-test'])

    def test_packager_collects_lazy_native_codecs_and_runs_real_read_gate(self):
        root = Path(__file__).resolve().parents[1]
        spec = (root / 'packaging/studio.spec').read_text()
        self.assertIn('collect_submodules("imagecodecs"', spec)
        package = (root / 'scripts/package_studio.py').read_text()
        self.assertIn('verify_codecs()', package)
        self.assertIn('compare_dataset_reads(dataset_baseline, dataset_report)', package)
        self.assertIn('"--studio-dataset-read-test"', package)
        launcher = (root / 'packaging/launcher.py').read_text()
        self.assertIn('origins.update(codecs["module_origins"])', launcher)


if __name__ == '__main__':
    unittest.main()
