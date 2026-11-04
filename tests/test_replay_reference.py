import csv
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from celluniverse_napari_app.replay.replay_reference import discover_reference, REQUESTED_REFERENCE


class ReferenceTests(unittest.TestCase):
    def test_requested_reference_is_provisional_and_prediction_is_excluded(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            folder = root / "config/Cell_Datasets_Ground_Truth/Dr.Pavac's Datasets/Pos1/Human_Annotation"
            folder.mkdir(parents=True)
            for name in (REQUESTED_REFERENCE, "Pos1_PredictedLineage.csv", "f1_32✅Lineage.csv"):
                with (folder/name).open('w', newline='') as stream:
                    writer = csv.writer(stream)
                    writer.writerow(['file', 'nodeId'])
                    for frame in (1, 2):
                        writer.writerow([f'SPIMA_t{frame:03}', f'cell{frame}'])
            trace = SimpleNamespace(frames={i: {'image_path': f'/data/Pos1/SPIMA_t{i:03}.tif'} for i in (1, 2)})
            selected, note = discover_reference(trace, root)
            self.assertEqual(selected.name, REQUESTED_REFERENCE)
            self.assertIn('Provisional', note)
            trace.frames[3] = {'image_path': '/data/Pos1/SPIMA_t003.tif'}
            self.assertIsNone(discover_reference(trace, root))
            trace.frames = {1: {'image_path': '/data/Pos2/SPIMA_t001.tif'}}
            self.assertIsNone(discover_reference(trace, root))

    def test_ambiguous_dataset_is_not_guessed(self):
        trace = SimpleNamespace(frames={1: {'image_path': '/data/Pos1/t001.tif'}, 2: {'image_path': '/data/Pos2/t002.tif'}})
        self.assertIsNone(discover_reference(trace))
