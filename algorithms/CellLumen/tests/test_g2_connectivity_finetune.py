"""Synthetic warm-start safety, real optimizer parity and exact CLI restart.

No real training dataset is opened. The synthetic epoch100 fixture is only a
schema fixture; it makes no claim that its random weights were trained.
"""
from copy import deepcopy
import os
from pathlib import Path
import subprocess
import sys
import unittest

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'scripts'))
sys.path.insert(0, str(ROOT/'tests'))
import test_g2_uncapped_training as fixtures
from test_g2_uncapped_training import write_json, read_json
from train_g2_recall_model import ARCHITECTURE, DEFAULT_RUNTIME, sha
from train_g2_uncapped_model import monolithic_backward, numeric_frame
from finetune_g2_connectivity import monolithic_connectivity_backward
sys.path.insert(0, str(DEFAULT_RUNTIME))
from cell_lumen_selection_v2.model import SelectionModel

DRIVER = ROOT/'scripts/finetune_g2_connectivity.py'


class ConnectivityFinetuneTests(unittest.TestCase):
    # Reuse fixture construction and real FIFO interruption without inheriting
    # old trainer test cases or modifying the frozen trainer's implementation.
    make_frame = fixtures.UncappedTrainingTests.make_frame
    seal_manifests = fixtures.UncappedTrainingTests.seal_manifests
    checkpoint = fixtures.UncappedTrainingTests.checkpoint
    assert_nested_equal = fixtures.UncappedTrainingTests.assert_nested_equal
    assert_training_state_equal = fixtures.UncappedTrainingTests.assert_training_state_equal
    interrupted_after_one_frame = fixtures.UncappedTrainingTests.interrupted_after_one_frame

    def setUp(self):
        fixtures.UncappedTrainingTests.setUp(self)
        torch.set_num_threads(1)
        self.initializer_dir = self.directory/'original'
        self.initializer_dir.mkdir()
        self.initializer_path = self.initializer_dir/'epoch_100.pt'
        self.original_path = self.initializer_dir/'protocol.json'
        self.extra_source = self.directory/'original_science.py'
        self.extra_source.write_text('# synthetic source fixture\n')
        sources = [ROOT/'scripts'/name for name in (
            'train_g2_uncapped_model.py', 'train_g2_recall_model.py', 'g2_numeric_feature_store.py')]
        sources += [DEFAULT_RUNTIME/'cell_lumen_selection_v2'/name for name in ('model.py', 'decode.py')]
        sources.append(self.extra_source)
        self.original = dict(schema='g2_uncapped_training_v1', architecture=ARCHITECTURE,
            model_variant='g2', feature_names=self.names, training_frame_keys=self.keys,
            source_hashes={str(path.resolve()): sha(path) for path in sources},
            normalizer_sha256=sha(self.normalizer_path), run_kind='primary', planned_epochs=100,
            decoder_changed=False, production_eligible=False,
            input_manifest_sha256=sha(self.inputs_path), target_manifest_sha256=sha(self.targets_path),
            reference_protocol_sha256=sha(self.reference_path))
        write_json(self.original_path, self.original)
        torch.manual_seed(28)
        model = SelectionModel(**ARCHITECTURE)
        # Positive output heads exercise a nonempty connectivity plan reliably.
        with torch.no_grad():
            for head in ('selection', 'affinity', 'ownership'):
                list(getattr(model, head).modules())[-1].bias.fill_(1.)
        self.initializer = dict(schema='g2_uncapped_recall_checkpoint_v1',
            state_dict=model.state_dict(), protocol_sha256=sha(self.original_path),
            history=[dict(epoch=e) for e in range(1, 101)], next_epoch=101, next_frame_index=0,
            permutation=[], epoch_losses=[], **{key: self.original[key] for key in (
                'architecture', 'model_variant', 'feature_names', 'training_frame_keys',
                'normalizer_sha256', 'source_hashes')})
        torch.save(self.initializer, self.initializer_path)
        self.initializer_sha = sha(self.initializer_path)

    def command(self, out, variant='connectivity', *, primary=False, resume=False):
        command = [sys.executable, str(DRIVER), '--inputs', str(self.inputs_path),
            '--targets', str(self.targets_path), '--normalizer', str(self.normalizer_path),
            '--reference-protocol', str(self.reference_path), '--out', str(out),
            '--runtime-root', str(DEFAULT_RUNTIME), '--initializer', str(self.initializer_path),
            '--initializer-sha256', self.initializer_sha, '--arm', variant,
            '--run-kind', 'primary' if primary else 'benchmark', '--epochs', '10' if primary else '2']
        if resume:
            command.append('--resume')
        return command

    def cli(self, out, variant='connectivity', *, primary=False, resume=False, error=None):
        result = subprocess.run(self.command(out, variant, primary=primary, resume=resume),
                                capture_output=True, text=True, timeout=60)
        details = result.stdout+'\n'+result.stderr
        if error:
            self.assertNotEqual(result.returncode, 0, details)
            self.assertIn(error, details)
        else:
            self.assertEqual(result.returncode, 0, details)
        return result

    def new_model(self):
        model = SelectionModel(**ARCHITECTURE)
        model.load_state_dict(self.initializer['state_dict'])
        for name, parameter in model.named_parameters():
            if name.startswith(('foreground.', 'residual.', 'quality.')):
                parameter.requires_grad_(False)
        return model

    def sample(self):
        return numeric_frame(self.inputs['frames'][0], self.targets['frames'][0],
                             self.normalizer, self.names)

    def test_control_gradients_and_adamw_exactly_match_original_bce(self):
        before, control = self.new_model(), self.new_model()
        old = monolithic_backward(before, self.sample())
        new = monolithic_connectivity_backward(control, self.sample(), 0.)
        self.assertEqual(old, {key: new[key] for key in old})
        for first, second in zip(before.parameters(), control.parameters()):
            if first.grad is None:
                self.assertIsNone(second.grad)
            else:
                self.assertTrue(torch.equal(first.grad, second.grad))
        optimizers = [torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
            lr=.001, weight_decay=.0001) for model in (before, control)]
        for optimizer in optimizers:
            optimizer.step()
        self.assert_nested_equal(before.state_dict(), control.state_dict())
        self.assert_nested_equal(optimizers[0].state_dict(), optimizers[1].state_dict())

    def test_ignored_bridge_gets_only_connectivity_relation_gradient(self):
        class Scores(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.selection = torch.nn.Parameter(torch.tensor([1., 1., 1.]))
                self.affinity = torch.nn.Parameter(torch.tensor([3., 2.]))
                self.ownership = torch.nn.Parameter(torch.tensor([4., 4.]))

            def forward(self, *args):
                return dict(selection=self.selection, affinity=self.affinity, ownership=self.ownership)

        endpoints = np.array([[0, 1], [1, 2]], np.int64)
        sample = dict(nodes=torch.zeros(3, 27), frame=torch.zeros(19), endpoints=endpoints,
            owner=np.array([1, -1, 2], np.int32), instances=2,
            labels=np.full((2, 2), -1, np.int8), weights=np.zeros((2, 2), np.float32),
            chunks=lambda: iter([(0, torch.from_numpy(endpoints), torch.zeros(2, 156))]))
        control, connectivity = Scores(), Scores()
        monolithic_connectivity_backward(control, sample, 0.)
        result = monolithic_connectivity_backward(connectivity, sample, 1.)
        self.assertEqual(result['connectivity_pairs'], 1)
        self.assertTrue(torch.equal(control.selection.grad, connectivity.selection.grad))
        self.assertEqual(float(control.selection.grad[1]), 0.)
        self.assertEqual(float(connectivity.affinity.grad[0]), 0.)
        self.assertGreater(float(connectivity.affinity.grad[1]), 0.)
        self.assertIsNone(control.affinity.grad)
        self.assertEqual(float(connectivity.ownership.grad.abs().sum()), 0.)

    def test_empty_connectivity_is_bit_exact_noop(self):
        control, connectivity = self.new_model(), self.new_model()
        with torch.no_grad():
            for model in (control, connectivity):
                list(model.selection.modules())[-1].bias.fill_(-100.)
        # No supervised relations either: this also tests None-versus-zero
        # gradients, which change AdamW weight decay even with a zero loss.
        sample = self.sample()
        sample['labels'].fill(-1)
        sample['weights'].fill(0.)
        first = monolithic_connectivity_backward(control, sample, 0.)
        second = monolithic_connectivity_backward(connectivity, sample, 1.)
        self.assertEqual(first, second)
        for a, b in zip(control.parameters(), connectivity.parameters()):
            if a.grad is None:
                self.assertIsNone(b.grad)
            else:
                self.assertTrue(torch.equal(a.grad, b.grad))
        optimizers = [torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
            lr=.001, weight_decay=.0001) for model in (control, connectivity)]
        for optimizer in optimizers:
            optimizer.step()
        self.assert_nested_equal(control.state_dict(), connectivity.state_dict())
        self.assert_nested_equal(optimizers[0].state_dict(), optimizers[1].state_dict())

    def test_control_and_connectivity_share_fresh_optimizer_and_permutations(self):
        orders = []
        for arm in ('control', 'connectivity'):
            out = self.directory/arm
            out.mkdir()
            (out/'STOP_REQUESTED').touch()
            self.cli(out, arm)
            initial = self.checkpoint(out)
            self.assertEqual(initial['optimizer_state_dict']['state'], {})
            self.assert_nested_equal(initial['state_dict'], self.initializer['state_dict'])
            orders.append(initial['permutation'])
            (out/'STOP_REQUESTED').unlink()
            self.cli(out, arm, resume=True)
            protocol = read_json(out/'protocol.json')
            self.assertEqual(protocol['optimizer']['initialization'], 'RESET')
            self.assertEqual(protocol['original_epochs'], 100)
            self.assertEqual(protocol['target_manifest_sha256'], self.original['target_manifest_sha256'])
            self.assertFalse(protocol['production_eligible'])
            orders.append([[row['key'] for row in read_json(out/f'epoch_{e:03}_frames.json')]
                           for e in (1, 2)])
        self.assertEqual(orders[0], orders[2])
        self.assertEqual(orders[1], orders[3])

    @unittest.skipUnless(hasattr(os, 'mkfifo'), 'POSIX FIFO needed for deterministic interruption')
    def test_complete_cli_resume_is_bit_exact_and_repairs_endpoint(self):
        fixtures.UncappedTrainingTests.check_restart(self, 'connectivity')

    def test_interrupted_initialization_recovers_without_resetting_progress(self):
        continuous = self.directory/'initialization_continuous'
        self.cli(continuous)
        expected = self.checkpoint(continuous)
        for stage in ('before_protocol', 'after_protocol', 'normalizer', 'source_snapshot',
                      'latest_tmp', 'checkpoint_marker'):
            with self.subTest(stage=stage):
                out = self.directory/('interrupted_'+stage)
                # Kill an actual runner process at each publication boundary.
                # Only fault injection is patched; scientific code is unchanged.
                code = ('import os, sys\n'
                    f'sys.path.insert(0, {str(ROOT/"scripts")!r})\n'
                    'from pathlib import Path\n'
                    'import finetune_g2_connectivity as driver\n'
                    f'stage = {stage!r}\n'
                    'original_dump = driver.dump\n'
                    'def interrupted_dump(path, value):\n'
                    '    path = Path(path)\n'
                    '    if stage == "before_protocol" and path.name == "protocol.json": os._exit(73)\n'
                    '    if stage == "checkpoint_marker" and value.get("status") == "checkpoint_published": os._exit(73)\n'
                    '    original_dump(path, value)\n'
                    '    if stage == "after_protocol" and path.name == "protocol.json": os._exit(73)\n'
                    'driver.dump = interrupted_dump\n'
                    'original_snapshot = driver.atomic_snapshot\n'
                    'def interrupted_snapshot(source, destination):\n'
                    '    destination = Path(destination)\n'
                    '    if (stage == "normalizer" and destination.name == "normalizer.json") or (stage == "source_snapshot" and destination.parent.name == "source_snapshot"):\n'
                    '        destination.with_name(destination.name + ".tmp").write_bytes(b"partial copy")\n'
                    '        os._exit(73)\n'
                    '    original_snapshot(source, destination)\n'
                    'driver.atomic_snapshot = interrupted_snapshot\n'
                    'original_save = driver.torch.save\n'
                    'def interrupted_save(value, path):\n'
                    '    original_save(value, path)\n'
                    '    if stage == "latest_tmp" and Path(path).name == "latest.pt.tmp": os._exit(73)\n'
                    'driver.torch.save = interrupted_save\n'
                    f'sys.argv = {self.command(out)[1:]!r}\n'
                    'driver.main()\n')
                result = subprocess.run([sys.executable, '-c', code], capture_output=True,
                                        text=True, timeout=60)
                self.assertEqual(result.returncode, 73, result.stdout+result.stderr)
                self.assertEqual(read_json(out/'initialization.json')['status'], 'initializing')
                self.assertEqual((out/'latest.pt').exists(), stage == 'checkpoint_marker')
                self.cli(out, resume=True)
                self.assert_training_state_equal(expected, self.checkpoint(out))
                self.assertEqual(sha(out/'normalizer.json'), sha(self.normalizer_path))
                protocol = read_json(out/'protocol.json')
                for index, (path, digest) in enumerate(sorted(protocol['source_hashes'].items())):
                    self.assertEqual(sha(out/'source_snapshot'/f'{index:02}_{Path(path).name}'), digest)
                self.assertEqual(read_json(out/'initialization.json')['status'], 'checkpoint_published')
        # Losing a checkpoint after training must never become a fresh run.
        (continuous/'latest.pt').unlink()
        self.cli(continuous, resume=True, error='refusing to reset')
        self.assertFalse((continuous/'latest.pt').exists())

    def test_heldout_and_partial_primary_scopes_rejected(self):
        self.cli(self.directory/'primary', primary=True, error='exactly the original75')
        self.inputs['frames'][1]['key'] = 'pos2_f002'
        self.targets['frames'][1]['key'] = 'pos2_f002'
        self.seal_manifests()
        self.cli(self.directory/'heldout', error='Non-training position in input cache')

    def test_initializer_and_original_source_tampering_rejected(self):
        self.extra_source.write_text('# changed\n')
        self.cli(self.directory/'changed_source', error='Initializer source changed')
        self.initializer_path.write_bytes(self.initializer_path.read_bytes()+b'changed')
        self.cli(self.directory/'changed_initializer', error='Initializer SHA256 differs')

    def test_changed_manifest_and_target_bytes_rejected(self):
        target_path = Path(self.targets['frames'][0]['targets_npz'])
        original_bytes = target_path.read_bytes()
        target_path.write_bytes(original_bytes+b'changed')
        self.cli(self.directory/'changed_target', error='Changed target array')
        target_path.write_bytes(original_bytes)
        self.targets['diagnostic'] = 'changed'
        self.seal_manifests()
        self.cli(self.directory/'changed_manifest', error='Original data binding differs')

    def test_training_sources_bound_across_resume(self):
        out = self.directory/'resume_source'
        out.mkdir()
        (out/'STOP_REQUESTED').touch()
        self.cli(out)
        self.extra_source.write_text('# changed after snapshot\n')
        self.cli(out, resume=True, error='Initializer source changed')

    def test_output_cannot_touch_initializer_or_runtime(self):
        self.cli(self.initializer_dir/'experiment', error='cannot replace stable runtime/config or initializer folder')
        self.cli(DEFAULT_RUNTIME/'experiment', error='cannot replace stable runtime/config or initializer folder')

    def test_exact_read_guard_denies_undeclared_images_and_labels(self):
        forbidden = [self.directory/name for name in ('heldout.tif', 'heldout.csv', 'heldout.npz')]
        for path in forbidden:
            path.write_bytes(b'heldout fixture')
        code = ('import sys\n'
                f'sys.path.insert(0, {str(ROOT/"scripts")!r})\n'
                'from train_g2_uncapped_model import install_training_read_guard\n'
                'reads, denied, allowed = install_training_read_guard([])\n'
                f'paths = {[str(path) for path in forbidden]!r}\n'
                'for path in paths:\n'
                '    try:\n'
                '        open(path, "rb").read()\n'
                '    except RuntimeError as error:\n'
                '        assert "Undeclared training data read" in str(error)\n'
                '    else:\n'
                '        raise AssertionError("Guard accepted heldout data")\n'
                'assert not reads and denied == paths\n')
        result = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stdout+result.stderr)

    def test_unchanged_predictor_accepts_benchmark_and_rejects_heldout(self):
        from predict_g2_uncapped_model import validate_checkpoint
        out = self.directory/'replay'
        self.cli(out)
        checkpoint = self.checkpoint(out)
        protocol = read_json(out/'protocol.json')
        manifest = dict(feature_names=self.names, selected_keys=self.keys)
        args = (checkpoint, protocol, self.reference, self.normalizer, manifest,
                sha(out/'protocol.json'), sha(self.normalizer_path), sha(self.reference_path), 'benchmark')
        self.assertEqual(validate_checkpoint(*args), 2)
        manifest['selected_keys'] = ['pos2_f002']
        with self.assertRaisesRegex(ValueError, 'restricted to its declared training frames'):
            validate_checkpoint(*args)


if __name__ == '__main__':
    unittest.main()
