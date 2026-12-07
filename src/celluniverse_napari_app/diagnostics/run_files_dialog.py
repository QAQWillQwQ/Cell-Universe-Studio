"""Browse the outputs of one run without walking its entire calculation tree."""
from collections import defaultdict
import csv
from pathlib import Path

from PyQt5 import QtCore, QtWidgets

from ..runtime.run_layout import RUN_NAMES


# The same descriptions apply to the original layout and its readable names.
OUTPUTS = {
    'accepted': ('Cell annotations', 'Cumulative cell positions, shapes and lineage through each accepted frame.'),
    'result.csv': ('Cell annotations', 'Final cumulative cell annotations delivered when the run finished.'),
    'editor_drafts': ('Manual review', 'Editable copies and CSVs saved while correcting cells or lineage.'),
    'reviews': ('Manual review', 'Records of automatic and manual decisions for individual frames.'),
    'request.json': ('Manual review', 'Frame, cells and candidate CSV associated with the last review request.'),
    'history_sources': ('Manual review', 'Original starting CSVs preserved from earlier runs.'),
    'transitions': ('Frame calculations', 'One folder per new frame, with intermediate predictions, matching and export files.'),
    'interrupted': ('Frame calculations', 'Work stopped before acceptance. These frames are excluded from the accepted CSV.'),
    'engine_unused_delivery': ('Frame calculations', 'Intermediate files exported by the algorithm.'),
    'engine': ('Settings and reproducibility', 'Frozen algorithm code, settings and input references used for this run.'),
    'engine_dispatch.yaml': ('Settings and reproducibility', 'Algorithm settings supplied for this run.'),
    'studio_engine_binding.json': ('Settings and reproducibility', 'Algorithm installation and Python runtime used.'),
    'studio_session_input.json': ('Settings and reproducibility', 'Dataset, TIFF folder, frame range and starting CSV selected at launch.'),
    'session.json': ('Settings and reproducibility', 'Prepared settings and file checksums used to reproduce or resume the run.'),
    'view_settings': ('Settings and reproducibility', 'Display preferences for the synchronized viewer.'),
    'status.json': ('Progress and logs', 'Last reported worker state, stage and frame.'),
    'ledger.json': ('Progress and logs', 'Accepted frames, CSV revisions and checksums used for continuation.'),
    'session.lock': ('Progress and logs', 'Coordinates workers using this run. This file can remain after a worker exits.'),
    'pause_requested.json': ('Progress and logs', 'Record of a request to stop the worker.'),
    'timing': ('Progress and logs', 'Measured time for each algorithm stage, grouped by frame.'),
    'studio_worker.log': ('Progress and logs', 'Chronological messages from the algorithm worker.'),
}
for _key, _name in RUN_NAMES.items():
    if _key in OUTPUTS:
        OUTPUTS[_name] = OUTPUTS[_key]

NESTED = {
    'origin.json': 'Original candidate, review frame and checksum for this editing session.',
    'candidate_copy.csv': 'Starting copy of the candidate annotations before manual edits.',
    'monitor_view.ini': 'Display settings for this editing session.',
    'index.json': 'Recorded stage durations, review time and completion status by frame.',
    'source_snapshot': 'Algorithm source, configuration and executables frozen for this run.',
    'scene_review_sources': 'Source code saved with the scene review for reproducibility.',
    'source_receipt.json': 'Checksums of frozen source, configuration and input files.',
    'plan.json': 'Frozen dataset paths, frame range, algorithm settings and output locations.',
    'evaluation_plan.json': 'Optional comparison inputs for evaluating completed predictions.',
    'dispatch.yaml': 'Algorithm configuration passed to the worker.',
    'worker.log': 'Chronological messages from the frame calculation.',
    'transition_binding.json': 'Frame number and checksum of the accepted CSV that started this calculation.',
    'inputs': 'Calibration files used to export and review the results.',
    'export_calibration.csv': 'CSV format and coordinate calibration used for annotation export.',
    'volume_review_calibration.json': 'Thresholds and reference measurements used to assess unusual cell volumes.',
    'reviewed_inputs': 'Copy of the accepted annotations supplied as the starting point.',
    'boundary': 'Accepted starting cells, preceding lineage and exported cell identities.',
    'seed.json': 'Starting frame and cells read from the accepted CSV.',
    'accepted_history.json': 'Cell records, lineage links and image references for the accepted frames.',
    'export_identity_mapping.json': 'Maps internal tracking IDs to identities used in the exported CSV.',
    'baseline': 'Initial cell detection, tracking and scene review.',
    'segmentation': 'Detected cell bodies and native detector logs by frame.',
    'checkpoints': 'Saved cells and links used to resume the initial tracking stage.',
    'scene_reviews': 'Alternative cell matches examined and the matches selected for each frame.',
    'perturbation_effect': 'How candidate adjustments affected selection for each frame.',
    'trace': 'Detailed tracking events and candidate decisions by frame.',
    'trace_work': 'Temporary files used while writing tracking traces.',
    'primary_attempt': 'Output of the first native detection attempt.',
    'temporal': 'Motion estimates and proposed links between neighboring frames.',
    'registration': 'Estimated image alignment between neighboring frames.',
    'pairs': 'Cell pairs considered between neighboring frames.',
    'affinity': 'Evidence used to score how well cells match.',
    'joint': 'Joint refinement of cell bodies and lineage links.',
    'family': 'Shape and position checks for related cells.',
    'transient': 'Review of short-lived tracks and possible artifacts.',
    'supported': 'Recovery of continuing cells supported by image evidence.',
    'texture': 'Cell shape and position refinements using image texture.',
    'ownership': 'Checks of which cell accounts for each region of image signal.',
    'ownership_evidence.json.gz': 'Compressed record of image ownership checks and corrections.',
    'evidence': 'Combined evidence for the predicted cells and their connections.',
    'anchored_final': 'Final predictions after refining cell locations against the image.',
    'final_volume_review': 'Checks of unusual volume and signal measurements before export.',
    'recorded_boundary_assignments': 'Matching options and solver decisions at the accepted frame boundary.',
    'stages': 'Intermediate results saved after each step of this algorithm stage.',
    'centers': 'Cell center estimates checked against image evidence.',
    'body': 'Image evidence for the presence and shape of cell bodies.',
    'Review_CSV': 'Annotation CSVs prepared for review, with export receipts.',
    'delivered': 'CSV and export receipt delivered by this frame calculation.',
    'lineage.json': 'Predicted cell identities and their links across frames at this stage.',
    'assignment.json': 'Cell matches selected at this step.',
    'detections.json': 'Objects detected in the image before lineage matching.',
    'cells.csv': 'Native detector output with the positions and shapes of detected objects.',
    'native.log': 'Diagnostic messages from the native cell detector.',
    'native_route_receipt.json': 'Detector attempts, selection reason and checksums of the input and result.',
    'parsed_receipt.json': 'Checksums linking the parsed detection output to its image, settings and log.',
    'run_state.json': 'Current stage, completion status and delivered files for this dataset.',
    'command.json': 'Command and arguments used to launch the calculation.',
    'manifest.json': 'Tracking method, input frames and paths to lineage and event outputs.',
    'run_inputs.json': 'Inputs and settings used for the initial tracking calculation.',
    'scene_review_inputs.json': 'Inputs and settings used to compare candidate cell matches.',
    'brightness_config.yaml': 'Detector settings used to identify bright bodies in the TIFF images.',
    'quality_gate.json': 'Checks applied to the results of this algorithm stage.',
    'baseline_quality_gate.json': 'Execution failures, completed comparisons and warnings in the initial tracking stage.',
    'pipeline_quality_gate.json': 'Completion and evidence checks across the workflow before delivery.',
    'prediction_seal.json': 'Checksums identifying the finalized prediction files.',
    'pending_prediction_seal.json': 'Prediction checksums recorded before final validation.',
    'events.jsonl': 'Chronological tracking events, one record per line.',
    'timing': 'Step durations and activity measurements for this calculation.',
    'timing_events.jsonl': 'Start, completion and duration measurements recorded by the timer.',
    'timing_live.json': 'Timing measurements collected so far.',
    'timing_summary.json': 'Stage durations for the finished calculation.',
    'live_activity.json': 'Most recent operation reported by this calculation.',
}

PATH_ROLE = QtCore.Qt.UserRole
DIRECTORY_ROLE = PATH_ROLE + 1
ANNOTATION_ROLE = PATH_ROLE + 2


def _entries(directory):
    return sorted(((p, p.is_dir() and not p.is_symlink()) for p in directory.iterdir()
                   if not p.name.startswith('._') and p.name != '.DS_Store'),
                  key=lambda entry: (not entry[1], entry[0].name.casefold()))


def _has_cell_columns(path):
    from ..editor.initial_state_tool import resolve_csv_columns
    with path.open(encoding='utf-8-sig', newline='') as stream:
        columns = resolve_csv_columns(next(csv.reader(stream), []))
    return {'x', 'y'}.issubset(columns) and bool({'z', 'z_raw', 'z_scaled'}.intersection(columns))


def _purpose(path, folder, category):
    name = path.name
    parent = path.parent.name
    suffix = path.suffix.lower()
    if name in NESTED:
        return NESTED[name]
    if 'source_snapshot' in path.parts or 'scene_review_sources' in path.parts:
        if folder:
            return 'Frozen algorithm resources used to reproduce this calculation.'
        if suffix == '.py':
            return 'Frozen Python source for this part of the algorithm.'
        if suffix in {'.yaml', '.yml', '.json'}:
            return 'Frozen settings or reference data used by the algorithm.'
        return 'Frozen algorithm resource used for this calculation.'
    if category == 'Manual review':
        if name.endswith('.intent.json'):
            return 'Proposed decision written before the accepted CSV is committed.'
        if suffix == '.json' and parent in {'reviews', RUN_NAMES['reviews']}:
            return 'Frame review request and acceptance record, including the accepted CSV and its checksum.'
        if suffix == '.csv':
            return 'Cell annotations saved for review, correction or continuation.'
        if folder and name.startswith('paused_f') and name[8:].isdigit():
            return f'Manual edits started after pausing at frame {int(name[8:])}.'
        if folder:
            return 'Files belonging to this review or saved editing session.'
    if category == 'Cell annotations' and suffix == '.csv':
        return 'Cumulative cell annotations.'
    if name.startswith('timing_summary_') and suffix == '.json':
        return 'Stage durations saved for this particular execution.'
    if name.endswith('.review.json'):
        return 'Export receipt identifying the annotation CSV, its sources and checksums.'
    if name.startswith('reviewed_boundary_linkage_') and name.endswith('.json.gz'):
        return 'Compressed record of candidate links, solver outcome and chosen cell matches.'
    if name.endswith('.jsonl.gz') and parent == 'trace':
        return 'Compressed event trace of candidate and tracking decisions for this frame.'
    if 'final_volume_review' in path.parts:
        if folder:
            return 'Measurements and completion receipt for this volume review attempt.'
        if name == 'receipt.json':
            return 'Final volume review outcome with the source, policy and prediction checksums.'
        if suffix == '.json':
            return 'Volume and signal comparisons, flagged objects and review outcome for this frame.'
    if folder and name.startswith('f') and name[1:].isdigit():
        return f'{NESTED.get(parent, "Calculation files")} · Frame {int(name[1:])}'
    if folder and parent in {'interrupted', RUN_NAMES['interrupted']}:
        return 'Work saved when this frame was interrupted before acceptance.'
    if parent == 'reviewed_inputs' and suffix == '.csv':
        return 'Accepted annotations used to start this calculation.'
    if parent in {'Review_CSV', 'delivered'} and suffix == '.csv':
        return 'Cell geometry and lineage predictions exported for review.'
    if suffix == '.json' and parent in NESTED and path.stem.startswith('f') and path.stem[1:].isdigit():
        return NESTED[parent]
    if suffix == '.json' and ('stages' in path.parts or parent == 'temporal'):
        return f'Saved result and execution record for the {path.stem.replace("_", " ")} step.'
    if category == 'Frame calculations' and folder and parent.startswith('f') and parent[1:].isdigit():
        return f'Intermediate calculations and predictions for dataset {name}.'
    return ""


class RunFilesDialog(QtWidgets.QDialog):
    edit_csv_requested = QtCore.pyqtSignal(str)

    def __init__(self, history_dialog):
        super().__init__(history_dialog)
        self.browser = history_dialog
        self.resize(940, 580)
        self._generation = 0
        self.record = None
        layout = QtWidgets.QVBoxLayout(self)
        self.origin = QtWidgets.QLabel()
        self.origin.setTextFormat(QtCore.Qt.PlainText)
        self.origin.setWordWrap(True)
        self.origin.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
        layout.addWidget(self.origin)
        self.tree = QtWidgets.QTreeWidget()
        self.tree.setHeaderLabels(['File or folder', 'Purpose'])
        self.tree.setColumnWidth(0, 340)
        self.tree.setUniformRowHeights(True)
        self.tree.setAccessibleName('Run files by purpose')
        layout.addWidget(self.tree)
        self.path_label = QtWidgets.QLabel()
        self.path_label.setWordWrap(True)
        self.path_label.setTextFormat(QtCore.Qt.PlainText)
        self.path_label.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
        layout.addWidget(self.path_label)
        bar = QtWidgets.QHBoxLayout()
        self.edit_button = QtWidgets.QPushButton('Open in Cell Initializer')
        self.open_button = QtWidgets.QPushButton('Open file or folder')
        self.reveal_button = QtWidgets.QPushButton(history_dialog.reveal_button.text())
        for button in (self.edit_button, self.open_button, self.reveal_button):
            bar.addWidget(button)
        bar.addStretch()
        layout.addLayout(bar)
        self.edit_button.clicked.connect(self._edit)
        self.open_button.clicked.connect(lambda: self._open(False))
        self.reveal_button.clicked.connect(lambda: self._open(True))
        self.tree.itemSelectionChanged.connect(self._selected)
        self.tree.itemExpanded.connect(self._expand)

    def present(self, record):
        self._generation += 1
        generation = self._generation
        self.record = record
        self.setWindowTitle(f'{record.dataset} · Run files')
        lines = [f'{record.start_kind} · Start frame {record.start} · Saved through {record.accepted if record.accepted is not None else "—"}']
        if record.parent_run:
            lines.append(f'Previous run  {record.parent_run}')
        if record.source:
            lines.append(f'Starting CSV  {record.source}')
        if record.manual_reviews:
            lines.append('Manual review accepted at frames  ' + ', '.join(map(str, record.manual_reviews)))
        self.origin.setText('\n'.join(lines))
        self.tree.clear()
        self._selected()
        self.path_label.setText('Loading run files…')
        self.show()
        self.raise_()
        self.activateWindow()

        def display(result, error):
            if generation != self._generation:
                return
            if error:
                self.path_label.setText(error)
                return
            files, entries = result
            groups = defaultdict(list)
            for item in files:
                if item.path.suffix.lower() == '.csv' and item.label not in {'Accepted CSV', 'Draft copy'}:
                    groups['Key CSV files'].append((item.path, item.label, False, True))
            for path, folder in entries:
                category, purpose = OUTPUTS.get(path.name, ('Other files', ''))
                groups[category].append((path, purpose, folder, False))
            first = None
            for category in ('Key CSV files', 'Cell annotations', 'Manual review', 'Frame calculations',
                             'Settings and reproducibility', 'Progress and logs', 'Other files'):
                if not groups[category]:
                    continue
                group = QtWidgets.QTreeWidgetItem(self.tree, [category])
                for path, purpose, directory, annotation in groups[category]:
                    child = self._item(group, path, purpose, directory, annotation)
                    if first is None:
                        first = child
                group.setExpanded(category == 'Key CSV files')
            self.tree.setCurrentItem(first)
            self._selected()

        self.browser._run_action('run details', lambda: (self.browser.history.files(record), _entries(record.path)), display)

    def _item(self, parent, path, purpose, folder, annotation):
        name = path.name
        if path.parent == self.record.path and name in RUN_NAMES:
            name = f'{RUN_NAMES[name]} ({name})'
        item = QtWidgets.QTreeWidgetItem(parent, [name, purpose])
        item.setData(0, PATH_ROLE, str(path))
        item.setData(0, DIRECTORY_ROLE, folder)
        if annotation:
            item.setData(0, ANNOTATION_ROLE, True)
        item.setToolTip(0, str(path))
        item.setToolTip(1, purpose)
        if folder:
            item.setChildIndicatorPolicy(QtWidgets.QTreeWidgetItem.ShowIndicator)
        return item

    def _expand(self, item):
        if not item.data(0, DIRECTORY_ROLE) or item.childCount():
            return
        path = Path(item.data(0, PATH_ROLE))
        generation = self._generation
        group = item
        while group.parent() is not None:
            group = group.parent()
        category = group.text(0)

        def display(entries, error):
            if generation != self._generation:
                return
            if error:
                self.path_label.setText(error)
                return
            item.setChildIndicatorPolicy(QtWidgets.QTreeWidgetItem.DontShowIndicatorWhenChildless)
            for child, directory in entries:
                self._item(item, child, _purpose(child, directory, category), directory, False)

        self.browser._run_action(('directory', str(path)), lambda: _entries(path), display)

    def _selection(self):
        item = self.tree.currentItem()
        value = item.data(0, PATH_ROLE) if item else None
        return Path(value) if value else None

    def _selected(self):
        path = self._selection()
        self.path_label.setText(str(path or self.record.path) if self.record else '')
        self.open_button.setEnabled(path is not None)
        self.reveal_button.setEnabled(path is not None)
        item = self.tree.currentItem()
        is_csv = bool(path and path.suffix.lower() == '.csv' and not item.data(0, DIRECTORY_ROLE))
        known = item.data(0, ANNOTATION_ROLE) if is_csv else False
        self.edit_button.setEnabled(known is True)
        self.edit_button.setToolTip('Open cell annotations with their matching TIFF images')
        if is_csv and known is None:
            generation = self._generation
            def checked(value, error):
                if generation == self._generation:
                    item.setData(0, ANNOTATION_ROLE, bool(value))
                    if self.tree.currentItem() is item:
                        self.edit_button.setEnabled(bool(value))
                        if error:
                            self.path_label.setText(f'{path}\n{error}')
            self.browser._run_action('check annotation', lambda: _has_cell_columns(path), checked)

    def _edit(self):
        path = self._selection()
        if path and path.suffix.lower() == '.csv':
            self.edit_csv_requested.emit(str(path))

    def _open(self, reveal):
        from .run_history_dialog import _open_path
        path = self._selection()
        if path:
            try:
                _open_path(path, reveal)
            except OSError as exc:
                QtWidgets.QMessageBox.warning(self, 'Output unavailable', str(exc))
