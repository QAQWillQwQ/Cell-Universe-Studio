"""Reusable controls must not import or fork the editor's workspace state."""
import os
from pathlib import Path
import subprocess
import sys


def test_controls_load_without_editor_and_old_editor_imports_share_the_objects():
    source_root = Path(__file__).resolve().parents[1] / "src"
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    env["PYTHONPATH"] = str(source_root) + os.pathsep + env.get("PYTHONPATH", "")
    result = subprocess.run(
        [sys.executable, "-B", "-c", """
import importlib
import sys

prefix = 'celluniverse_napari_app.'
widgets = {
    'value_controls': ('WheelSafeSpinBox', 'WheelSafeDoubleSpinBox',
        'WheelSafeSlider', 'WheelSafeComboBox', 'ConfigHistoryComboBox',
        'DatasetContrastRangeSlider', 'DatasetGammaSlider',
        'MeasuredIntegerSlider', 'LiquidDisplayToggle', 'DisplayColorSwatchButton'),
    'sequence_controls': ('SequenceStepButton', 'SequencePlayButton',
        'SequenceTimelineSlider', 'SliceTimelineSlider'),
    'viewer_controls': ('GuardedHorizontalRow', 'CollapsibleSection',
        'PanelHeightResizeHandle', 'ViewerHostFrame', 'DimensionModeToolButton',
        'FullscreenToolButton', 'CameraViewToolButton', 'NapariToolsButton',
        'DiagnosticModeToolButton', 'OverlayVisibilityButton', 'NewViewerToolButton'),
}
modules = {name: importlib.import_module(prefix + 'ui.' + name) for name in widgets}
assert prefix + 'editor.initial_state_tool' not in sys.modules
assert 'napari' not in sys.modules
editor = importlib.import_module(prefix + 'editor.initial_state_tool')
public = importlib.import_module(prefix + 'initial_state_tool')
for module, names in widgets.items():
    for name in names:
        assert getattr(editor, name) is getattr(modules[module], name), name
        assert getattr(public, name) is getattr(modules[module], name), name
"""],
        env=env, text=True, capture_output=True, timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr
