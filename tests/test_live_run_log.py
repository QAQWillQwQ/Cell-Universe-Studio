import os

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

from PyQt5 import QtCore, QtWidgets

from celluniverse_napari_app.diagnostics.live_run_log import LiveRunLog
from celluniverse_napari_app.runtime import assisted_log


def test_frame_log_bytes_across_polls_and_terminal_tail(tmp_path, monkeypatch):
    monkeypatch.setattr(assisted_log, 'READ_SIZE', 32)
    session = tmp_path / 'studio_worker.log'
    frame = tmp_path / 'transitions/f0061/worker.log'
    frame.parent.mkdir(parents=True)
    frame.write_bytes('start\n'.encode() + ('x' * 24 + '细胞\nend').encode())
    session.write_text('supervisor\n')
    reader = assisted_log.RunLogReader(tmp_path, recent=False)
    first, more = reader.read(frame, False)
    assert '[Session] supervisor' in first and '[f0061] start' in first and more
    second, more = reader.read(frame, False)
    assert '细胞' in second and not more
    next_frame = frame.parent.parent / 'f0062/worker.log'
    next_frame.parent.mkdir()
    next_frame.write_text('next\n')
    text, _ = reader.read(next_frame, False)
    assert '[f0061] end' in text and '[f0062] next' in text
    assert reader.read(next_frame, True) == ('', False)
    session.write_bytes(b'short')
    assert reader.read(next_frame, True) == ('[Session] short', False)


def test_fullscreen_keeps_one_live_bounded_editor_and_reading_position():
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    log = LiveRunLog()
    log.resize(600, 220)
    log.show()
    app.processEvents()
    log.append('\n'.join(f'event {n}' for n in range(1100)))
    log._flush()
    assert log.editor.blockCount() == 1000
    log.open_fullscreen()
    app.processEvents()
    assert log.dialog.isFullScreen() and not log.dialog.isModal()
    assert log.editor.window() is log.dialog
    bar = log.editor.verticalScrollBar()
    bar.setValue(100)
    log.append('event 1100')
    log._flush()
    assert log.editor.toPlainText().endswith('event 1100')
    assert bar.value() < bar.maximum()
    log.dialog.reject()
    app.processEvents()
    assert log.dialog is None and log.editor.parentWidget() is log.body
    assert log.editor.blockCount() == 1000
    log.close()
    log.deleteLater()
    app.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)


def test_log_burst_yields_between_document_updates():
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    log = LiveRunLog()
    entries = ['row %04d ' % i + 'x' * 256 for i in range(210)]
    log.append('\n'.join(entries))
    log._flush()
    assert log._pending and entries[-1] not in log.editor.toPlainText()
    while log._pending:
        log._flush()
    assert log.editor.toPlainText().splitlines() == entries
    log.deleteLater()
    app.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)


def test_controller_poll_streams_frame_and_supervisor_without_another_status_tick(tmp_path, monkeypatch):
    from PyQt5 import QtTest
    from celluniverse_napari_app.runtime.assisted_run_controller import AssistedRunController

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    monkeypatch.setattr(assisted_log, 'READ_SIZE', 64)
    controller = AssistedRunController()
    controller.session_dir = tmp_path
    controller._log_tail.reset(tmp_path)
    frame = tmp_path / 'transitions/f0001/worker.log'
    frame.parent.mkdir(parents=True)
    frame.write_text('tracking\n' * 20 + 'last record')
    (tmp_path / 'studio_worker.log').write_text('supervisor ready\n')
    import json
    (tmp_path / 'status.json').write_text(json.dumps({
        'state': 'completed', 'frame': 1, 'start': 1, 'end': 1, 'worker_log': str(frame)}))
    lines = []
    controller.log_line.connect(lines.append)
    controller.poll()
    clock = QtCore.QElapsedTimer()
    clock.start()
    while 'last record' not in '\n'.join(lines) and clock.elapsed() < 2000:
        QtTest.QTest.qWait(10)
    output = '\n'.join(lines)
    assert output.count('tracking') == 20
    assert '[Session] supervisor ready' in output and 'last record' in output
    assert not controller._timer.isActive()
