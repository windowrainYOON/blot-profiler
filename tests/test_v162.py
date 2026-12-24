"""1.6.2: save location asked after opening, the recovery record, recovery after a crash."""
import os
import subprocess
import sys

import synth


def _window(tmp_path, name="blot.tif"):
    from PySide6 import QtWidgets
    import tifffile
    from blot_profiler import gui

    app = QtWidgets.QApplication.instance() or gui.App([])  # noqa: F841
    raw, _ = synth.chemi_blot()
    path = str(tmp_path / name)
    tifffile.imwrite(path, raw)
    w = gui.MainWindow()
    w.resize(1280, 800)
    w.show()
    w.ask_marker.setChecked(False)
    w.load_image(path)
    w.detect(auto=True)
    return w, path


def test_record_follows_unsaved_work(tmp_path):
    w, _ = _window(tmp_path)
    w._tick()
    assert w._rec.exists and os.path.isfile(w._rec.path)  # never saved: recorded
    assert w.save_box.isVisible() and not w.files_hint.isVisible()
    assert "저장 안 한 변경" in w.save_box.state.text()
    p = str(tmp_path / "work.blotproj")
    assert w._save_to(p)
    assert not w._rec.exists and not os.path.exists(w._rec.path)  # saved, nothing changed: dropped
    assert "모두 저장됨" in w.save_box.state.text()
    w.sens.setValue(w.sens.value() + 0.3)
    w._tick()
    assert w._rec.exists and w._rec_changes == 1
    import json
    with open(w._rec.path, encoding="utf-8") as f:
        rec = json.load(f)
    assert rec["meta"]["project_path"] == p and rec["project"]["detect"]["sensitivity"] == w.sens.value()
    w.sens.setValue(w.sens.value() - 0.3)  # back to what was saved: no record needed
    w._tick()
    assert not w._rec.exists
    w.sens.setValue(w.sens.value() + 0.3)
    w._tick()
    w._rec.close()


def test_close_discards_record(tmp_path, monkeypatch):
    from PySide6 import QtWidgets
    w, _ = _window(tmp_path)
    w._tick()
    path = w._rec.path
    assert os.path.exists(path)
    monkeypatch.setattr(QtWidgets.QMessageBox, "question", staticmethod(lambda *a, **k: QtWidgets.QMessageBox.Discard))
    w.close()
    assert not os.path.exists(path)


def test_left_record_of_a_dead_process(tmp_path):
    from blot_profiler import recovery
    base = str(tmp_path / "Recovery")
    code = ("import os,sys; sys.path.insert(0, %r); from blot_profiler import recovery; "
            "r = recovery.Recorder(%r); r.write({'images': []}, {'project_path': None, 'changes': 3, 'images': ['a.tif']}); "
            "os._exit(0)") % (os.path.dirname(os.path.dirname(os.path.abspath(recovery.__file__))), base)
    subprocess.run([sys.executable, "-c", code], check=True)
    left = recovery.left_records(base)
    assert len(left) == 1 and left[0].meta["changes"] == 3
    left[0].release()
    # a running window's record is not offered
    live = recovery.Recorder(base)
    live.write({"images": []}, {})
    left = recovery.left_records(base)
    assert [r.path for r in left] != [] and live.path not in [r.path for r in left]
    for r in left:
        r.remove()
    live.close()
    assert recovery.left_records(base) == []


def test_restore_after_crash(tmp_path):
    from blot_profiler import gui, recovery
    w, _ = _window(tmp_path)
    p = str(tmp_path / "work.blotproj")
    w._save_to(p)
    w.sens.setValue(1.7)
    w.doc.analysis.ensure_lane_labels()
    w._tick()
    rec_path = w._rec.path
    w._rec.lock.unlock()  # as if the app had died: the lock is free, the record stays
    w._rec.lock = None
    left = [r for r in recovery.left_records() if r.path == rec_path]
    assert len(left) == 1
    w2 = gui.MainWindow()
    w2.show()
    assert w2.restore_record(left[0])
    assert w2.loaded_docs() and abs(w2.sens.value() - 1.7) < 1e-6
    assert w2.project_path == p and w2.is_dirty() and w2._recovered
    assert w2.recover_banner.isVisible() and "복구됨" in w2.save_box.state.text()
    assert not os.path.exists(rec_path)  # taken over by the new window's own record
    assert w2._rec.exists
    w2._save_recovered()
    assert not w2.recover_banner.isVisible() and not w2.is_dirty() and not w2._rec.exists
    w._rec.drop()


def test_ask_save_location_after_opening(tmp_path, monkeypatch):
    from PySide6 import QtWidgets
    from blot_profiler import gui, recovery
    app = QtWidgets.QApplication.instance() or gui.App([])  # noqa: F841
    import tifffile
    raw, _ = synth.chemi_blot()
    path = str(tmp_path / "1015_Ch.tif")
    tifffile.imwrite(path, raw)
    seen = {}

    def fake_exec(self):
        seen["name"], seen["where"] = self.name.text(), self.where
        return QtWidgets.QDialog.Accepted

    monkeypatch.setattr(recovery.AskWhereDialog, "exec", fake_exec)
    w = gui.MainWindow()
    w.show()
    w.ask_marker.setChecked(False)
    w.open_paths([path])
    assert seen == {"name": "1015_Ch", "where": str(tmp_path)}
    assert w.project_path == str(tmp_path / "1015_Ch.blotproj") and os.path.isfile(w.project_path)
    seen.clear()
    w.open_paths([path])  # more images into work that has a file: not asked again
    assert seen == {}


def test_recover_dialog_lists_records(tmp_path):
    from PySide6 import QtWidgets
    from blot_profiler import gui, recovery
    app = QtWidgets.QApplication.instance() or gui.App([])  # noqa: F841
    base = str(tmp_path / "R")
    os.makedirs(base)
    lf = recovery._lock(os.path.join(base, "x.lock"))
    lf.tryLock(0)
    left = [recovery.Left(os.path.join(base, "x.json"), {"project_path": str(tmp_path / "a.blotproj"), "saved_at": 1.7e9,
                                                         "recorded_at": 1.7e9 + 60, "changes": 12}, lf),
            recovery.Left(os.path.join(base, "y.json"), {"images": ["b.tif", "c.tif"], "recorded_at": 1.7e9, "changes": 5}, lf)]
    d = recovery.RecoverDialog(None, left)
    assert d.ok.text() == "2개 복구"
    d.checks[1].setChecked(False)
    assert d.ok.text() == "1개 복구" and d.selected() == [left[0]]
    lf.unlock()
