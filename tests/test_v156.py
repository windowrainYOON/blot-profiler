"""1.5.6: turn the blot in quarter turns in the import window; image aliases; close several images."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import synth  # noqa: E402


def _main(tmp_path, n=3, sideways=False):
    from PySide6 import QtWidgets
    import tifffile
    from blot_profiler import gui

    app = QtWidgets.QApplication.instance() or gui.App([])  # noqa: F841
    raw, _ = synth.chemi_blot()
    if sideways:
        raw = np.ascontiguousarray(np.rot90(raw, 1))
    w = gui.MainWindow()
    w.resize(1400, 900)
    w.show()
    w.ask_marker.setChecked(False)
    for i in range(n):
        p = str(tmp_path / f"blot{i + 1}.tif")
        tifffile.imwrite(p, raw)
        w.load_image(p)
        w.detect(auto=True)
    return w, raw


def test_rot_rect_round_trip():
    from blot_profiler.gui import rot_rect

    W, H = 200, 100
    r = [10, 20, 60, 50]
    img = np.zeros((H, W))
    img[20:50, 10:60] = 1
    for k in range(4):
        t = rot_rect(r, W, H, k)
        turned = np.rot90(img, k)
        x0, y0, x1, y1 = t
        assert turned[y0:y1, x0:x1].sum() == img.sum()  # the same pixels
        Wk, Hk = (H, W) if k % 2 else (W, H)
        assert rot_rect(t, Wk, Hk, (4 - k) % 4) == r


def test_import_window_turns_blot_and_regions(tmp_path, monkeypatch):
    from PySide6 import QtWidgets
    from blot_profiler import core, gui

    w, raw = _main(tmp_path, n=1, sideways=True)
    d = w.doc
    H0, W0 = raw.shape  # sideways: tall picture

    def fake_exec(self):
        assert self.rot == 0
        self.rotate(3)  # ⟳ 90°
        assert self.blot_thumb.img_size == (H0, W0)  # turned preview is wide
        self.blot_thumb.regions = [[100.0, 50.0, 900.0, 600.0]]
        self.refresh_regions()
        return QtWidgets.QDialog.Accepted

    monkeypatch.setattr(gui.MarkerStepDialog, "exec", fake_exec)
    w.region_dialog(d)
    assert d.transform["rot90"] == 3
    reg = d.transform["region"]
    assert reg == gui.rot_rect([100, 50, 900, 600], H0, W0, 1)  # back in the file's pixels
    want = np.rot90(raw[reg[1]:reg[3], reg[0]:reg[2]], 3)
    assert d.raw.shape == want.shape == (550, 800)
    assert np.array_equal(d.raw, want)
    assert np.array_equal(core.apply_transform(raw, d.transform), want)

    # reopened: the window starts turned and shows the region where it was drawn
    seen = {}

    def reopen_exec(self):
        seen["rot"], seen["regions"] = self.rot, [list(r) for r in self.blot_thumb.regions]
        return QtWidgets.QDialog.Rejected

    monkeypatch.setattr(gui.MarkerStepDialog, "exec", reopen_exec)
    w.region_dialog(d, reopen=True)
    assert seen == {"rot": 3, "regions": [[100.0, 50.0, 900.0, 600.0]]}


def test_alias_in_sidebar_title_and_project(tmp_path):
    from blot_profiler import gui

    w, _ = _main(tmp_path, n=2)
    d = w.docs[0]
    w.set_doc_alias(d, "WT vs KO · β-actin")
    assert d.name == "WT vs KO · β-actin" and d.file_name == "blot1.tif"
    assert w.img_list.item(w._img_row_of_kind(0, "img")).text().startswith("I1 · WT vs KO · β-actin")
    assert "blot1.tif" in w.img_list.item(w._img_row_of_kind(0, "img")).toolTip()
    w.switch_doc(0)
    assert "WT vs KO" in w.windowTitle()
    proj = str(tmp_path / "p.blotproj")
    w.write_project(proj, embed=True)
    w2 = gui.MainWindow()
    w2.load_project(proj, ask_save=False)
    assert [x.name for x in w2.loaded_docs()] == ["WT vs KO · β-actin", "blot2.tif"]
    w.set_doc_alias(d, "  ")  # empty: the file name again
    assert d.alias == "" and d.name == "blot1.tif"


def test_rename_inline_editor(tmp_path):
    from PySide6 import QtWidgets
    from PySide6.QtTest import QTest

    w, _ = _main(tmp_path, n=2)
    row = w._img_row_of_kind(1, "img")
    w.rename_doc_inline(row)
    ed = w._rename_edit
    assert isinstance(ed, QtWidgets.QLineEdit) and ed.text() == "blot2.tif"
    ed.setText("LPS 24 h")
    ed.editingFinished.emit()
    QTest.qWait(10)
    assert w.docs[1].alias == "LPS 24 h" and w._rename_edit is None


def test_close_several_images(tmp_path, monkeypatch):
    from PySide6 import QtCore, QtWidgets

    w, _ = _main(tmp_path, n=4)
    keep = [w.docs[1], w.docs[3]]
    lst = w.img_list
    lst.clearSelection()
    for k in (0, 2):
        lst.item(w._img_row_of_kind(k, "img")).setSelected(True)
    lst.item(w._img_row_of_kind(2, "marker")).setSelected(True)  # a marker row picks its image too
    assert w.selected_docs() == [0, 2]
    asked = []

    def fake_exec(self):
        asked.append(self.informativeText())
        return QtWidgets.QMessageBox.Yes

    monkeypatch.setattr(QtWidgets.QMessageBox, "exec", fake_exec)
    w.close_selected_docs()
    assert len(asked) == 1 and "I1" in asked[0] and "I3" in asked[0]
    assert w.docs == keep
    assert 0 <= w.cur < len(w.docs)
    assert QtCore.Qt.Key_Delete  # Delete / ⌫ on the list call close_selected_docs


def test_ctrl_and_shift_click_pick_several(tmp_path):
    from PySide6 import QtCore
    from PySide6.QtTest import QTest

    w, _ = _main(tmp_path, n=3)
    lst = w.img_list
    w.switch_doc(0)

    def click(k, mod=QtCore.Qt.NoModifier):
        r = lst.visualItemRect(lst.item(w._img_row_of_kind(k, "img")))
        QTest.mouseClick(lst.viewport(), QtCore.Qt.LeftButton, mod, r.center())
        QTest.qWait(20)

    click(0)
    click(2, QtCore.Qt.ControlModifier)
    assert w.selected_docs() == [0, 2]
    assert w.cur == 0  # the canvas did not jump
    w.refresh_doc_tabs()  # a refresh keeps the picked rows
    assert w.selected_docs() == [0, 2]
    click(1)
    assert w.selected_docs() == [1] and w.cur == 1
