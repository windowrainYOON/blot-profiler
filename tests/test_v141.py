"""1.4.1: 그림에 넣을 블롯 — several images of one file (blot regions #1, #2 …) in one Figure."""
import json
import os
import zipfile

import synth


def _window(tmp_path, n=4):
    from PySide6 import QtWidgets
    import tifffile
    from blot_profiler import gui

    app = QtWidgets.QApplication.instance() or gui.App([])  # noqa: F841
    raw, _ = synth.chemi_blot()
    path = str(tmp_path / "blot.tif")
    tifffile.imwrite(path, raw)
    w = gui.MainWindow()
    w.resize(1400, 900)
    w.show()
    w.ask_marker.setChecked(False)
    for i in range(n):  # the same file in every tab, as blot regions of one picture are
        w.load_image(path)
        w.detect(auto=True)
        w.doc.transform["region_tag"] = f"#{i + 1}"
    w.refresh_doc_tabs()
    w.switch_doc(n - 1)
    w.open_figure_window()
    ed = w.figure_editor
    ed.s["layout"] = "rows"
    ed.load_from_settings()
    return w, ed


def _key(ed, text):
    """The image key (I1 …) of a 그림에 넣을 블롯 check box, which shows the image's name only."""
    m = ed.main
    return next((m.doc_key(k) for k, d in enumerate(m.docs) if d.name == text), text)


def _boxes(ed):
    """{image key (I1 …): check box} of the 그림에 넣을 블롯 list as it is shown now."""
    from PySide6 import QtCore, QtWidgets
    from PySide6.QtTest import QTest

    QTest.qWait(30)  # time-bounded: a bare processEvents() never returned on the Windows runner
    QtWidgets.QApplication.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)
    out = {}
    for i in range(ed.blot_lay.count()):
        wd = ed.blot_lay.itemAt(i).widget()
        if wd is None:
            continue
        for cb in wd.findChildren(QtWidgets.QCheckBox):
            out[_key(ed, cb.full_text())] = cb
    return out


def _in_figure(ed):
    ed.render()
    return {p["doc"] for p in ed.preview.layout_["panels"] if p.get("doc")}


def test_each_region_is_its_own_image(tmp_path):
    from PySide6 import QtWidgets

    w, ed = _window(tmp_path)
    docs = w.loaded_docs()
    assert len({ed.doc_id(d) for d in docs}) == len(docs)  # one file, four ids
    box = _boxes(ed)
    assert set(box) == {"I1", "I2", "I3", "I4"}
    assert box["I4"].isChecked() and box["I4"].isEnabled()  # the figure's own image (can be unticked too)
    # tick I1, I2, I3 one after the other: each joins, none of the others changes
    for n, key in enumerate(("I1", "I2", "I3"), 1):
        _boxes(ed)[key].click()
        box = _boxes(ed)
        assert [box[k].isChecked() for k in ("I1", "I2", "I3")] == [i < n for i in range(3)]
        assert _in_figure(ed) == {ed.doc_id(d) for d in docs[:n]}
    # untick I2: only I2 leaves the figure
    _boxes(ed)["I2"].click()
    box = _boxes(ed)
    assert [box[k].isChecked() for k in ("I1", "I2", "I3")] == [True, False, True]
    assert _in_figure(ed) == {ed.doc_id(docs[0]), ed.doc_id(docs[2])}
    # tick it again, then take everything out
    _boxes(ed)["I2"].click()
    assert _in_figure(ed) == {ed.doc_id(d) for d in docs[:3]}
    for key in ("I3", "I1", "I2"):
        _boxes(ed)[key].click()
    assert not _in_figure(ed)
    assert not any(b.isChecked() for k, b in _boxes(ed).items() if k != "I4")
    # the window settles: no endless stream of events once the list is rebuilt
    from PySide6 import QtCore
    from PySide6.QtTest import QTest

    class Count(QtCore.QObject):
        n = 0

        def eventFilter(self, obj, ev):
            Count.n += 1
            return False

    c = Count()
    app = QtWidgets.QApplication.instance()
    QTest.qWait(300)
    app.installEventFilter(c)
    QTest.qWait(500)
    app.removeEventFilter(c)
    assert Count.n < 5000, Count.n


def test_protein_chips_follow_their_image(tmp_path):
    from PySide6 import QtWidgets

    w, ed = _window(tmp_path, n=3)
    docs = w.loaded_docs()
    _boxes(ed)["I1"].click()
    _boxes(ed)["I2"].click()
    names = [r.name for r in docs[0].analysis.rows]
    assert len(names) >= 2

    def chips():
        _boxes(ed)
        out, key = {}, None
        for i in range(ed.blot_lay.count()):
            wd = ed.blot_lay.itemAt(i).widget()
            cbs = wd.findChildren(QtWidgets.QCheckBox)
            if cbs:
                key = _key(ed, cbs[0].full_text())
                continue
            out[key] = {b.text(): b.isChecked() for b in wd.findChildren(QtWidgets.QPushButton)}
        return out

    before = chips()
    assert sum(before["I1"].values()) == 1 and sum(before["I2"].values()) == 1
    # a second protein of I1 only
    extra = next(n for n, on in before["I1"].items() if not on)
    btn = next(b for b in ed.blot_lay.parentWidget().findChildren(QtWidgets.QPushButton)
               if b.text() == extra and b.isVisible() and _owner(ed, b) == "I1")
    btn.click()
    from PySide6.QtTest import QTest
    QTest.qWait(30)
    after = chips()
    assert after["I1"][extra] and sum(after["I1"].values()) == 2
    assert after["I2"] == before["I2"]  # I2 untouched
    src = [p.get("src_row") for p in ed.s["panels"] if p.get("doc") == ed.doc_id(docs[0])]
    assert sorted(src) == sorted(n for n, on in after["I1"].items() if on)


def _owner(ed, button):
    key = None
    for i in range(ed.blot_lay.count()):
        wd = ed.blot_lay.itemAt(i).widget()
        from PySide6 import QtWidgets

        cbs = wd.findChildren(QtWidgets.QCheckBox)
        if cbs:
            key = _key(ed, cbs[0].full_text())
        elif button in wd.findChildren(QtWidgets.QPushButton):
            return key
    return None


def test_image_without_bands_stays_listed(tmp_path):
    w, ed = _window(tmp_path, n=3)
    a = w.docs[0].analysis
    a.bands = []
    ed.refresh_blots()  # 1.5.7: its lane and protein lines are enough for the figure
    assert _boxes(ed)["I1"].isEnabled()
    a.lane_lines, a.protein_lines = [], []  # nothing to draw from: listed, greyed out
    ed.refresh_blots()
    box = _boxes(ed)
    assert set(box) == {"I1", "I2", "I3"}
    assert not box["I1"].isEnabled() and not box["I1"].isChecked()
    assert box["I2"].isEnabled()


def test_project_keeps_which_image(tmp_path):
    from blot_profiler import gui

    w, ed = _window(tmp_path, n=3)
    docs = w.loaded_docs()
    _boxes(ed)["I2"].click()
    want = ed.doc_id(docs[1])
    proj = str(tmp_path / "p.blotproj")
    w.write_project(proj, embed=True)
    w2 = gui.MainWindow()
    w2.load_project(proj, ask_save=False)
    d2 = w2.loaded_docs()
    assert [d.uid for d in d2] == [d.uid for d in docs]
    refs = [p["doc"] for p in d2[2].figure["panels"] if p.get("doc")]
    assert refs == [want]

    # a project saved by 1.4.0 named the file instead: it is moved onto the image itself
    old = str(tmp_path / "old.blotproj")
    with zipfile.ZipFile(proj) as z:
        items = {n: z.read(n) for n in z.namelist()}
    jname = next(n for n in items if n.endswith(".json"))
    data = json.loads(items[jname])
    for im in data["images"]:
        im.pop("uid", None)
        for p in (im.get("figure") or {}).get("panels", []):
            if p.get("doc"):
                p["doc"] = os.path.abspath(im["image_path"])
    items[jname] = json.dumps(data).encode()
    with zipfile.ZipFile(old, "w") as z:
        for n, b in items.items():
            z.writestr(n, b)
    w3 = gui.MainWindow()
    w3.load_project(old, ask_save=False)
    d3 = w3.loaded_docs()
    assert len({d.uid for d in d3}) == 3
    refs = [p["doc"] for p in d3[2].figure["panels"] if p.get("doc")]
    assert len(refs) == 1 and refs[0] in {d.uid for d in d3}

    # the same project added twice: the second copy gets new ids and its panels follow them
    w2.load_project(proj, ask_save=False, append=True)
    d4 = w2.loaded_docs()
    assert len(d4) == 6 and len({d.uid for d in d4}) == 6
    refs = [p["doc"] for p in d4[5].figure["panels"] if p.get("doc")]
    assert refs == [d4[4].uid]


# ---- 1.4.2: panels that pointed at the file or at the figure's own image (the user's project)
def _named(w):
    """Each region its own protein names, as in a real multi-region picture."""
    for k, d in enumerate(w.loaded_docs()):
        old = [r.name for r in d.analysis.rows]
        for j, r in enumerate(d.analysis.rows):
            r.name = f"R{k + 1}-{j + 1}"
        ren = dict(zip(old, (r.name for r in d.analysis.rows)))
        for p in d.analysis.protein_lines:
            p["row"] = ren.get(p.get("row"), p.get("row"))
        if d.figure:
            d.figure["panels"] = [p for p in d.figure["panels"] if p.get("doc")]
            from blot_profiler import figure
            figure.sync_settings(d.figure, d.analysis, d.raw.shape)


def _checked(ed):
    own = ed.main.doc_key(ed.main.docs.index(ed.doc))  # the figure's own image is not counted
    return {k for k, b in _boxes(ed).items() if b.isChecked() and b.isEnabled() and k != own}


def _key_of(w, d):
    return w.doc_key(w.docs.index(d))


def test_broken_refs_from_older_versions_are_mended(tmp_path):
    w, ed = _window(tmp_path)
    _named(w)
    docs = w.loaded_docs()
    own = docs[3]
    ed.set_doc(own)
    # 1.4.1 moved the panels of an old project onto the figure's own image: shown as 'not open'
    for d in docs[:3]:
        ed.s["panels"].append(ed._new_foreign_panel(d, d.analysis.rows[0].name))
        ed.s["panels"][-1]["doc"] = own.uid
    ed.load_from_settings()
    assert _in_figure(ed) == {d.uid for d in docs[:3]}
    assert _checked(ed) == {"I1", "I2", "I3"}
    for p in ed.s["panels"]:
        if p.get("doc"):
            d = next(x for x in docs if x.uid == p["doc"])
            assert p["src_row"] in [r.name for r in d.analysis.rows]
    # the figure follows the boxes whatever is clicked
    import random
    rnd = random.Random(3)
    for _ in range(12):
        key = rnd.choice(["I1", "I2", "I3"])
        _boxes(ed)[key].click()
        want = {d.uid for d in docs[:3] if _key_of(w, d) in _checked(ed)}
        assert _in_figure(ed) == want


def test_closed_image_panel_can_be_taken_out(tmp_path):
    w, ed = _window(tmp_path, n=2)
    _named(w)
    p = ed._new_foreign_panel(w.docs[0], w.docs[0].analysis.rows[0].name)
    p["doc"] = "0" * 32  # an image of the project that is not open now
    ed.s["panels"].append(p)
    ed.load_from_settings()
    box = _boxes(ed)
    gone = [k for k in box if k.startswith("닫힌 이미지")]
    assert len(gone) == 1 and box[gone[0]].isChecked()
    box[gone[0]].click()
    assert not any(q.get("doc") == "0" * 32 for q in ed.s["panels"])
    assert not any(k.startswith("닫힌 이미지") for k in _boxes(ed))


def test_old_project_with_file_refs_finds_each_region(tmp_path):
    from blot_profiler import gui

    w, ed = _window(tmp_path)
    _named(w)
    docs = w.loaded_docs()
    ed.set_doc(docs[3])
    for key in ("I1", "I3"):
        _boxes(ed)[key].click()
    proj = str(tmp_path / "p.blotproj")
    w.write_project(proj, embed=True)
    with zipfile.ZipFile(proj) as z:
        items = {n: z.read(n) for n in z.namelist()}
    jname = next(n for n in items if n.endswith(".json"))
    data = json.loads(items[jname])
    for im in data["images"]:  # as 1.4.0 saved it
        im.pop("uid", None)
        for p in (im.get("figure") or {}).get("panels", []):
            if p.get("doc"):
                p["doc"] = os.path.abspath(im["image_path"])
    items[jname] = json.dumps(data).encode()
    old = str(tmp_path / "old.blotproj")
    with zipfile.ZipFile(old, "w") as z:
        for n, b in items.items():
            z.writestr(n, b)
    w2 = gui.MainWindow()
    w2.load_project(old, ask_save=False)
    d2 = w2.loaded_docs()
    refs = sorted((p["doc"], p["src_row"]) for p in d2[3].figure["panels"] if p.get("doc"))
    assert refs == sorted([(d2[0].uid, "R1-1"), (d2[2].uid, "R3-1")]) or \
        {r[0] for r in refs} == {d2[0].uid, d2[2].uid}


def test_protein_line_levels_the_blot(tmp_path):
    import numpy as np
    from PySide6 import QtWidgets
    import tifffile
    from blot_profiler import core, gui

    app = QtWidgets.QApplication.instance() or gui.App([])  # noqa: F841
    raw, _ = synth.chemi_blot()
    raw = raw.astype(np.float32)
    raw[40, 60] = raw.max() * 4  # a landmark
    path = str(tmp_path / "t.tif")
    tifffile.imwrite(path, raw)
    w = gui.MainWindow()
    w.ask_marker.setChecked(False)
    w.load_image(path)
    d = w.doc
    d.analysis.lane_lines = [[[60.0, 40.0], [60.0, 200.0]]]  # a lane line through the landmark
    H, W = d.raw.shape
    w.add_protein_line(20.0, 100.0, W - 20.0, 100.0 + (W - 40) * np.tan(np.deg2rad(3.0)))
    assert abs(float(d.transform["angle"]) - 3.0) < 0.05
    p = next(q for q in d.analysis.protein_lines if q.get("user"))
    assert abs(p["y0"] - p["y1"]) < 1e-6  # the drawn line is level now
    lx, ly = d.analysis.lane_lines[0][0]
    yy, xx = np.unravel_index(int(np.argmax(d.raw)), d.raw.shape)
    assert abs(lx - xx) <= 1.5 and abs(ly - yy) <= 1.5  # the lane line turned with the blot
    # nearly level lines and the switch off: nothing turns
    w.add_protein_line(20.0, 300.0, W - 20.0, 300.4)
    assert abs(float(d.transform["angle"]) - 3.0) < 0.05
    w.level_pline.setChecked(False)
    w.add_protein_line(20.0, 200.0, W - 20.0, 240.0)
    assert abs(float(d.transform["angle"]) - 3.0) < 0.05
    assert core.rotated_shape(raw.shape, 0) == raw.shape
