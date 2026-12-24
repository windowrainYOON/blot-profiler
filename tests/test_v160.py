"""1.6.0: one-page 정량 window — saved quantifications, editable formula with brackets,
terms from every open image, lane matching of other images (drag in the value table)."""
import math

import numpy as np
import pytest

import synth
from test_v141 import _window


def _three(tmp_path):
    import tifffile

    w, ed = _window(tmp_path, n=2)
    w.fig_win.hide()
    raw, _ = synth.chemi_blot()
    p3 = str(tmp_path / "short.tif")
    tifffile.imwrite(p3, raw[:, :1000])
    w.load_image(p3)
    w.detect(auto=True)
    return w


def test_formula_helpers():
    from blot_profiler import quant

    toks = [("(",), ("t", "", "A"), ("o", "÷"), ("t", "", "B"), (")",), ("o", "×"), ("n", "2")]
    expr, terms = quant.expression(toks)
    assert expr == "( v0 / v1 ) * 2" and terms == [("", "A"), ("", "B")]
    assert quant.bracket_problem(toks) is None
    assert quant.bracket_pairs(toks) == {0: 4, 4: 0}
    i, msg = quant.bracket_problem(toks[:4])
    assert i == 0 and ")" in msg
    i, _ = quant.bracket_problem([(")",)])
    assert i == 0
    # old 1.5 formula text → tokens
    t = quant.parse_expr("log2(I2.pErk / Erk) ** 2", {"pErk": "p-Erk", "Erk": "Erk"}, {"I2": "u2"})
    assert t[0] == ("f", "log2") and ("t", "u2", "p-Erk") in t and ("t", "", "Erk") in t and ("o", "^") in t
    # save/load
    q = quant.new_quant(["A"], "B", tokens=toks)
    q2 = quant.from_json(quant.to_json(q))
    assert q2["tokens"] == toks and q2["targets"] == ["A"] and q2["control"] == "B"


def test_default_quant_and_exclusion(tmp_path):
    from blot_profiler import quant

    w = _three(tmp_path)
    w.open_quant_window()
    q = w.active_quant()
    assert q["targets"] and q["control"]
    names = w.series_names()
    assert names and all("÷" in n for n in names)
    d1, d2, d3 = w.loaded_docs()
    det = w._quant_detail[d2.uid]
    raw0 = np.array(list(det["raw"].values())[0], float)
    w.quant_win.toggle_box(d2.uid, q["control"], 2)
    assert quant.excluded(q, d2.uid, q["control"], 2)
    raw1 = np.array(list(w._quant_detail[d2.uid]["raw"].values())[0], float)
    assert math.isnan(raw1[2]) and not math.isnan(raw0[2])
    w.quant_win.toggle_box(d2.uid, q["control"], 2)
    assert not quant.excluded(q, d2.uid, q["control"], 2)


def test_bracket_formula_value(tmp_path):
    w = _three(tmp_path)
    w.open_quant_window()
    q = w.active_quant()
    d1 = w.loaded_docs()[0]
    a, b = q["targets"][0], q["control"]
    q["tokens"] = [("t", "", a), ("o", "÷"), ("t", "", b)]
    q["ref"] = None
    w.quant_win.changed()
    simple = np.array(list(w._quant_detail[d1.uid]["raw"].values())[0], float)
    q["tokens"] = [("(",), ("t", "", a), ("o", "÷"), ("t", "", b), (")",), ("o", "×"), ("n", "2")]
    w.quant_win.changed()
    doubled = np.array(list(w._quant_detail[d1.uid]["raw"].values())[0], float)
    ok = ~np.isnan(simple)
    assert ok.any() and np.allclose(doubled[ok], simple[ok] * 2)
    # missing ) → no values, a message
    q["tokens"] = q["tokens"][:-3]
    w.quant_win.changed()
    assert w._quant_msgs


def test_other_image_terms_and_drag(tmp_path):
    from blot_profiler import quant

    w = _three(tmp_path)
    w.open_quant_window()
    d1, d2, d3 = w.loaded_docs()
    assert d3.analysis.n_lanes < d1.analysis.n_lanes
    q = w.active_quant()
    m, how = quant.lane_map(d1, d3, q)
    assert how == "differ" and m[0] == 0 and m[-1] is None
    m2, how2 = quant.lane_map(d1, d2, q)
    assert how2 == "same" and m2 == list(range(d1.analysis.n_lanes))
    p = q["targets"][0]
    q["tokens"] = [("t", d1.uid, p), ("o", "÷"), ("t", d3.uid, q["control"])]
    w.quant_win.changed()
    det = w._quant_detail[d1.uid]
    ti = [i for i, t in enumerate(det["terms"]) if t[4] == d3.uid][0]
    assert det["terms"][ti][3] == "differ"
    n = d1.analysis.n_lanes
    w.quant_win.move_cell(d1, ti, 0, n - 1)  # drag I3's lane-1 cell to the last (empty) column
    mm = q["lane_maps"][f"{d1.uid}>{d3.uid}"]
    assert mm[n - 1] == 0 and mm[0] is None
    assert quant.lane_map(d1, d3, q)[1] == "manual"
    w.quant_win.reset_map(d1, ti)
    assert quant.lane_map(d1, d3, q)[1] == "differ"


def test_quants_saved_in_project(tmp_path):
    from blot_profiler import gui

    w = _three(tmp_path)
    w.open_quant_window()
    q = w.active_quant()
    q["tokens"] = [("(",), ("t", "", q["targets"][0]), ("o", "+"), ("n", "1"), (")",)]
    w.quant_win.changed()
    proj = str(tmp_path / "p.blotproj")
    w.write_project(proj, embed=True)
    w2 = gui.MainWindow()
    w2.load_project(proj, ask_save=False)
    q2 = w2.active_quant()
    assert q2["tokens"] == q["tokens"]
    assert len(w2.quants) == len(w.quants)


def test_formula_field_typing():
    from PySide6 import QtCore, QtWidgets
    from PySide6.QtTest import QTest
    from blot_profiler import gui
    from blot_profiler.quant_window import FormulaField

    app = QtWidgets.QApplication.instance() or gui.App([])  # noqa: F841
    # windows left open by earlier tests keep the focus (and their Backspace shortcuts) otherwise
    for w in QtWidgets.QApplication.topLevelWidgets():
        w.hide()
    f = FormulaField()
    f.show()
    f.activateWindow()
    f.set_tokens([("t", "", "A")], True)
    f.setFocus()
    got = []
    f.edited.connect(got.append)
    for k in "*(2+3)":
        QTest.keyClicks(f, k)
    toks = got[-1]
    assert toks[0] == ("t", "", "A") and ("(",) in toks and (")",) in toks
    assert ("n", "2") in toks and ("o", "+") in toks
    QTest.keyClick(f, QtCore.Qt.Key_Backspace)
    assert (")",) not in got[-1]
