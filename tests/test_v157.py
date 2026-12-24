"""1.5.7: original (raw) figure brightness per blot, marker sizes survive fine turns, names and a
figure from the drawn lines alone, inspector follows the selection, 그림 안의 것 under the inspector."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import synth  # noqa: E402
from blot_profiler import core, figure  # noqa: E402


def test_raw_is_linear_on_the_whole_image_and_the_default():
    img = np.array([[10.0, 20.0], [30.0, 110.0]])
    out = figure._raw(img[:1], img)
    assert np.allclose(out, [[0.0, 0.1]])  # 0 = weakest pixel of the whole image, 1 = strongest
    s = figure.default_settings()
    assert figure.brightness_of(s) == "raw" and figure.brightness_of(s, "x") == "raw"
    s["brightness"]["x"] = "auto"
    assert figure.brightness_of(s, "x") == "auto" and figure.brightness_of(s) == "raw"


def test_figure_analysis_from_lines():
    a = core.Analysis()
    a.lane_lines = [[[x, 0.0], [x, 300.0]] for x in (50.0, 100.0, 150.0)]
    a.protein_lines = [{"row": "Actin", "x0": 20, "y0": 200, "x1": 180, "y1": 200, "user": True},
                       {"row": "KRAS", "x0": 20, "y0": 100, "x1": 180, "y1": 110, "user": True, "role": "control"}]
    a.lane_labels = ["M", "Ctrl", "siKRAS"]
    f = core.figure_analysis(a, (300, 200))
    assert f is not a and not a.bands and a.rows == []  # the user's analysis is untouched
    assert [r.name for r in f.rows] == ["KRAS", "Actin"] and f.rows[0].role == core.ROLE_CONTROL
    assert len(f.bands) == 6 and f.n_lanes == 3 and f.lane_labels == ["M", "Ctrl", "siKRAS"]
    b = next(b for b in f.bands if b.row == 0 and b.lane == 2)
    assert abs(b.cx - 150) < 1e-6 and abs(b.cy - (100 + 10 * 130 / 160)) < 1e-6  # on the tilted red line
    s = figure.sync_settings(figure.default_settings(), f, (300, 200))
    assert [p["row"] for p in s["panels"]] == ["KRAS", "Actin"]
    with_bands = core.Analysis(rows=[core.Row("X", 10, 10)], bands=[core.Band(0, 0, 5, 5)])
    assert core.figure_analysis(with_bands, (300, 200)) is with_bands


def _app():
    from PySide6 import QtWidgets
    from blot_profiler import gui

    return QtWidgets.QApplication.instance() or gui.App([])


def test_marker_sizes_survive_a_fine_turn(tmp_path):
    import tifffile
    from blot_profiler import gui

    _app()
    rgb, lanes_, lad = synth.gel_photo()
    tifffile.imwrite(str(tmp_path / "gel.tif"), rgb)
    w = gui.MainWindow()
    w._auto_accept = True
    w.ask_marker.setChecked(False)
    w.load_image(str(tmp_path / "gel.tif"))
    d = w.doc
    assert w.marker_in_blot()
    s = w._marker_s()
    cx = int(lanes_[0])
    s.update(strip_x0=cx - 22, strip_x1=cx + 22)
    w.auto_marker_bands()
    n = len(s["kda"])
    for i, k in enumerate(s["kda"]):
        k["kda"] = 100.0 - i
    w.set_transform(d, dict(d.transform, angle=1.6), redetect=False)  # as the auto tilt of 검출 does
    assert len(d.figure["kda"]) == n and d.figure["kda"][0]["kda"] == 100.0
    ys = core.find_marker_bands(d.signal, int(d.figure["strip_x0"]), int(d.figure["strip_x1"]))
    for k in d.figure["kda"][:5]:  # the marks follow the bands of the turned picture
        assert min(abs(k["y"] - y) for y in ys) <= 3
    w.set_transform(d, dict(d.transform, rot90=1), redetect=False)  # a quarter turn: positions dropped
    assert d.figure["kda"] == []


def test_names_and_figure_from_lines_in_the_app(tmp_path):
    import tifffile
    from blot_profiler import gui

    _app()
    raw, _ = synth.chemi_blot()
    tifffile.imwrite(str(tmp_path / "b.tif"), raw)
    w = gui.MainWindow()
    w._auto_accept = True
    w.ask_marker.setChecked(False)
    w.load_image(str(tmp_path / "b.tif"))
    w.detect(auto=True)
    a0 = w.analysis
    core.lines_from_analysis(a0, w.doc.signal.shape)
    a = core.Analysis()
    a.lane_lines = [[list(q) for q in ln] for ln in a0.lane_lines]
    a.protein_lines = [dict(p, user=True) for p in a0.protein_lines]
    w.set_analysis(a)
    w.fill_lanes_table()
    w.fill_rows_table()
    assert a.n_lanes == len(a.lane_lines) and not a.bands
    w.rename_lane(1, "Ctrl")
    w.rename_pline(0, "Vinculin")
    assert a.lane_labels[1] == "Ctrl" and a.protein_lines[0]["row"] == "Vinculin"
    assert w.prot_grid.count() >= 3 * len(a.protein_lines)  # one name field per red line
    w.open_figure_window()
    ed = w.figure_editor
    assert ed.ready()
    assert "Vinculin" in [p["row"] for p in ed.s["panels"]]
    assert ed.s["lanes"][1]["text"] == "Ctrl"


def test_inspector_follows_selection_and_object_box(tmp_path):
    from test_v141 import _window

    w, ed = _window(tmp_path, n=1)
    assert ed.props_tabs.chips.isHidden()
    ed.on_object_selected(None)
    assert ed.props_tabs.currentIndex() == 1  # nothing selected: 그림 전체
    ed.preview.select({"kind": "blot"})
    ed.on_object_selected({"kind": "blot"})
    assert ed.props_tabs.currentIndex() == 0
    ed.show_props(None)
    assert ed.props_tabs.currentIndex() == 1
    # 그림 안의 것 sits in its own box under the inspector, with [+] for new things
    assert ed.obj_list.window() is ed.obj_box.window() and ed.obj_box.isAncestorOf(ed.obj_list)
    assert [a.text() for a in ed.add_menu.actions() if a is not ed.add_lanes_back][1:] == [t for _, t in ed.ADD_ROWS]
    n = len(ed.s["tiers"])
    ed.add_from_list("lanes")
    assert len(ed.s["tiers"]) == n + 1


def test_brightness_per_blot_and_whole_page_is_figure_wide(tmp_path):
    from PySide6 import QtWidgets
    from test_v141 import _window

    w, ed = _window(tmp_path, n=1)
    whole = ed.props_tabs.widget(1)
    titles = [g.title() for g in whole.findChildren(QtWidgets.QGroupBox) if g.isVisibleTo(whole)]
    assert not any(t.startswith(("그림 형태", "단백질 패널", "Ladder", "마커 띠", "레인 위 층", "정량 숫자")) for t in titles)
    texts = [c.text() for c in whole.findChildren(QtWidgets.QLabel) if c.isVisibleTo(whole)]
    assert not any(t in ("패널 폭", "왼쪽 여백", "흰색 기준", "감마", "단백질 이름 위치", "kDa 눈금 위치") for t in texts)
    ed.set_brightness("__own__", "auto")
    assert figure.brightness_of(ed.s) == "auto"
    ed.set_brightness("__own__", "raw")
    assert "__own__" not in ed.s["brightness"]
    ed.on_object_selected({"kind": "blot"})
    page = ed.props_layout.parentWidget()
    labels = [c.text() for c in page.findChildren(QtWidgets.QLabel)]
    assert "밝기·대비" in labels and "왼쪽 여백" in labels and "보기" not in labels
