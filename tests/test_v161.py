"""1.6.1: every protein in formulas; Net graph without a control; quantification results as Figure
number rows; right-click removal in 그림 안의 것; hand-set graph area; colour pictures shown in colour."""
import numpy as np

import synth
from test_v141 import _window


def test_control_can_be_dropped_and_every_protein_is_a_term(tmp_path):
    w, ed = _window(tmp_path, n=1)
    w.open_quant_window()
    qw = w.quant_win
    d = w.doc
    d.analysis.rows[-1].role = "ignore"  # 제외 in the main window: still a formula term
    assert d.analysis.rows[-1].name in qw.all_proteins()
    q = w.active_quant()
    qw.set_role(q["control"], "N")
    assert not w.active_quant()["control"]  # the auto quantification no longer puts it back
    names = w.series_names()
    assert names and all(n.endswith("(Net)") for n in names)


def test_quant_results_are_figure_number_sources(tmp_path):
    w, ed = _window(tmp_path, n=1)
    w.open_quant_window()
    q = w.active_quant()
    a, b = q["targets"][0], q["control"]
    q["tokens"] = [("t", "", b), ("o", "÷"), ("t", "", a)]  # the control on top: any protein goes anywhere
    w.quant_win.changed()
    keys = [k for k, _, _ in ed.number_sources()]
    assert any(k.startswith(f"quant:{q['id']}:") for k in keys)


def test_remove_from_objects_list(tmp_path):
    w, ed = _window(tmp_path, n=1)
    ed.add_number()
    ed.render()
    rows = [o[2] for o in ed._objects]
    num = next(sel for sel in rows if sel.get("kind") == "num")
    ed.remove_object(num)
    assert not ed.s["numbers"]
    ed.render()
    panel = next(sel for sel in (o[2] for o in ed._objects) if sel.get("kind") == "panel")
    ed.remove_object(panel)
    p = next(p for p in ed.s["panels"] if p["row"] == panel["row"])
    assert p["show"] is False


def test_hand_set_graph_area(tmp_path):
    w, ed = _window(tmp_path, n=1)
    w.open_quant_window()
    qw = w.quant_win
    qw.area_auto.setChecked(False)
    assert w.graph_opts["margins"]
    qw.margin_sp[0].setValue(30)
    assert abs(w._graph_ax.get_position().x0 - 0.30) < 1e-6
    qw.area_auto.setChecked(True)
    assert not w.graph_opts.get("margins")


def test_colour_picture_shown_in_colour(tmp_path):
    from PIL import Image

    from blot_profiler import core

    raw, _ = synth.chemi_blot()
    g = (raw / raw.max() * 255).astype(np.uint8)
    rgb = np.stack([g, g // 2, 255 - g], axis=-1)
    p = str(tmp_path / "colour.png")
    Image.fromarray(rgb).save(p)
    assert core.load_rgb(p).shape == rgb.shape
    assert core.load_image(p).ndim == 2  # measured on brightness
    tf = dict(core.default_transform(), rot90=1, angle=3.0, crop=[5, 5, 200, 150])
    assert core.apply_transform(core.load_rgb(p), tf).shape[:2] == core.apply_transform(core.load_image(p), tf).shape
    Image.fromarray(g).save(str(tmp_path / "grey.png"))
    assert core.load_rgb(str(tmp_path / "grey.png")) is None
    w, ed = _window(tmp_path, n=1)
    w.load_image(p)
    assert w.doc.rgb is not None and w.doc.rgb.shape[:2] == w.doc.raw.shape
    w.detect(auto=True)
    w.open_figure_window()
    ed = w.figure_editor
    ed.s["layout"] = "rows"
    ed.load_from_settings()
    ed.render()
    shown = [im.get_array() for ax in ed.fig.axes for im in ax.get_images()]
    assert any(np.ndim(a) == 3 for a in shown)  # the blot panels in their own colours
