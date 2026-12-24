"""Every blot can be unticked in 그림에 넣을 블롯 (the figure's own image too), and the
lane names tier can be taken out of the figure in 그림 안의 것 and put back with [+]."""
from test_v141 import _boxes, _window


def _rows(ed):
    from PySide6.QtTest import QTest
    QTest.qWait(50)
    ed.render()
    return [it["id"] for it in ed.preview.stack_items() if it["kind"] == "panel"]


def test_own_image_can_be_unticked(tmp_path):
    w, ed = _window(tmp_path, n=2)
    box = _boxes(ed)
    assert box["I2"].isEnabled() and box["I2"].isChecked()
    box["I1"].click()  # another image joins
    _boxes(ed)["I2"].click()  # the base image leaves
    from PySide6.QtTest import QTest
    QTest.qWait(50)
    assert ed.s["own_off"]
    rows = _rows(ed)
    assert rows and all(" · " in r for r in rows)  # only the other image's panels
    assert all(p.get("show", True) for p in ed.s["panels"] if not p.get("doc"))  # protein choices kept
    assert not ed.is_empty()
    # nothing ticked: an empty figure with a note, export of the image off
    _boxes(ed)["I1"].click()
    QTest.qWait(50)
    _rows(ed)
    assert ed.is_empty() and ed.empty_note.isVisible()
    assert not ed.image_menu.isEnabled()
    # back on: the base image's blot is there again
    _boxes(ed)["I2"].click()
    QTest.qWait(50)
    _rows(ed)
    assert not ed.is_empty() and not ed.empty_note.isVisible()
    assert set(_rows(ed)) == {"P1", "P2", "P3", "P4"}


def test_own_full_blot_can_be_removed(tmp_path):
    from blot_profiler import figure
    from PySide6.QtTest import QTest

    w, ed = _window(tmp_path, n=1)
    ed.s["layout"] = "full"
    ed.load_from_settings()
    assert figure.GEL_ROW in _rows(ed)
    assert not ed._cannot_remove({"kind": "panel", "row": figure.GEL_ROW})
    ed.remove_object({"kind": "panel", "row": figure.GEL_ROW})
    assert _rows(ed) == []
    assert ed.s["own_off"] and ed.is_empty()


def test_lane_names_out_and_back(tmp_path):
    w, ed = _window(tmp_path, n=1)
    ti = next(i for i, t in enumerate(ed.s["tiers"]) if t.get("auto"))
    texts = [l["text"] for l in ed.s["lanes"]]
    ed.render()
    before = ed.fig.get_size_inches()[1]
    ed.remove_object({"kind": "tier", "ti": ti})
    assert ed.s["tiers"][ti]["off"]
    ed.render()
    assert [l["text"] for l in ed.s["lanes"]] == texts  # the names are kept
    assert not any(it["kind"] == "tier" for it in ed.preview.stack_items())
    assert not any(o[2].get("kind") == "tier" for o in ed._objects)  # gone from 그림 안의 것
    assert ed.fig.get_size_inches()[1] < before  # and its room in the figure
    ed.add_menu.aboutToShow.emit()
    assert ed.add_lanes_back.isVisible()
    ed.add_from_list("lanes_back")
    assert not ed.s["tiers"][ti].get("off")
    ed.render()
    assert any(it["kind"] == "tier" for it in ed.preview.stack_items())
    ed.add_menu.aboutToShow.emit()
    assert not ed.add_lanes_back.isVisible()
    # the canvas / inspector delete takes the lane names out the same way
    ed.delete_tier_at(ti)
    assert ed.s["tiers"][ti]["off"] and len(ed.s["tiers"]) == 1
