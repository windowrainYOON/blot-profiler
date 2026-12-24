"""1.6.3: the Figure shows no image tags (I1, I2 …): nothing grey under the protein names in
the preview or the exported file, and the Figure window names images by their own names."""
from test_v141 import _boxes, _window


def test_no_tag_drawn_and_names_in_lists(tmp_path):
    from PySide6 import QtWidgets
    from PySide6.QtTest import QTest

    w, ed = _window(tmp_path, n=2)
    _boxes(ed)["I1"].click()  # another image joins the figure
    QTest.qWait(50)
    ed.render()
    texts = ed.preview.layout_["texts"]
    assert not [t for t in texts if str(t.get("key", "")).startswith("src:")]
    assert not [t for t in texts if t.get("text") in ("I1", "I2")]
    # 그림에 넣을 블롯: image names only
    shown = []
    for i in range(ed.blot_lay.count()):
        wd = ed.blot_lay.itemAt(i).widget()
        if wd is not None:
            shown += [cb.full_text() for cb in wd.findChildren(QtWidgets.QCheckBox)]
    assert sorted(shown) == sorted(d.name for d in w.docs)
    # 그림 안의 것: only the other image's rows carry a name; no I1/I2 anywhere
    ed.refresh_objects()
    other = w.docs[0].name
    for title, note, sel in ed._objects:
        assert "I1" not in title + note and "I2" not in title + note
        if sel.get("kind") == "panel" and not sel["row"].startswith("P1 ") and "·" in sel["row"]:
            assert note == other
    assert not [cb for cb in ed.findChildren(QtWidgets.QCheckBox) if cb.text().startswith(("출처", "Show source"))]


def test_export_has_no_tag(tmp_path):
    from PySide6.QtTest import QTest

    w, ed = _window(tmp_path, n=2)
    _boxes(ed)["I1"].click()
    QTest.qWait(50)
    out = tmp_path / "fig.png"
    ed.write_figure(str(out))
    assert out.exists()
    words = [a.get_text() for ax in ed.fig.axes for a in ax.texts] + [a.get_text() for a in ed.fig.texts]
    tags = {"I1", "I2"} | {d.name for d in w.docs}
    assert words and not [x for x in words if x in tags]
