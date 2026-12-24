"""Import window: with '같은 자리' on, drag the blot region on the marker picture too."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import synth  # noqa: E402


def _dialog(tmp_path, marker_scale=1):
    from PySide6 import QtWidgets
    import tifffile
    from blot_profiler import core, gui

    app = QtWidgets.QApplication.instance() or gui.App([])  # noqa: F841
    raw, _ = synth.chemi_blot()
    mk = synth.marker_photo()
    if marker_scale != 1:
        mk = np.repeat(np.repeat(mk, marker_scale, 0), marker_scale, 1)
    bp, mp = str(tmp_path / "exp_Ch.tif"), str(tmp_path / "exp_Ch-Marker.tif")
    tifffile.imwrite(bp, raw)
    tifffile.imwrite(mp, mk)

    class D:
        pass
    d = D()
    d.raw_orig = d.raw = core.load_image(bp)
    d.name, d.image_path = "exp_Ch.tif", bp
    dlg = gui.MarkerStepDialog(None, d, mp)
    dlg.resize(1080, 760)
    dlg.show()
    return dlg


def _drag(canvas, a, b):
    from PySide6 import QtCore
    from PySide6.QtTest import QTest
    pa = canvas.to_scr([a[0], a[1], a[0], a[1]]).topLeft().toPoint()
    pb = canvas.to_scr([b[0], b[1], b[0], b[1]]).topLeft().toPoint()
    QTest.mousePress(canvas, QtCore.Qt.LeftButton, QtCore.Qt.NoModifier, pa)
    for t in np.linspace(0, 1, 6)[1:]:
        QTest.mouseMove(canvas, QtCore.QPoint(int(pa.x() + (pb.x() - pa.x()) * t), int(pa.y() + (pb.y() - pa.y()) * t)))
    QTest.mouseRelease(canvas, QtCore.Qt.LeftButton, QtCore.Qt.NoModifier, pb)


def test_drag_on_marker_sets_blot_region(tmp_path):
    from PySide6.QtTest import QTest
    dlg = _dialog(tmp_path)
    assert dlg.same_spot.isChecked() and dlg.marker_thumb.editable
    _drag(dlg.marker_thumb, (200, 150), (1200, 900))
    QTest.qWait(20)
    assert len(dlg.blot_thumb.regions) == 1 and len(dlg.marker_thumb.regions) == 1
    x0, y0, x1, y1 = dlg.regions[0]["blot"]
    assert abs(x0 - 200) < 15 and abs(y0 - 150) < 15 and abs(x1 - 1200) < 15 and abs(y1 - 900) < 15
    assert dlg.regions[0]["marker"] is None  # same spot: the marker follows the blot region
    assert dlg.marker_thumb.follow == []
    # move it on the blot side: the marker side follows
    _drag(dlg.blot_thumb, (700, 500), (750, 520))
    bx = dlg.blot_thumb.regions[0]
    assert np.allclose(dlg.marker_thumb.regions[0], bx)
    # Delete on the marker side removes the blot region
    from PySide6 import QtCore
    dlg.marker_thumb.setFocus()
    QTest.keyClick(dlg.marker_thumb, QtCore.Qt.Key_Delete)
    assert dlg.blot_thumb.regions == [] and dlg.regions == []
    dlg.close()


def test_marker_of_other_size_scales(tmp_path):
    from PySide6.QtTest import QTest
    dlg = _dialog(tmp_path, marker_scale=2)
    assert dlg.marker_thumb.img_size == (2 * dlg.blot_thumb.img_size[0], 2 * dlg.blot_thumb.img_size[1])
    _drag(dlg.marker_thumb, (400, 300), (2000, 1600))
    QTest.qWait(20)
    x0, y0, x1, y1 = dlg.regions[0]["blot"]
    assert abs(x0 - 200) < 15 and abs(y0 - 150) < 15 and abs(x1 - 1000) < 15 and abs(y1 - 800) < 15


def test_separate_marker_regions_unchanged(tmp_path):
    dlg = _dialog(tmp_path)
    dlg.same_spot.setChecked(False)
    _drag(dlg.blot_thumb, (200, 150), (1200, 900))
    _drag(dlg.marker_thumb, (100, 100), (500, 700))
    assert len(dlg.blot_thumb.regions) == 1
    assert dlg.regions[0]["blot"][2] > 1100  # the blot region did not follow the marker drag
    mr = dlg.regions[0]["marker"]
    assert abs(mr[0] - 100) < 15 and abs(mr[3] - 700) < 15
