"""1.6.3: the 검출 card's described switch rows span the card, so the other rows' controls are not cut off."""
from PySide6 import QtWidgets


def test_detect_card_rows_fit():
    from PySide6.QtTest import QTest
    from blot_profiler import gui

    app = QtWidgets.QApplication.instance() or gui.App([])  # noqa: F841
    w = gui.MainWindow()
    w.resize(1280, 800)
    w.show()
    w.inspector.setCurrentIndex(1)
    QTest.qWait(50)
    f = w.auto_tilt.parentWidget().parentWidget().layout()
    assert isinstance(f, QtWidgets.QFormLayout)
    for sw in (w.auto_tilt, w.level_pline):  # whole-width rows, not label + field
        row = sw.parentWidget()
        i, role = f.getWidgetPosition(row)
        assert i >= 0 and role == QtWidgets.QFormLayout.SpanningRole
    card = f.parentWidget()
    for field in (w.kind_seg, w.sens.parentWidget(), w.angle_main, w.angle_auto):
        r = field.rect().translated(field.mapTo(card, field.rect().topLeft()))
        assert r.right() <= card.width()  # inside the card, not clipped by its edge
    for field in (w.kind_seg, w.sens.parentWidget()):
        assert field.width() >= field.minimumSizeHint().width()
    assert w.angle_main.geometry().right() < w.angle_auto.geometry().left()  # value field and switch do not overlap
    w.close()
