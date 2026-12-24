"""1.6.2: 검출 tools left to right (단백질 선 · 레인 선 · 선택) and sidebar steps 검출 · 레인 / 단백질 · 마커 정의."""
import copy
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
import synth  # noqa: E402


def test_tool_and_step_order(tmp_path):
    from PySide6 import QtWidgets
    import tifffile
    from blot_profiler import gui

    app = QtWidgets.QApplication.instance() or gui.App([])  # noqa: F841
    raw, _ = synth.chemi_blot()
    p = str(tmp_path / "a.tif")
    tifffile.imwrite(p, raw)
    w = gui.MainWindow()
    w.ask_marker.setChecked(False)
    assert w.step == w.STEP_DETECT
    w.load_image(p)  # nothing drawn: the first tool is on
    assert w.step == w.STEP_DETECT and w.view.tool == "protein" and w.tool_seg.value() == "protein"
    rows = [w.step_list.item(i).data(0) for i in range(w.step_list.count())]
    assert rows[0].startswith("1  검출") and rows[1].startswith("2  레인") and rows[2].startswith("3  마커")
    assert w.step_list.currentRow() == 0
    w.step_list.setCurrentRow(2)
    assert w.step == w.STEP_MARKER and w.view.tool == "marker"
    w.step_list.setCurrentRow(1)
    assert w.step == w.STEP_LANES

    # reference lines from the automatic search
    w.detect(auto=True)
    lanes_, prots = copy.deepcopy(w.analysis.lane_lines), copy.deepcopy(w.analysis.protein_lines)
    assert lanes_ and prots
    w.load_image(p, detect=False)
    w.analysis.protein_lines.extend(copy.deepcopy(prots[:1]))
    w.step_list.setCurrentRow(0)
    assert w.view.tool == "lane"  # protein line drawn: the next tool
    w.coach.set_state(0, 1)
    assert "#34c759" in w.coach.rows[0][0].styleSheet() and "#0a66d6" in w.coach.rows[1][0].styleSheet()
    w.analysis.lane_lines.extend(copy.deepcopy(lanes_))
    w.refresh_lines_card()
    assert w.find_btn.isEnabled()
    w.tool_seg.set_value("lane", emit=True)
    w.find_bands_clicked()
    assert w.analysis.bands and w.view.tool == "select" and w.tool_seg.value() == "select"
    w.switch_doc(0)  # boxes found: 선택
    assert w.view.tool == "select"
