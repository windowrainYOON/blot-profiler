"""'Figure 만들기' editor (a main-window tab): edit and export a publication-style blot figure."""

from __future__ import annotations

import io
import os
from typing import List, Optional

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt
from matplotlib.figure import Figure

from . import core, figure
from .ui import glass, theme
from .i18n import _t  # noqa: E402
from .ui.controls import ElideLabel as _controls_elide, WrapCheckBox as _controls_wrap, fit_inspector, tip_choices  # noqa: E402

FONTS = ["Arial", "Helvetica", "Times New Roman", "AppleGothic"]
PREVIEW_DPI = 200


def _gray_qimage(a01: np.ndarray) -> QtGui.QImage:
    a = np.ascontiguousarray((np.clip(a01, 0, 1) * 255).astype(np.uint8))
    h, w = a.shape
    return QtGui.QImage(a.data, w, h, w, QtGui.QImage.Format_Grayscale8).copy()


def _spin(lo, hi, val, step=1.0, decimals=None, suffix=""):
    w = QtWidgets.QSpinBox() if decimals is None else QtWidgets.QDoubleSpinBox()
    if decimals is not None:
        w.setDecimals(decimals)
    w.setRange(lo, hi)
    w.setSingleStep(step)
    w.setValue(val)
    if suffix:
        w.setSuffix(suffix)
    w.setKeyboardTracking(False)
    return w


IMAGE_EXT = (".tif", ".tiff", ".png", ".jpg", ".jpeg", ".json", ".blotproj")


def _dropped_paths(e) -> List[str]:
    md = e.mimeData()
    if not md.hasUrls():
        return []
    return [u.toLocalFile() for u in md.urls() if u.toLocalFile().lower().endswith(IMAGE_EXT)]


class StripRegionItem(QtWidgets.QGraphicsRectItem):
    """The marker strip used in the figure: x range (and vertical offset) on the marker image.

    Drag the inside to move it (left/right, and up/down = offset), drag the left
    or right edge to resize. ``on_change(x0, x1, dy)`` is called on release, in
    marker pixels. Place it in marker-image coordinates (parent = marker pixmap).
    """

    def __init__(self, x0, x1, dy, height, width_limit, on_change, parent=None):
        super().__init__(0, 0, max(2, x1 - x0), height, parent)
        self.setPos(x0, dy)
        self.limit = width_limit
        self.on_change = on_change
        pen = QtGui.QPen(QtGui.QColor("#1e88ff"), 2)
        pen.setCosmetic(True)
        self.setPen(pen)
        self.setBrush(QtGui.QColor(30, 136, 255, 40))
        self.setFlags(QtWidgets.QGraphicsItem.ItemIsMovable | QtWidgets.QGraphicsItem.ItemSendsGeometryChanges)
        self.setAcceptHoverEvents(True)
        self.setCursor(Qt.SizeAllCursor)
        self.setToolTip(_t("마커 띠 영역: 끌어서 옮기기(위아래 = 세로 위치 보정), 왼쪽/오른쪽 가장자리를 끌어서 폭 조절"))
        self.setZValue(5)
        self._edge = None

    def _edge_at(self, x):
        scale = self.scene().views()[0].transform().m11() if self.scene() and self.scene().views() else 1.0
        tol = 6.0 / max(scale, 1e-6)
        if abs(x) <= tol:
            return "l"
        if abs(x - self.rect().width()) <= tol:
            return "r"
        return None

    def hoverMoveEvent(self, e):
        self.setCursor(Qt.SizeHorCursor if self._edge_at(e.pos().x()) else Qt.SizeAllCursor)
        super().hoverMoveEvent(e)

    def mousePressEvent(self, e):
        self._edge = self._edge_at(e.pos().x()) if e.button() == Qt.LeftButton else None
        if self._edge:
            self._start = (self.pos().x(), self.rect().width())
            e.accept()
            return
        super().mousePressEvent(e)

    def mouseMoveEvent(self, e):
        if not self._edge:
            super().mouseMoveEvent(e)
            return
        x = self.mapToParent(e.pos()).x() if self.parentItem() else e.scenePos().x()
        x0, w = self._start
        if self._edge == "l":
            nx = min(max(0.0, x), x0 + w - 2)
            self.setRect(0, 0, x0 + w - nx, self.rect().height())
            self.setPos(nx, self.pos().y())
        else:
            self.setRect(0, 0, max(2.0, min(x, self.limit) - x0), self.rect().height())
        e.accept()

    def itemChange(self, change, value):
        if change == QtWidgets.QGraphicsItem.ItemPositionChange and not self._edge:
            v = QtCore.QPointF(value)
            v.setX(min(max(0.0, v.x()), self.limit - self.rect().width()))
            return v
        return super().itemChange(change, value)

    def mouseReleaseEvent(self, e):
        super().mouseReleaseEvent(e)
        self._edge = None
        x0 = int(round(self.pos().x()))
        vals = (x0, x0 + int(round(self.rect().width())), int(round(self.pos().y())))
        cb = self.on_change
        # the views are rebuilt in the callback, which deletes this item: run it after this event
        QtCore.QTimer.singleShot(0, lambda: cb(*vals))


class ReferenceView(QtWidgets.QGraphicsView):
    """Marker image and blot side by side; click to add a kDa mark at that height."""

    clicked = QtCore.Signal(float)  # y in blot pixels
    markerDropped = QtCore.Signal(str)
    regionDrawn = QtCore.Signal(int, int)  # x0, x1 on the marker image

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAcceptDrops(True)
        self.setScene(QtWidgets.QGraphicsScene(self))
        self.setRenderHints(QtGui.QPainter.Antialiasing | QtGui.QPainter.SmoothPixmapTransform)
        self.setBackgroundBrush(theme.region_color("canvas"))
        self.setTransformationAnchor(QtWidgets.QGraphicsView.AnchorUnderMouse)
        self.setMouseTracking(True)
        self.cursor_line: Optional[QtWidgets.QGraphicsLineItem] = None
        self.width_px = 0
        self.mode = "kda"  # "kda": click adds a kDa mark; "region": drag draws the marker strip region
        self.marker_w = 0
        self._band = None

    def wheelEvent(self, e):
        if e.modifiers() & (Qt.ControlModifier | Qt.MetaModifier):
            f = 1.0015 ** e.angleDelta().y()
            self.scale(f, f)
        else:
            super().wheelEvent(e)

    def mouseMoveEvent(self, e):
        if self._band is not None:
            x = self.mapToScene(e.position().toPoint()).x()
            a, b = sorted((self._band[0], x))
            self._band[1].setRect(a, 0, b - a, self.sceneRect().height())
        if self.cursor_line is not None:
            y = self.mapToScene(e.position().toPoint()).y()
            self.cursor_line.setLine(0, y, self.width_px, y)
        super().mouseMoveEvent(e)

    def mousePressEvent(self, e):
        if e.button() == Qt.LeftButton:
            p = self.mapToScene(e.position().toPoint())
            item = self.itemAt(e.position().toPoint())
            if isinstance(item, StripRegionItem):
                super().mousePressEvent(e)  # move / resize the region
                return
            if self.mode == "region" and 0 <= p.x() <= self.marker_w:
                self._band = (p.x(), self.scene().addRect(p.x(), 0, 1, 1, QtGui.QPen(QtGui.QColor("#e65100"), 0)))
                return
            if self.mode == "kda":
                self.clicked.emit(p.y())
            return
        super().mousePressEvent(e)

    def mouseReleaseEvent(self, e):
        if self._band is not None:
            x_start, rect = self._band
            self._band = None
            x_end = self.mapToScene(e.position().toPoint()).x()
            self.scene().removeItem(rect)
            a, b = sorted((x_start, x_end))
            a, b = max(0, int(a)), min(self.marker_w, int(b))
            if b - a >= 3:
                self.regionDrawn.emit(a, b)
            return
        super().mouseReleaseEvent(e)

    def dragEnterEvent(self, e):
        if _dropped_paths(e):
            e.acceptProposedAction()

    def dragMoveEvent(self, e):
        if _dropped_paths(e):
            e.acceptProposedAction()

    def dropEvent(self, e):
        paths = _dropped_paths(e)
        if paths:
            e.acceptProposedAction()
            self.markerDropped.emit(paths[0])

    def fit(self):
        r = self.scene().itemsBoundingRect()
        if not r.isEmpty():
            self.fitInView(r, Qt.KeepAspectRatio)


class MiniToolbar(QtWidgets.QFrame):
    """Small floating bar above a selected text (mockup board 3): size −/+, bold, italic, angle."""

    action = QtCore.Signal(str, object)  # ("size"|"bigger"|"smaller"|"bold"|"italic"|"rot"|"align", value)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("fig_minibar")
        self.setStyleSheet(
            "#fig_minibar { background: palette(base); border: 1px solid rgba(0,0,0,0.18); border-radius: 8px; }"
            "#fig_minibar QToolButton { border: 0; border-radius: 5px; padding: 2px 6px; min-width: 18px; }"
            "#fig_minibar QToolButton:checked { background: rgba(10,102,214,0.16); color: #0a66d6; }"
            "#fig_minibar QToolButton:hover { background: rgba(0,0,0,0.06); }")
        lay = QtWidgets.QHBoxLayout(self)
        lay.setContentsMargins(3, 3, 3, 3)
        lay.setSpacing(1)

        def btn(text, tip, fn, checkable=False):
            b = QtWidgets.QToolButton()
            b.setText(text)
            b.setToolTip(tip)
            b.setCheckable(checkable)
            b.setFocusPolicy(Qt.NoFocus)
            b.clicked.connect(fn)
            lay.addWidget(b)
            return b

        self.size_btn = btn("8 pt", _t("글자 크기"), self._ask_size)
        btn("A−", _t("작게 (⌘−)"), lambda: self.action.emit("smaller", None))
        btn("A+", _t("크게 (⌘+)"), lambda: self.action.emit("bigger", None))
        self._sep(lay)
        self.bold_btn = btn("B", _t("굵게 (⌘B)"), lambda on: self.action.emit("bold", on), True)
        f = self.bold_btn.font()
        f.setBold(True)
        self.bold_btn.setFont(f)
        self.italic_btn = btn("I", _t("기울임 (⌘I)"), lambda on: self.action.emit("italic", on), True)
        f = self.italic_btn.font()
        f.setItalic(True)
        self.italic_btn.setFont(f)
        self._sep(lay)
        self.rot_btn = QtWidgets.QToolButton()
        self.rot_btn.setText("0° ↻")
        self.rot_btn.setToolTip(_t("각도"))
        self.rot_btn.setFocusPolicy(Qt.NoFocus)
        self.rot_btn.setPopupMode(QtWidgets.QToolButton.InstantPopup)
        m = QtWidgets.QMenu(self.rot_btn)
        for a in (0, 30, 45, 60, 90, -30, -45, -90):
            m.addAction(f"{a}°", lambda a=a: self.action.emit("rot", float(a)))
        self.rot_btn.setMenu(m)
        lay.addWidget(self.rot_btn)
        self.hide()

    @staticmethod
    def _sep(lay):
        s = QtWidgets.QFrame()
        s.setFixedSize(1, 16)
        s.setStyleSheet("background: rgba(0,0,0,0.14);")
        lay.addWidget(s)

    def _ask_size(self):
        v, ok = QtWidgets.QInputDialog.getDouble(self, _t("글자 크기"), _t("크기 (pt):"), self._size, 3.0, 72.0, 1)
        if ok:
            self.action.emit("size", float(v))

    def set_state(self, st: dict):
        self._size = float(st.get("size", 8.0))
        self.size_btn.setText(f"{self._size:g} pt" + (" *" if st.get("mixed") else ""))
        for b, k in ((self.bold_btn, "bold"), (self.italic_btn, "italic")):
            b.blockSignals(True)
            b.setChecked(bool(st.get(k)))
            b.blockSignals(False)
        self.rot_btn.setText(f"{float(st.get('rot', 0) or 0):g}° ↻")
        self.adjustSize()


class ElideCheckBox(QtWidgets.QCheckBox):
    """A check box whose text is cut with … to the width it gets (long image names in the
    narrow Figure sidebar, 1.4.3); the whole text is in the tooltip."""

    def __init__(self, text, parent=None):
        super().__init__(text, parent)
        self._full = text
        self.setToolTip(text)
        self.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Fixed)

    def full_text(self):
        return self._full

    def sizeHint(self):
        sh = super().sizeHint()
        return QtCore.QSize(min(sh.width(), 120), sh.height())

    def minimumSizeHint(self):
        sh = super().minimumSizeHint()
        return QtCore.QSize(40, sh.height())

    def resizeEvent(self, e):
        super().resizeEvent(e)
        box = self.style().pixelMetric(QtWidgets.QStyle.PM_IndicatorWidth) + \
            self.style().pixelMetric(QtWidgets.QStyle.PM_CheckBoxLabelSpacing) + 4
        t = self.fontMetrics().elidedText(self._full, Qt.ElideMiddle, max(10, self.width() - box))
        if t != self.text():
            self.setText(t)


class PreviewLabel(QtWidgets.QLabel):
    """Rendered figure, edited directly like slides (mockup boards 1–3, 2-1; no edit mode).

    Click: select a text, a lane cell, a tier (its ⋮⋮ grip), a panel or the marker strip.
    Drag a text: move it; its corner squares: font size; the circle above it: angle.
    Drag across lane cells (or across a panel): select several lanes; right-click for groups.
    Drag a tier's grip up/down: move the whole tier (also between or under the blots).
    Drag a group bar up/down: only that bar goes to another group tier, or to a new one between
    two rows (1.4.9). Drag on empty paper: select by rectangle.
    Double-click, Enter or just typing: edit the text in place (several cells at once).
    """

    edited = QtCore.Signal(str, str, float)  # edge (top/bottom/left/right), protein, delta in inches
    textMoved = QtCore.Signal(str, float, float)  # key, dx, dy (inches)
    stripMoved = QtCore.Signal(float)  # dx (inches)
    contextRequested = QtCore.Signal(dict, QtCore.QPoint)  # selection, global position
    filesDropped = QtCore.Signal(list)
    objectSelected = QtCore.Signal(dict)
    textCommitted = QtCore.Signal(dict, str)  # selection (text / texts / cells), new text
    textResized = QtCore.Signal(str, float)  # key, factor
    textRotated = QtCore.Signal(str, float)  # key, angle (degrees, counter-clockwise)
    groupResized = QtCore.Signal(int, int, int, int)  # tier, group, first lane, last lane
    stackMoved = QtCore.Signal(str, object, int)  # 1.4.9: "tier"/"panel", tier index / row, insertion point in stack_items()
    barMoved = QtCore.Signal(int, int, object, int)  # 1.4.9: tier, group, ("tier", ti) | ("new", insertion point), lane shift
    keyAction = QtCore.Signal(str, dict)  # "delete" | "bold" | "italic" | "bigger" | "smaller" | "dup", selection
    toolAction = QtCore.Signal(str, object, dict)  # mini toolbar: action, value, selection

    GRIP_W = 12
    HANDLE = 7
    BLUE = QtGui.QColor("#0a66d6")
    PINK = QtGui.QColor("#ff2d78")
    PAPER_PAD = 22  # white paper around the figure on the canvas; the tier grips sit in it

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAlignment(Qt.AlignCenter)
        self.setMouseTracking(True)
        self.setAcceptDrops(True)
        self.setFocusPolicy(Qt.StrongFocus)
        self.layout_ = {"panels": [], "texts": [], "strips": [], "size": (1.0, 1.0)}
        self.drag = None  # dict describing the drag in progress
        self.cur = None
        self.selected: Optional[dict] = None
        self.hover = None  # (x, y, w, h) inches
        self._press = None
        self._snap_x = None
        self.text_getter = lambda sel: None  # set by the editor: current text of a selection (None = not editable)
        self.style_getter = lambda sel: {}  # size / bold / italic / rot for the mini toolbar
        self.editor = QtWidgets.QLineEdit(self)
        self.editor.setObjectName("fig_inline")
        self.editor.setFrame(False)
        self.editor.setAlignment(Qt.AlignCenter)
        self.editor.setStyleSheet("#fig_inline { background: white; color: black; border: 1.5px dashed #0a66d6; "
                                  "padding: 0 2px; selection-background-color: rgba(10,102,214,0.35); }")
        self.editor.hide()
        self.editor.installEventFilter(self)
        self._edit_sel = None
        self.minibar = MiniToolbar(self)
        self.minibar.action.connect(lambda a, v: self.selected and self.toolAction.emit(a, v, dict(self.selected)))

    # ------------------------------------------------------------ geometry
    def set_layout(self, layout):
        self.layout_ = layout
        self._place_overlays()
        self.update()

    def _k(self):
        pm = self.pixmap()
        if pm is None or pm.isNull():
            return 0.0, 0.0, 0.0
        k = pm.width() / max(self.layout_["size"][0], 1e-6)  # screen px per inch
        return k, (self.width() - pm.width()) / 2.0, (self.height() - pm.height()) / 2.0

    def to_in(self, pos):
        k, ox, oy = self._k()
        if not k:
            return None
        return (pos.x() - ox) / k, (pos.y() - oy) / k

    def to_screen(self, r) -> QtCore.QRectF:
        k, ox, oy = self._k()
        x, y, w, h = r
        return QtCore.QRectF(ox + x * k, oy + y * k, w * k, h * k)

    def texts(self):
        return self.layout_.get("texts", [])

    def text_by_key(self, key):
        return next((t for t in self.texts() if t["key"] == key), None)

    @staticmethod
    def text_rect(t):
        return (t["x0"], t["y0"], t["x1"] - t["x0"], t["y1"] - t["y0"])

    def tiers(self):
        return self.layout_.get("tiers", [])

    def tier(self, ti):
        return next((t for t in self.tiers() if t["ti"] == ti), None)

    def lane_xs(self):
        return self.layout_.get("lane_xs", [])

    def pitch(self):
        return float(self.layout_.get("pitch") or 0.2)

    def cell_rect(self, ti, li):
        t, xs = self.tier(ti), self.lane_xs()
        if t is None or li >= len(xs) or not np.isfinite(xs[li]):
            return None
        w = 0.86 * self.pitch()
        return (xs[li] - w / 2, t["y0"] + 0.01, w, t["y1"] - t["y0"] - 0.01)

    def tier_rect(self, ti):
        t, xs = self.tier(ti), [x for x in self.lane_xs() if np.isfinite(x)]
        if t is None or not xs:
            return None
        x0, x1 = min(xs) - self.pitch() / 2, max(xs) + self.pitch() / 2
        for tx in self.texts():
            if tx["key"] == f"cond:{ti}":
                x0, x1 = min(x0, tx["x0"]), max(x1, tx["x1"])
        return (x0 - 0.02, t["y0"], x1 - x0 + 0.04, t["y1"] - t["y0"])

    def grip_rect_screen(self, ti) -> Optional[QtCore.QRectF]:
        t = self.tier(ti)
        if t is None:
            return None
        k, ox, oy = self._k()
        y0, y1 = oy + t["y0"] * k, oy + t["y1"] * k
        h = max(14.0, y1 - y0 - 2)
        cy = (y0 + y1) / 2
        return QtCore.QRectF(ox - self.PAPER_PAD + 4, cy - h / 2, self.GRIP_W, h)

    def movable_panels(self):
        """Panels that can be dragged up/down (two or more blots in the figure)."""
        ps = self.layout_.get("panels", []) if self.layout_ else []
        return ps if len(ps) > 1 else []

    def panel_grip_rect_screen(self, pn) -> QtCore.QRectF:
        k, ox, oy = self._k()
        y0, y1 = oy + pn["y"] * k, oy + (pn["y"] + pn["h"]) * k
        h = max(14.0, y1 - y0 - 2)
        cy = (y0 + y1) / 2
        return QtCore.QRectF(ox - self.PAPER_PAD + 4, cy - h / 2, self.GRIP_W, h)

    def _panel_drop_index(self, y) -> Optional[int]:
        ps = self.movable_panels()
        if not ps:
            return None
        return sum(1 for p in ps if p["y"] + p["h"] / 2 < y)

    def stack_items(self) -> List[dict]:
        """Everything stacked from top to bottom (1.4.9): tiers, blot panels and number rows,
        each {kind, id, y0, y1} (id: tier index, panel row, number row index)."""
        lay = self.layout_ or {}
        items = [{"kind": "tier", "id": t["ti"], "y0": t["y0"], "y1": t["y1"]} for t in lay.get("tiers", [])]
        items += [{"kind": "panel", "id": p["row"], "y0": p["y"], "y1": p["y"] + p["h"]} for p in lay.get("panels", [])]
        items += [{"kind": "num", "id": n["idx"], "y0": n["y0"], "y1": n["y1"]} for n in lay.get("nums", [])]
        return sorted(items, key=lambda it: it["y0"])

    def stack_drop_index(self, y) -> Optional[int]:
        items = self.stack_items()
        if not items:
            return None
        return sum(1 for it in items if (it["y0"] + it["y1"]) / 2 < y)

    def stack_drop_y(self, n) -> float:
        items = self.stack_items()
        if n <= 0:
            return items[0]["y0"] - 0.01
        if n >= len(items):
            return items[-1]["y1"] + 0.01
        return (items[n - 1]["y1"] + items[n]["y0"]) / 2

    def stack_index(self, kind, ident) -> Optional[int]:
        return next((i for i, it in enumerate(self.stack_items()) if it["kind"] == kind and it["id"] == ident), None)

    def bar_lanes(self, b):
        p = self.pitch()
        return self.nearest_lane(b["xa"] + 0.42 * p), self.nearest_lane(b["xb"] - 0.42 * p)

    def bar_target(self, d, now):
        """Where a dragged group bar would go: {"to": ("same",) | ("tier", ti) | ("new", n), "shift", "ok"}."""
        b = next((b for b in self.layout_.get("bars", []) if b["ti"] == d["ti"] and b["gi"] == d["gi"]), None)
        if b is None:
            return None
        first, last = self.bar_lanes(b)
        n = len(self.lane_xs())
        if first is None or last is None:
            return None
        shift = int(round((now[0] - d["start"][0]) / max(self.pitch(), 1e-6)))
        shift = max(-first, min(n - 1 - last, shift))
        lo, hi = first + shift, last + shift
        k, _, _ = self._k()
        y = now[1]
        if abs(y - d["start"][1]) * k < 6:  # mostly sideways: the bar stays in its tier
            return {"to": ("same",), "shift": shift, "ok": True, "lanes": (lo, hi)}
        for t in self.tiers():
            if not t["y0"] <= y <= t["y1"]:
                continue
            f = (y - t["y0"]) / max(t["y1"] - t["y0"], 1e-6)
            if t["kind"] == "groups" and 0.25 <= f <= 0.75:  # the middle of a group tier: into it
                if t["ti"] == d["ti"]:
                    return {"to": ("same",), "shift": shift, "ok": True, "lanes": (lo, hi)}
                ok = True
                for o in self.layout_.get("bars", []):
                    if o["ti"] == t["ti"]:
                        a_, b_ = self.bar_lanes(o)
                        if a_ is not None and b_ is not None and not (b_ < lo or a_ > hi):
                            ok = False
                return {"to": ("tier", t["ti"]), "shift": shift, "ok": ok, "lanes": (lo, hi)}
            i = self.stack_index("tier", t["ti"])  # its upper / lower edge: a new tier there
            if i is not None:
                return {"to": ("new", i + (0 if f < 0.5 else 1)), "shift": shift, "ok": True, "lanes": (lo, hi)}
        ni = self.stack_drop_index(y)
        if ni is None:
            return None
        return {"to": ("new", ni), "shift": shift, "ok": True, "lanes": (lo, hi)}

    def lane_at(self, x_in) -> Optional[int]:
        xs = self.lane_xs()
        best = None
        for li, x in enumerate(xs):
            if np.isfinite(x) and abs(x - x_in) <= 0.5 * self.pitch():
                if best is None or abs(x - x_in) < abs(xs[best] - x_in):
                    best = li
        return best

    def nearest_lane(self, x_in) -> Optional[int]:
        xs = [(li, x) for li, x in enumerate(self.lane_xs()) if np.isfinite(x)]
        return min(xs, key=lambda q: abs(q[1] - x_in))[0] if xs else None

    def cell_at(self, pos):
        """(tier, lane) of a name-tier cell under ``pos``."""
        p = self.to_in(pos)
        if p is None:
            return None
        x, y = p
        for t in self.tiers():
            if t["kind"] == "lanes" and t["y0"] <= y <= t["y1"]:
                li = self.lane_at(x)
                if li is not None:
                    return t["ti"], li
        for tx in self.texts():  # rotated lane texts can stick out of their row
            if tx["key"].startswith("lane:") and tx["x0"] <= x <= tx["x1"] and tx["y0"] <= y <= tx["y1"]:
                _, ti, li = tx["key"].split(":")
                return int(ti), int(li)
        return None

    def hit_text(self, pos):
        p_in = self.to_in(pos)
        if p_in is None:
            return None
        k, _, _ = self._k()
        x, y = p_in
        pad = 2.0 / k
        best = None
        for t in self.texts():
            if t["key"].startswith("lane:"):
                continue
            if t["x0"] - pad <= x <= t["x1"] + pad and t["y0"] - pad <= y <= t["y1"] + pad:
                area = (t["x1"] - t["x0"]) * (t["y1"] - t["y0"])
                if best is None or area < best[0]:
                    best = (area, t)
        return best[1] if best else None

    def hit_bar(self, pos, tight=False):
        p = self.to_in(pos)
        if p is None:
            return None
        k, _, _ = self._k()
        x, y = p
        tol = 3.5 if tight else 5
        for b in self.layout_.get("bars", []):
            if b["xa"] - 3 / k <= x <= b["xb"] + 3 / k and abs(y - b["y"]) <= tol / k:
                return b
        return None

    def hit_panel(self, pos):
        p = self.to_in(pos)
        if p is None:
            return None
        x, y = p
        pw = self.layout_.get("panel_w", 0)
        for pn in self.layout_["panels"]:
            if pn["x_blot"] <= x <= pn["x_blot"] + pw and pn["y"] <= y <= pn["y"] + pn["h"]:
                return pn
        return None

    def hit_strip(self, pos):
        p = self.to_in(pos)
        if p is None:
            return None
        x, y = p
        for st in self.layout_.get("strips", []):
            if st["x"] <= x <= st["x"] + st["w"] and st["y"] <= y <= st["y"] + st["h"]:
                return st
        return None

    def hit_object(self, pos) -> Optional[dict]:
        """What a click at ``pos`` selects."""
        c = self.cell_at(pos)
        if c:
            return {"kind": "cells", "ti": c[0], "lanes": [c[1]]}
        t = self.hit_text(pos)
        if t:
            return {"kind": "text", "key": t["key"]}
        b = self.hit_bar(pos)
        if b:
            return {"kind": "text", "key": f"group:{b['ti']}:{b['gi']}"}
        if self.hit_strip(pos):
            return {"kind": "strip"}
        pn = self.hit_panel(pos)
        if pn:
            return {"kind": "panel", "row": pn["row"]}
        return None

    # ------------------------------------------------------------ selection
    def select(self, sel: Optional[dict]):
        self.finish_edit()
        self.selected = sel
        self._place_overlays()
        self.update()
        if sel:
            self.objectSelected.emit(sel)

    def _sel_keys(self, sel=None):
        sel = sel if sel is not None else (self.selected or {})
        if sel.get("kind") == "text":
            return [sel["key"]]
        if sel.get("kind") == "texts":
            return list(sel["keys"])
        if sel.get("kind") == "cells":
            return [f"lane:{sel['ti']}:{li}" for li in sel["lanes"]]
        return []

    def _selected_rects(self, sel=None):
        sel = sel if sel is not None else (self.selected or {})
        L = self.layout_
        kind = sel.get("kind")
        if kind in ("text", "texts"):
            out = []
            for key in self._sel_keys(sel):
                t = self.text_by_key(key)
                if t:
                    out.append(self.text_rect(t))
            return out
        if kind == "cells":
            return [r for r in (self.cell_rect(sel["ti"], li) for li in sel["lanes"]) if r]
        if kind == "tier":
            r = self.tier_rect(sel["ti"])
            return [r] if r else []
        if kind == "strip":
            return [(st["x"], st["y"], st["w"], st["h"]) for st in L.get("strips", [])]
        if kind == "panel":
            return [(p["x_blot"], p["y"], L.get("panel_w", 0), p["h"]) for p in L["panels"] if p["row"] == sel["row"]]
        if kind == "blot":
            own = [p for p in L.get("panels", []) if not p.get("doc")]
            if own:
                y0 = min(p["y"] for p in own)
                y1 = max(p["y"] + p["h"] for p in own)
                return [(own[0]["x_blot"], y0, L.get("panel_w", 0), y1 - y0)]
        return []

    def _union_screen(self, rects) -> Optional[QtCore.QRectF]:
        u = None
        for r in rects:
            q = self.to_screen(r)
            u = q if u is None else u.united(q)
        return u

    def single_text(self):
        sel = self.selected or {}
        if sel.get("kind") == "text":
            return self.text_by_key(sel["key"])
        if sel.get("kind") == "cells" and len(sel["lanes"]) == 1:
            return self.text_by_key(f"lane:{sel['ti']}:{sel['lanes'][0]}")
        return None

    def _place_overlays(self):
        """The mini toolbar above the selected text(s) and the inline editor over them."""
        sel = self.selected or {}
        k, _, _ = self._k()
        u = self._union_screen(self._selected_rects()) if k else None
        show_bar = bool(u) and sel.get("kind") in ("text", "texts", "cells", "tier") and not self.drag
        if show_bar:
            self.minibar.set_state(self.style_getter(sel) or {})
            self.minibar.adjustSize()
            x = int(max(2, min(self.width() - self.minibar.width() - 2, u.left())))
            y = int(u.top() - self.minibar.height() - (26 if self.single_text() is not None else 8))
            if y < 2:
                y = int(u.bottom() + 8)
            self.minibar.move(x, y)
            self.minibar.show()
            self.minibar.raise_()
        else:
            self.minibar.hide()
        if self.editor.isVisible() and u is not None:
            self.editor.setGeometry(u.adjusted(-6, -3, 6, 3).toRect())

    # ------------------------------------------------------------ in-place editing
    def editable(self, sel=None) -> bool:
        sel = sel or self.selected
        return bool(sel) and sel.get("kind") in ("text", "texts", "cells") and self.text_getter(sel) is not None

    def start_edit(self, initial: Optional[str] = None):
        sel = self.selected
        if not self.editable(sel):
            return False
        u = self._union_screen(self._selected_rects())
        if u is None:
            return False
        cur = self.text_getter(sel) or ""
        self._edit_sel = dict(sel)
        self.editor.setText(cur if initial is None else initial)
        f = self.editor.font()
        k, _, _ = self._k()
        st = self.style_getter(sel) or {}
        f.setPixelSize(max(9, int(float(st.get("size", 8.0)) / 72.0 * k)))
        f.setBold(bool(st.get("bold")))
        self.editor.setFont(f)
        r = u.adjusted(-6, -3, 6, 3)
        r.setWidth(max(r.width(), 60))
        self.editor.setGeometry(r.toRect())
        self.editor.show()
        self.editor.setFocus()
        if initial is None:
            self.editor.selectAll()
        else:
            self.editor.end(False)
        self.minibar.hide()
        self.update()
        return True

    def finish_edit(self, commit: bool = True):
        if not self.editor.isVisible():
            return
        sel, self._edit_sel = self._edit_sel, None
        text = self.editor.text()
        self.editor.hide()
        self.setFocus()
        if commit and sel is not None and text != (self.text_getter(sel) or ""):
            self.textCommitted.emit(sel, text)
        self.update()

    def move_cell(self, d: int):
        """Tab / → in a name tier: the next cell (Shift+Tab / ←: the previous one)."""
        sel = self.selected or {}
        if sel.get("kind") != "cells" or not sel["lanes"]:
            return False
        n = len(self.lane_xs())
        li = (max(sel["lanes"]) + 1) if d > 0 else (min(sel["lanes"]) - 1)
        if 0 <= li < n:
            self.select({"kind": "cells", "ti": sel["ti"], "lanes": [li]})
            return True
        return False

    def move_tier_cell(self, d: int):
        """↑ / ↓ in a name tier: the same lane in the name tier above / below."""
        sel = self.selected or {}
        if sel.get("kind") != "cells":
            return False
        lane_tiers = [t["ti"] for t in self.tiers() if t["kind"] == "lanes"]
        if sel["ti"] not in lane_tiers:
            return False
        i = lane_tiers.index(sel["ti"]) + d
        if 0 <= i < len(lane_tiers):
            self.select({"kind": "cells", "ti": lane_tiers[i], "lanes": list(sel["lanes"])})
            return True
        return False

    def eventFilter(self, obj, e):
        if obj is self.editor:
            if e.type() == QtCore.QEvent.KeyPress:
                key = e.key()
                if key in (Qt.Key_Return, Qt.Key_Enter):
                    self.finish_edit()
                    return True
                if key == Qt.Key_Escape:
                    self.finish_edit(commit=False)
                    return True
                if key in (Qt.Key_Tab, Qt.Key_Backtab):
                    self.finish_edit()
                    QtCore.QTimer.singleShot(0, lambda b=key == Qt.Key_Backtab: self.move_cell(-1 if b else 1)
                                             and self.start_edit())
                    return True
            elif e.type() == QtCore.QEvent.FocusOut and self.editor.isVisible():
                QtCore.QTimer.singleShot(0, lambda: self.editor.hasFocus() or self.finish_edit())
        return super().eventFilter(obj, e)

    def focusNextPrevChild(self, nxt):  # Tab moves between cells, not out of the preview
        if (self.selected or {}).get("kind") == "cells":
            return False
        return super().focusNextPrevChild(nxt)

    # ------------------------------------------------------------ handles
    def _handle_points(self, r: QtCore.QRectF):
        c = r.center()
        return {"tl": r.topLeft(), "tr": r.topRight(), "bl": r.bottomLeft(), "br": r.bottomRight(),
                "t": QtCore.QPointF(c.x(), r.top()), "b": QtCore.QPointF(c.x(), r.bottom()),
                "l": QtCore.QPointF(r.left(), c.y()), "r": QtCore.QPointF(r.right(), c.y())}

    def _text_frame(self, t) -> QtCore.QRectF:
        return self.to_screen(self.text_rect(t)).adjusted(-3, -2, 3, 2)

    def _rot_handle(self, t) -> QtCore.QPointF:
        r = self._text_frame(t)
        return QtCore.QPointF(r.center().x(), r.top() - 16)

    def hit_handle(self, pos):
        """A handle of the current selection (or a tier grip) under ``pos``."""
        pf = QtCore.QPointF(pos)
        near = lambda p, d=6.0: abs(p.x() - pf.x()) <= d and abs(p.y() - pf.y()) <= d  # noqa: E731
        for t in self.tiers():
            g = self.grip_rect_screen(t["ti"])
            if g is not None and g.adjusted(-3, 0, 3, 0).contains(pf):
                return {"type": "grip", "ti": t["ti"]}
        for pn in self.movable_panels():
            if self.panel_grip_rect_screen(pn).adjusted(-3, 0, 3, 0).contains(pf):
                return {"type": "pgrip", "row": pn["row"]}
        sel = self.selected or {}
        t = self.single_text()
        if t is not None and sel.get("kind") == "text":
            if near(self._rot_handle(t)):
                return {"type": "rotate", "key": t["key"]}
            for name, p in self._handle_points(self._text_frame(t)).items():
                if name in ("tl", "tr", "bl", "br") and near(p):
                    return {"type": "resize", "key": t["key"], "corner": name}
        if sel.get("kind") == "text" and sel["key"].startswith("group:"):
            _, ti, gi = sel["key"].split(":")
            for b in self.layout_.get("bars", []):
                if b["ti"] == int(ti) and b["gi"] == int(gi):
                    k, ox, oy = self._k()
                    for end, x in (("first", b["xa"]), ("last", b["xb"])):
                        if near(QtCore.QPointF(ox + x * k, oy + b["y"] * k), 7):
                            return {"type": "bar_end", "ti": b["ti"], "gi": b["gi"], "end": end}
        if sel.get("kind") in ("panel", "blot"):
            p_in = self.to_in(pos)
            k, _, _ = self._k()
            tol = 5.0 / k
            x, y = p_in
            pw = self.layout_.get("panel_w", 0)
            rows = [p for p in self.layout_["panels"]
                    if sel.get("kind") == "blot" and not p.get("doc") or p["row"] == sel.get("row")]
            for p in rows:
                xl = p.get("fx", p["x_blot"])  # another image's blot: its frame as drawn
                xr = xl + p.get("fw", pw)
                if xl - tol <= x <= xr + tol:
                    if abs(y - p["y"]) < tol:
                        return {"type": "edge", "edge": "top", "panel": p}
                    if abs(y - (p["y"] + p["h"])) < tol:
                        return {"type": "edge", "edge": "bottom", "panel": p}
                if p["y"] - tol <= y <= p["y"] + p["h"] + tol:
                    if abs(x - xl) < tol:
                        return {"type": "edge", "edge": "left", "panel": p}
                    if abs(x - xr) < tol:
                        return {"type": "edge", "edge": "right", "panel": p}
        return None

    CURSORS = {"top": Qt.SizeVerCursor, "bottom": Qt.SizeVerCursor, "left": Qt.SizeHorCursor, "right": Qt.SizeHorCursor}

    # ------------------------------------------------------------ mouse
    def mouseMoveEvent(self, e):
        if getattr(self, "_pan", None) is not None:
            sa = self._scroll_area()
            d_ = e.globalPosition() - self._pan
            self._pan = e.globalPosition()
            if sa is not None:
                sa.horizontalScrollBar().setValue(int(sa.horizontalScrollBar().value() - d_.x()))
                sa.verticalScrollBar().setValue(int(sa.verticalScrollBar().value() - d_.y()))
            return
        pos = e.position().toPoint()
        if self.drag:
            self.cur = pos
            self._drag_move(pos)
            self.update()
            return
        h = self.hit_handle(pos)
        if h:
            cur = {"grip": Qt.OpenHandCursor, "pgrip": Qt.OpenHandCursor, "rotate": Qt.CrossCursor, "bar_end": Qt.SizeHorCursor}.get(h["type"])
            if h["type"] == "resize":
                cur = Qt.SizeFDiagCursor if h["corner"] in ("tl", "br") else Qt.SizeBDiagCursor
            if h["type"] == "edge":
                cur = self.CURSORS[h["edge"]]
            self.setCursor(cur)
        else:
            obj = self.hit_object(pos)
            if self.hit_bar(pos, tight=True):
                self.setCursor(Qt.OpenHandCursor)  # 1.4.9: a group bar is picked up by its line
            else:
                self.setCursor(Qt.SizeAllCursor if obj and obj["kind"] == "text" else Qt.ArrowCursor)
            rects = self._selected_rects(obj) if obj else []
            hov = rects[0] if rects else None
            if hov != self.hover:
                self.hover = hov
                self.update()
        super().mouseMoveEvent(e)

    def mousePressEvent(self, e):
        self.setFocus()
        if getattr(self, "_space", False) and e.button() == Qt.LeftButton:  # Space + drag: move
            self._pan = e.globalPosition()
            return
        if e.button() != Qt.LeftButton:
            super().mousePressEvent(e)
            return
        self.finish_edit()
        pos = e.position().toPoint()
        self._press = pos
        start = self.to_in(pos)
        if start is None:
            return
        mods = e.modifiers()
        h = self.hit_handle(pos)
        if h:
            if h["type"] == "grip":
                self.select({"kind": "tier", "ti": h["ti"]})
                self.setCursor(Qt.ClosedHandCursor)
            elif h["type"] == "pgrip":
                self.select({"kind": "panel", "row": h["row"]})
                self.setCursor(Qt.ClosedHandCursor)
            self.drag = dict(h, start=start)
            self.cur = pos
            return
        c = self.cell_at(pos)
        sel = self.selected or {}
        if c:
            ti, li = c
            if sel.get("kind") == "cells" and sel["ti"] == ti and (mods & (Qt.ShiftModifier | Qt.ControlModifier)):
                lanes = set(sel["lanes"])
                if mods & Qt.ControlModifier:
                    lanes ^= {li}
                else:
                    a = sel.get("anchor", sel["lanes"][0])
                    lanes = set(range(min(a, li), max(a, li) + 1))
                self.select({"kind": "cells", "ti": ti, "lanes": sorted(lanes) or [li], "anchor": sel.get("anchor", li)})
            else:
                self.select({"kind": "cells", "ti": ti, "lanes": [li], "anchor": li})
            self.drag = {"type": "cells", "ti": ti, "anchor": li, "start": start}
            self.cur = pos
            return
        b = self.hit_bar(pos, tight=True)  # 1.4.9: right on a group bar's line: drag the bar, not its text
        if b:
            self.select({"kind": "text", "key": f"group:{b['ti']}:{b['gi']}"})
            self.drag = {"type": "bar_move", "ti": b["ti"], "gi": b["gi"], "start": start}
            self.cur = pos
            return
        t = self.hit_text(pos)
        if t:
            keys = self._sel_keys()
            if mods & Qt.ShiftModifier and sel.get("kind") in ("text", "texts"):
                keys = sorted(set(keys) ^ {t["key"]})
                self.select({"kind": "texts", "keys": keys} if len(keys) > 1 else
                            {"kind": "text", "key": keys[0]} if keys else None)
            elif t["key"] not in keys:
                self.select({"kind": "text", "key": t["key"]})
            self.drag = {"type": "move", "keys": self._sel_keys(), "start": start}
            self.cur = pos
            return
        b = self.hit_bar(pos)
        if b:
            self.select({"kind": "text", "key": f"group:{b['ti']}:{b['gi']}"})
            self.drag = {"type": "bar_move", "ti": b["ti"], "gi": b["gi"], "start": start}
            self.cur = pos
            return
        if self.hit_strip(pos):
            self.select({"kind": "strip"})
            self.drag = {"type": "strip", "start": start}
            self.cur = pos
            return
        pn = self.hit_panel(pos)
        if pn:
            self.select({"kind": "panel", "row": pn["row"]})
            self.drag = {"type": "panel", "row": pn["row"], "start": start}
            self.cur = pos
            return
        self.select(None)
        self.objectSelected.emit({})
        self.drag = {"type": "band", "start": start}
        self.cur = pos

    def _lane_tier_for_panels(self):
        """The name tier a lane drag across a panel selects (the one right above the blot)."""
        lt = [t for t in self.tiers() if t["kind"] == "lanes"]
        return lt[-1]["ti"] if lt else None

    def _drag_move(self, pos):
        d = self.drag
        now = self.to_in(pos)
        if now is None:
            return
        if d["type"] == "cells":
            li = self.nearest_lane(now[0])
            if li is not None:
                a = d["anchor"]
                self.selected = {"kind": "cells", "ti": d["ti"], "lanes": list(range(min(a, li), max(a, li) + 1)), "anchor": a}
                self._place_overlays()
        elif d["type"] == "panel":
            ddx, ddy = abs(pos.x() - self._press.x()), abs(pos.y() - self._press.y())
            if not d.get("lanes") and (d.get("vmove") or (ddy > 5 and ddy > ddx)) and self.movable_panels():
                d["vmove"] = True  # 1.4.5: drag the blot up/down
                self.setCursor(Qt.ClosedHandCursor)
                self.update()
            elif not d.get("vmove") and ddx > 6 and self._lane_tier_for_panels() is not None:
                a, b = self.nearest_lane(d["start"][0]), self.nearest_lane(now[0])
                if a is not None and b is not None:
                    d["lanes"] = True
                    self.selected = {"kind": "cells", "ti": self._lane_tier_for_panels(),
                                     "lanes": list(range(min(a, b), max(a, b) + 1)), "anchor": a}
                    self._place_overlays()
        elif d["type"] == "bar_move":
            d["target"] = self.bar_target(d, now)
            self.setCursor(Qt.ClosedHandCursor)
            self.minibar.hide()
        elif d["type"] == "move":
            self._snap_x = None
            if len(d["keys"]) == 1:
                t = self.text_by_key(d["keys"][0])
                if t:
                    k, _, _ = self._k()
                    dx = now[0] - d["start"][0]
                    cands = [p["x_blot"] for p in self.layout_["panels"]]
                    cands += [p["x_blot"] + self.layout_.get("panel_w", 0) for p in self.layout_["panels"]]
                    cands += [(o["x0"] + o["x1"]) / 2 for o in self.texts() if o["key"] != t["key"]]
                    best = None
                    for edge in (t["x0"], t["x1"], (t["x0"] + t["x1"]) / 2):
                        for c in cands:
                            gap = (c - (edge + dx)) * k
                            if abs(gap) <= 5 and (best is None or abs(gap) < abs(best[0])):
                                best = (gap, c, c - edge)
                    if best and not (QtWidgets.QApplication.keyboardModifiers() & Qt.ControlModifier):
                        self._snap_x = (best[1], best[2])

    def mouseReleaseEvent(self, e):
        if getattr(self, "_pan", None) is not None:
            self._pan = None
            return
        if not self.drag or e.button() != Qt.LeftButton:
            super().mouseReleaseEvent(e)
            return
        d, self.drag = self.drag, None
        pos = e.position().toPoint()
        end = self.to_in(pos)
        self.cur = None
        snap, self._snap_x = self._snap_x, None
        self.unsetCursor()
        clicked = self._press is not None and (pos - self._press).manhattanLength() < 4
        self._place_overlays()
        self.update()
        if end is None:
            return
        dx, dy = end[0] - d["start"][0], end[1] - d["start"][1]
        typ = d["type"]
        if typ in ("cells",) or (typ == "panel" and d.get("lanes")):
            self.objectSelected.emit(self.selected or {})
            return
        if clicked:
            return
        if typ == "move":
            if snap is not None:
                dx = snap[1]
            for key in d["keys"]:
                self.textMoved.emit(key, dx, dy)
        elif typ == "strip":
            self.stripMoved.emit(dx)
        elif typ == "edge":
            self.edited.emit(d["edge"], d["panel"]["row"], dy if d["edge"] in ("top", "bottom") else dx)
        elif typ == "resize":
            t = self.text_by_key(d["key"])
            if t:
                cx, cy = (t["x0"] + t["x1"]) / 2, (t["y0"] + t["y1"]) / 2
                d0 = max(1e-4, np.hypot(d["start"][0] - cx, d["start"][1] - cy))
                d1 = np.hypot(end[0] - cx, end[1] - cy)
                self.textResized.emit(d["key"], float(max(0.2, d1 / d0)))
        elif typ == "rotate":
            t = self.text_by_key(d["key"])
            if t:
                cx, cy = (t["x0"] + t["x1"]) / 2, (t["y0"] + t["y1"]) / 2
                ang = -(np.degrees(np.arctan2(end[1] - cy, end[0] - cx)) + 90.0)
                step = 15.0 if e.modifiers() & Qt.ShiftModifier else 5.0
                ang = (round(ang / step) * step + 180.0) % 360.0 - 180.0
                self.textRotated.emit(d["key"], float(ang))
        elif typ == "bar_end":
            li = self.nearest_lane(end[0])
            b = next((b for b in self.layout_.get("bars", []) if b["ti"] == d["ti"] and b["gi"] == d["gi"]), None)
            if li is not None and b is not None:
                first, last = self.nearest_lane(b["xa"] + 0.42 * self.pitch()), self.nearest_lane(b["xb"] - 0.42 * self.pitch())
                if d["end"] == "first":
                    first = min(li, last)
                else:
                    last = max(li, first)
                self.groupResized.emit(d["ti"], d["gi"], first, last)
        elif typ == "bar_move":
            tg = self.bar_target(d, end)
            if tg is None:
                return
            if tg["to"][0] == "same":
                b = next((b for b in self.layout_.get("bars", []) if b["ti"] == d["ti"] and b["gi"] == d["gi"]), None)
                if b is not None and tg["shift"]:
                    self.groupResized.emit(d["ti"], d["gi"], *tg["lanes"])
            elif tg["ok"]:
                self.barMoved.emit(d["ti"], d["gi"], tg["to"], tg["shift"])
        elif typ == "pgrip" or (typ == "panel" and d.get("vmove")):
            n = self.stack_drop_index(end[1])
            if n is not None:
                self.stackMoved.emit("panel", d["row"], n)
        elif typ == "grip":
            n = self.stack_drop_index(end[1])
            if n is not None:
                self.stackMoved.emit("tier", d["ti"], n)
        elif typ == "band":
            x0, x1 = sorted((d["start"][0], end[0]))
            y0, y1 = sorted((d["start"][1], end[1]))
            keys = [t["key"] for t in self.texts() if t["x1"] >= x0 and t["x0"] <= x1 and t["y1"] >= y0 and t["y0"] <= y1]
            lane_keys = [k_ for k_ in keys if k_.startswith("lane:")]
            tis = {k_.split(":")[1] for k_ in lane_keys}
            if keys and len(lane_keys) == len(keys) and len(tis) == 1:
                ti = int(tis.pop())
                self.select({"kind": "cells", "ti": ti, "lanes": sorted(int(k_.split(":")[2]) for k_ in lane_keys)})
            elif len(keys) == 1:
                self.select({"kind": "text", "key": keys[0]})
            elif keys:
                self.select({"kind": "texts", "keys": keys})

    def _tier_drop_index(self, y) -> Optional[int]:
        ts = self.tiers()
        if not ts:
            return None
        return sum(1 for t in ts if (t["y0"] + t["y1"]) / 2 < y)  # tiers whose middle is above the drop point

    def mouseDoubleClickEvent(self, e):
        if e.button() == Qt.LeftButton:
            obj = self.hit_object(e.position().toPoint())
            if obj:
                if obj["kind"] == "panel":
                    return
                self.select(obj)
                if self.start_edit():
                    return
        super().mouseDoubleClickEvent(e)

    def contextMenuEvent(self, e):
        self.finish_edit()
        obj = self.hit_object(e.pos())
        h = self.hit_handle(e.pos())
        if h and h["type"] == "grip":
            obj = {"kind": "tier", "ti": h["ti"]}
        sel = self.selected or {}
        inside = obj is not None and (
            (obj["kind"] == "cells" and sel.get("kind") == "cells" and obj["ti"] == sel["ti"] and obj["lanes"][0] in sel["lanes"])
            or (obj["kind"] == "text" and obj["key"] in self._sel_keys()))
        if obj is not None and not inside:
            self.select(obj)
        self.contextRequested.emit(dict(self.selected or {}), e.globalPos())

    # ------------------------------------------------------------ keys
    def keyPressEvent(self, e):
        key, mods = e.key(), e.modifiers()
        sel = self.selected or {}
        if key == Qt.Key_Space and not e.isAutoRepeat():
            self._space = True
            self.setCursor(Qt.OpenHandCursor)
            return
        if key == Qt.Key_Escape:
            if self.drag:  # cancel a drag
                self.drag, self.cur = None, None
                self.unsetCursor()
                self.update()
                return
            self.select(None)
            self.objectSelected.emit({})
            return
        cmd = bool(mods & Qt.ControlModifier)
        if cmd and key in (Qt.Key_Up, Qt.Key_Down) and sel.get("kind") in ("tier", "cells"):
            i = self.stack_index("tier", sel["ti"])  # one step up/down the whole stack (1.4.9)
            if i is not None:
                n = i - 1 if key == Qt.Key_Up else i + 2
                if 0 <= n <= len(self.stack_items()):
                    self.stackMoved.emit("tier", sel["ti"], n)
            return
        if cmd and key in (Qt.Key_B, Qt.Key_I, Qt.Key_D, Qt.Key_G, Qt.Key_Plus, Qt.Key_Equal, Qt.Key_Minus):
            act = {Qt.Key_B: "bold", Qt.Key_I: "italic", Qt.Key_D: "dup", Qt.Key_G: "group", Qt.Key_Plus: "bigger",
                   Qt.Key_Equal: "bigger", Qt.Key_Minus: "smaller"}[key]
            if sel:
                self.keyAction.emit(act, dict(sel))
            return
        if key in (Qt.Key_Delete, Qt.Key_Backspace) and sel:
            self.keyAction.emit("delete", dict(sel))
            return
        if key in (Qt.Key_Return, Qt.Key_Enter, Qt.Key_F2) and self.editable():
            self.start_edit()
            return
        if sel.get("kind") == "cells":
            if key == Qt.Key_Tab or (key == Qt.Key_Right and not cmd):
                self.move_cell(1)
                return
            if key == Qt.Key_Backtab or (key == Qt.Key_Left and not cmd):
                self.move_cell(-1)
                return
            if key in (Qt.Key_Up, Qt.Key_Down):
                self.move_tier_cell(-1 if key == Qt.Key_Up else 1)
                return
        if sel.get("kind") in ("text", "texts") and key in (Qt.Key_Left, Qt.Key_Right, Qt.Key_Up, Qt.Key_Down):
            step = (1.0 if mods & Qt.ShiftModifier else 0.1) / 25.4  # 0.1 mm, Shift: 1 mm
            dx = {Qt.Key_Left: -step, Qt.Key_Right: step}.get(key, 0.0)
            dy = {Qt.Key_Up: -step, Qt.Key_Down: step}.get(key, 0.0)
            for k_ in self._sel_keys():
                self.textMoved.emit(k_, dx, dy)
            return
        txt = e.text()
        if txt and txt.isprintable() and not cmd and self.editable():  # just typing: replace the text
            self.start_edit(initial=txt)
            return
        super().keyPressEvent(e)

    def keyReleaseEvent(self, e):
        if e.key() == Qt.Key_Space and not e.isAutoRepeat():
            self._space = False
            self.unsetCursor()
            return
        super().keyReleaseEvent(e)

    def _scroll_area(self):
        w = self.parentWidget()
        while w is not None and not isinstance(w, QtWidgets.QScrollArea):
            w = w.parentWidget()
        return w

    def dragEnterEvent(self, e):
        if _dropped_paths(e):
            e.acceptProposedAction()

    def dragMoveEvent(self, e):
        if _dropped_paths(e):
            e.acceptProposedAction()

    def dropEvent(self, e):
        paths = _dropped_paths(e)
        if paths:
            e.acceptProposedAction()
            self.filesDropped.emit(paths)

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self._place_overlays()

    # ------------------------------------------------------------ painting
    def _outline(self, qp, r: QtCore.QRectF, color, width=1.5, style=Qt.SolidLine, fill=None, radius=2.0):
        """Every outline sets its own brush: a brush left over from the previous shape once
        painted the edit-mode guides white over the figure (1.1.0 bug)."""
        qp.setPen(QtGui.QPen(color, width, style))
        qp.setBrush(fill if fill is not None else Qt.NoBrush)
        qp.drawRoundedRect(r, radius, radius)
        qp.setBrush(Qt.NoBrush)

    def _handle(self, qp, p: QtCore.QPointF, round_=False):
        s = self.HANDLE
        r = QtCore.QRectF(p.x() - s / 2, p.y() - s / 2, s, s)
        qp.setPen(QtGui.QPen(self.BLUE, 1.5))
        qp.setBrush(QtGui.QColor("white"))
        if round_:
            qp.drawEllipse(r)
        else:
            qp.drawRoundedRect(r, 1.5, 1.5)
        qp.setBrush(Qt.NoBrush)

    def _lanes_span(self):
        xs = [x for x in self.lane_xs() if np.isfinite(x)]
        return (min(xs) - self.pitch() / 2, max(xs) + self.pitch() / 2) if xs else (0.0, 1.0)

    def _paint_stack_drop(self, qp, y_in):
        """The blue line where a dragged tier / blot / bar would land."""
        n = self.stack_drop_index(y_in)
        if n is None:
            return None
        k, ox, oy = self._k()
        y = oy + self.stack_drop_y(n) * k
        x0, x1 = self._lanes_span()
        x0, x1 = ox + x0 * k, ox + x1 * k
        qp.setPen(QtGui.QPen(self.BLUE, 2))
        qp.drawLine(QtCore.QPointF(x0, y), QtCore.QPointF(x1, y))
        self._handle(qp, QtCore.QPointF(x0, y), round_=True)
        self._handle(qp, QtCore.QPointF(x1, y), round_=True)
        return y

    def _paint_bar_drag(self, qp, d, tg):
        k, ox, oy = self._k()
        b = next((b for b in self.layout_.get("bars", []) if b["ti"] == d["ti"] and b["gi"] == d["gi"]), None)
        me = self.tier(d["ti"])
        if b is None or me is None:
            return
        red = QtGui.QColor("#d63a2f")
        # the bar where it was: faded
        src = self.to_screen((b["xa"] - 0.01, me["y0"], b["xb"] - b["xa"] + 0.02, me["y1"] - me["y0"]))
        qp.fillRect(src, QtGui.QColor(255, 255, 255, 190))
        self._outline(qp, src, QtGui.QColor(0, 0, 0, 90), 1, Qt.DotLine, radius=3)
        lo, hi = tg["lanes"]
        xs, p = self.lane_xs(), self.pitch()
        xa, xb = ox + (xs[lo] - 0.42 * p) * k, ox + (xs[hi] + 0.42 * p) * k
        col = self.BLUE if tg["ok"] else red
        kind = tg["to"][0]
        if kind in ("same", "tier"):
            t = me if kind == "same" else self.tier(tg["to"][1])
            if t is None:
                return
            if kind == "tier":
                fill = QtGui.QColor(col)
                fill.setAlpha(30)
                self._outline(qp, self.to_screen(self.tier_rect(t["ti"])), col, 1.5, fill=fill, radius=3)
            y = oy + ((t["y0"] + 0.035) if t.get("down") else (t["y1"] - 0.035)) * k
        else:
            y = self._paint_stack_drop(qp, self.stack_drop_y(tg["to"][1]))
            if y is None:
                return
            y += 3
        qp.setPen(QtGui.QPen(col, 3))
        qp.drawLine(QtCore.QPointF(xa, y), QtCore.QPointF(xb, y))
        txt = next((t_["text"] for t_ in self.texts() if t_["key"] == f"group:{d['ti']}:{d['gi']}"), "")
        if txt:
            f = QtGui.QFont(self.font())
            f.setBold(True)
            qp.setFont(f)
            qp.setPen(col)
            qp.drawText(QtCore.QRectF(xa, y - 20, xb - xa, 18), Qt.AlignHCenter | Qt.AlignBottom, txt)
        box = QtCore.QRectF(xa - 4, y - 22, xb - xa + 8, 27)
        self._outline(qp, box, col, 1.2, Qt.DashLine, radius=3)

    def paintEvent(self, e):
        # 1.4.5: an error while painting left the painter open and Qt crashed (the app quit);
        # now the error is printed and the painters are closed when the frame goes
        try:
            self._paint(e)
        except Exception:
            import traceback

            traceback.print_exc()

    def _paint(self, e):
        k, ox, oy = self._k()
        if k:
            pm = self.pixmap()
            bg = QtGui.QPainter(self)
            bg.setRenderHint(QtGui.QPainter.Antialiasing)
            pad = self.PAPER_PAD
            paper = QtCore.QRectF(ox - pad, oy - pad, pm.width() + 2 * pad, pm.height() + 2 * pad)
            for i, a in ((3, 10), (2, 14), (1, 22)):  # soft shadow under the paper
                bg.setPen(Qt.NoPen)
                bg.setBrush(QtGui.QColor(0, 0, 0, a))
                bg.drawRoundedRect(paper.adjusted(-i, -i + 1, i, i + 1), 3, 3)
            bg.setBrush(QtGui.QColor("white"))
            bg.setPen(QtGui.QPen(QtGui.QColor(0, 0, 0, 40), 0.5))
            bg.drawRect(paper)
            bg.end()
        super().paintEvent(e)
        if not k:
            return
        qp = QtGui.QPainter(self)
        qp.setRenderHint(QtGui.QPainter.Antialiasing)
        qp.setBrush(Qt.NoBrush)
        sel = self.selected or {}
        editing = self.editor.isVisible()
        # name-tier cells: faint dotted boxes so empty cells can be found (screen only, never exported)
        faint = QtGui.QColor(0, 0, 0, 45)
        for t in self.tiers():
            if t["kind"] == "lanes" and not t.get("auto"):
                for li in range(len(self.lane_xs())):
                    r = self.cell_rect(t["ti"], li)
                    if r:
                        self._outline(qp, self.to_screen(r), faint, 1, Qt.DotLine, radius=1)
        # 1.4.9: an empty group tier, a dashed box to drop bars into (screen only, never exported)
        for t in self.tiers():
            if t.get("empty"):
                r = self.to_screen(self.tier_rect(t["ti"])).adjusted(2, 2, -2, -2)
                self._outline(qp, r, QtGui.QColor(0, 0, 0, 90), 1, Qt.DashLine, radius=3)
                f = QtGui.QFont(self.font())
                f.setPixelSize(max(9, min(12, int(r.height() * 0.6))))
                qp.setFont(f)
                qp.setPen(QtGui.QColor(0, 0, 0, 120))
                qp.drawText(r, Qt.AlignCenter, _t("빈 그룹 층 · 막대를 여기로 끌어 놓으세요"))
        # tier grips (⋮⋮) in the paper margin
        for t in self.tiers():
            g = self.grip_rect_screen(t["ti"])
            if g is None:
                continue
            on = sel.get("kind") == "tier" and sel["ti"] == t["ti"]
            if on:
                qp.setPen(Qt.NoPen)
                qp.setBrush(self.BLUE)
                qp.drawRoundedRect(g, 3, 3)
                qp.setBrush(Qt.NoBrush)
            dot = QtGui.QColor("white") if on else QtGui.QColor(0, 0, 0, 70)
            qp.setPen(Qt.NoPen)
            qp.setBrush(dot)
            for j in range(3):
                for i in range(2):
                    qp.drawEllipse(QtCore.QPointF(g.center().x() - 2.2 + 4.4 * i, g.center().y() - 4.5 + 4.5 * j), 1.1, 1.1)
            qp.setBrush(Qt.NoBrush)
        # panel grips (⋮⋮) in the paper margin, as for the tiers (1.4.5)
        for pn in self.movable_panels():
            g = self.panel_grip_rect_screen(pn)
            on = sel.get("kind") == "panel" and sel.get("row") == pn["row"]
            if on:
                qp.setPen(Qt.NoPen)
                qp.setBrush(self.BLUE)
                qp.drawRoundedRect(g, 3, 3)
                qp.setBrush(Qt.NoBrush)
            qp.setPen(Qt.NoPen)
            qp.setBrush(QtGui.QColor("white") if on else QtGui.QColor(0, 0, 0, 70))
            for j in range(3):
                for i in range(2):
                    qp.drawEllipse(QtCore.QPointF(g.center().x() - 2.2 + 4.4 * i, g.center().y() - 4.5 + 4.5 * j), 1.1, 1.1)
            qp.setBrush(Qt.NoBrush)
        if self.hover and not self.drag and self.hover not in self._selected_rects():
            self._outline(qp, self.to_screen(self.hover).adjusted(-2, -2, 2, 2), QtGui.QColor(0, 0, 0, 80), 1)
        # selection
        rects = self._selected_rects()
        kind = sel.get("kind")
        if kind == "cells":
            for r in rects:
                self._outline(qp, self.to_screen(r), self.BLUE, 1.5, fill=QtGui.QColor(10, 102, 214, 28), radius=2)
        elif kind == "tier":
            for r in rects:
                self._outline(qp, self.to_screen(r).adjusted(-3, -2, 3, 2), self.BLUE, 1.5, radius=3)
        elif kind in ("text", "texts"):
            for key in self._sel_keys():
                t = self.text_by_key(key)
                if t is None:
                    continue
                fr = self._text_frame(t)
                if editing:
                    self._outline(qp, fr, self.BLUE, 1.5, Qt.DashLine, radius=1)
                    continue
                self._outline(qp, fr, self.BLUE, 1.5, radius=1)
                if kind == "text":
                    hp = self._handle_points(fr)
                    rp = self._rot_handle(t)
                    qp.setPen(QtGui.QPen(self.BLUE, 1.2))
                    qp.drawLine(QtCore.QPointF(rp.x(), rp.y() + 4), hp["t"])
                    self._handle(qp, rp, round_=True)
                    for name in ("tl", "tr", "bl", "br"):
                        self._handle(qp, hp[name])
            if kind == "text" and sel["key"].startswith("group:"):
                _, ti, gi = sel["key"].split(":")
                for b in self.layout_.get("bars", []):
                    if b["ti"] == int(ti) and b["gi"] == int(gi):
                        for x in (b["xa"], b["xb"]):
                            self._handle(qp, QtCore.QPointF(ox + x * k, oy + b["y"] * k))
        elif rects:
            for r in rects:
                sr = self.to_screen(r).adjusted(-2, -2, 2, 2)
                self._outline(qp, sr, self.BLUE, 1.5, radius=2)
                if kind in ("panel", "blot"):
                    for name in ("t", "b", "l", "r"):
                        self._handle(qp, self._handle_points(sr)[name])
        # drag feedback
        d = self.drag
        if d and self.cur is not None:
            now = self.to_in(self.cur)
            orange = QtGui.QColor("#e65100")
            if d["type"] == "band" and now is not None:
                r = QtCore.QRectF(QtCore.QPointF(ox + d["start"][0] * k, oy + d["start"][1] * k), QtCore.QPointF(self.cur)).normalized()
                self._outline(qp, r, self.BLUE, 1, Qt.DashLine, fill=QtGui.QColor(10, 102, 214, 20), radius=0)
            elif d["type"] == "edge":
                qp.setPen(QtGui.QPen(orange, 2))
                if d["edge"] in ("top", "bottom"):
                    qp.drawLine(0, self.cur.y(), self.width(), self.cur.y())
                else:
                    qp.drawLine(self.cur.x(), 0, self.cur.x(), self.height())
            elif d["type"] in ("move", "strip") and now is not None:
                dx, dy = now[0] - d["start"][0], now[1] - d["start"][1]
                if d["type"] == "strip":
                    dy = 0.0
                    rs = [(st["x"], st["y"], st["w"], st["h"]) for st in self.layout_.get("strips", [])]
                else:
                    if self._snap_x is not None:
                        dx = self._snap_x[1]
                    rs = [self.text_rect(t) for t in (self.text_by_key(k_) for k_ in d["keys"]) if t]
                for r in rs:
                    self._outline(qp, self.to_screen((r[0] + dx, r[1] + dy, r[2], r[3])), orange, 1.5, Qt.DashLine, radius=1)
                if self._snap_x is not None:
                    qp.setPen(QtGui.QPen(self.PINK, 1))
                    x = ox + self._snap_x[0] * k
                    qp.drawLine(QtCore.QPointF(x, oy - self.PAPER_PAD + 4), QtCore.QPointF(x, oy + self.pixmap().height() + self.PAPER_PAD - 4))
            elif d["type"] == "bar_end" and now is not None:
                qp.setPen(QtGui.QPen(orange, 2))
                qp.drawLine(self.cur.x(), 0, self.cur.x(), self.height())
            elif d["type"] == "bar_move" and now is not None and d.get("target"):
                self._paint_bar_drag(qp, d, d["target"])
            elif (d["type"] == "pgrip" or (d["type"] == "panel" and d.get("vmove"))) and now is not None:
                pn = next((p for p in self.layout_.get("panels", []) if p["row"] == d.get("row")), None)
                self._paint_stack_drop(qp, now[1])
                if pn is not None:
                    pw = self.layout_.get("panel_w", 0)
                    ghost = self.to_screen((pn["x_blot"], pn["y"], pw, pn["h"])).translated(0, self.cur.y() - self._press.y())
                    self._outline(qp, ghost, self.BLUE, 1.5, fill=QtGui.QColor(255, 255, 255, 140), radius=2)
            elif d["type"] == "grip" and now is not None:
                self._paint_stack_drop(qp, now[1])
                tr = self.tier_rect(d["ti"])
                if tr:
                    ghost = self.to_screen(tr).translated(0, self.cur.y() - self._press.y())
                    self._outline(qp, ghost, self.BLUE, 1.5, fill=QtGui.QColor(255, 255, 255, 170), radius=3)
        qp.end()


def _number_key(src, values):
    """The source of a number row; rows made before 1.0 name ratios 'A/B' (now 'A ÷ B')."""
    if src in values or not src or not str(src).startswith("res:"):
        return src
    name = str(src)[4:]
    for cand in (name.replace("/", " ÷ "), name.replace(" ÷ ", "/")):
        if f"res:{cand}" in values:
            return f"res:{cand}"
    return src


class FigureEditor(QtWidgets.QWidget):
    """Figure editor for the image shown in the main window (see :meth:`set_doc`)."""

    zoomChanged = QtCore.Signal(float)
    _pzoom = 1.0  # preview zoom ([ ] and the window toolbar); 1 = fit the pane

    def zoom_preview(self, k: float):
        self._pzoom = max(0.3, min(5.0, self._pzoom * k))
        self.zoomChanged.emit(self._pzoom)
        self._show_preview()

    def __init__(self, main):
        super().__init__(main)
        self.main = main
        self.doc = None
        self.s = figure.default_settings()
        self.fig = Figure()
        self._png: Optional[QtGui.QPixmap] = None
        self._loading = False
        self._timer = QtCore.QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(250)
        self._timer.timeout.connect(self.render)

        from .ui import controls as _ctl
        from .ui import theme as _theme

        # left (mockup 1.0.1): the window's floor with two lists, 추가 (new things) and
        # 그림 안의 것 (what the figure holds; a click selects it like a click in the preview)
        side = QtWidgets.QWidget()
        side.setObjectName("hig_sidebar")
        sl = QtWidgets.QVBoxLayout(side)
        sl.setContentsMargins(10, 12, 10, 12)
        sl.setSpacing(2)
        sl.addWidget(_ctl.section(_t("그림에 넣을 블롯")))
        self.blot_box = QtWidgets.QWidget()  # one row per open image + its protein chips (refresh_blots)
        self.blot_lay = QtWidgets.QVBoxLayout(self.blot_box)
        self.blot_lay.setContentsMargins(0, 0, 0, 0)
        self.blot_lay.setSpacing(2)
        sl.addWidget(self.blot_box)
        # 1.5.7: 그림 안의 것 and 추가 live in their own box under the inspector (see below)
        self.ADD_ROWS = [("lanes", _t("이름 층 (위에 한 줄)")), ("groups", _t("그룹 막대")), ("gtier", _t("그룹 층 (빈 층)")), ("cond", _t("조건 글자")),
                         ("kda", _t("마커 kDa 눈금")), ("number", _t("정량 숫자 줄")), ("image", _t("이미지 (끌어다 놓기)"))]
        self.add_btn = QtWidgets.QToolButton()
        self.add_btn.setText("+")
        self.add_btn.setObjectName("figAddButton")
        self.add_btn.setToolTip(_t("추가"))
        self.add_btn.setStyleSheet("QToolButton#figAddButton { font-size: 17px; font-weight: 600; border: none; border-radius: 11px;"
                                   " min-width: 22px; min-height: 22px; max-width: 22px; max-height: 22px; padding: 0 0 2px 0;"
                                   " background: rgba(127,127,127,0.16); }"
                                   " QToolButton#figAddButton:hover { background: rgba(127,127,127,0.28); }")
        self.add_menu = QtWidgets.QMenu(self.add_btn)
        t_ = self.add_menu.addAction(_t("추가"))
        t_.setEnabled(False)
        for key, text in self.ADD_ROWS:
            self.add_menu.addAction(text, lambda key=key: self.add_from_list(key))
            if key == "lanes":  # shown only while the lane names are out of the figure
                self.add_lanes_back = self.add_menu.addAction(_t("레인 이름 층 (뺀 것 다시 넣기)"),
                                                              lambda: self.add_from_list("lanes_back"))
        self.add_menu.aboutToShow.connect(lambda: self.add_lanes_back.setVisible(
            any(t.get("auto") and t.get("off") for t in self.s.get("tiers", []))))
        self.add_btn.clicked.connect(lambda: self.add_menu.exec(
            self.add_btn.mapToGlobal(QtCore.QPoint(self.add_btn.width() - self.add_menu.sizeHint().width(), self.add_btn.height() + 2))))
        self.obj_title = QtWidgets.QLabel(_t("그림 안의 것"))
        self.obj_title.setStyleSheet("font-weight: 700;")
        self.obj_list = _ctl.SideList()
        self.obj_list.itemClicked.connect(lambda it: self.select_from_list(self.obj_list.row(it)))
        self.obj_list.setContextMenuPolicy(Qt.CustomContextMenu)  # right-click: take it out of the figure
        self.obj_list.customContextMenuRequested.connect(self.objects_menu)
        # drag a panel row to change the order of the panels (여러 블롯: 끌어서 순서)
        self.obj_list.setDragDropMode(QtWidgets.QAbstractItemView.InternalMove)
        self.obj_list.setDefaultDropAction(Qt.MoveAction)
        self.obj_list.model().rowsMoved.connect(lambda *_: QtCore.QTimer.singleShot(0, self._on_objects_moved))
        self._objects: List[tuple] = []
        sl.addStretch(1)
        sl.addWidget(_ctl.hint(_t("저장: 창 위 '내보내기' 또는 파일 › 내보내기… (⌘E)")))
        scroll = self._scrolled(side)
        scroll.setMinimumWidth(240)
        scroll.setMaximumWidth(300)
        # right: properties of what is already there (the selected object, the whole figure);
        # the tables that list every tier, kDa mark and number row stay under 그림 전체
        whole = QtWidgets.QWidget()
        wl = QtWidgets.QVBoxLayout(whole)
        # 1.5.7: 그림 전체 holds only what applies to every object; what belongs to one object is
        # edited when that object is selected. The old cards are still built (they keep the settings
        # in step) but live in a hidden holder.
        self._unused = QtWidgets.QWidget(self)
        self._unused.hide()
        ul = QtWidgets.QVBoxLayout(self._unused)
        ul.addWidget(self._build_layout())
        ul.addWidget(self._build_panels())
        wl.addWidget(self._build_style())
        wl.addWidget(self._build_fonts())
        ul.addWidget(self._build_tiers())
        ul.addWidget(self._build_ladder())
        ul.addWidget(self._build_numbers())
        ul.addWidget(self.ladder_display)
        wl.addWidget(self._build_contrast())
        wl.addStretch(1)

        self.preview = PreviewLabel()
        self.preview.setStyleSheet("background: transparent;")  # the figure lies on the canvas as a sheet of paper
        self.preview.edited.connect(self.on_crop_dragged)
        self.preview.textMoved.connect(self.on_text_moved)
        self.preview.stripMoved.connect(self.on_strip_moved)
        self.preview.contextRequested.connect(self.on_context_menu)
        self.preview.filesDropped.connect(self.on_files_dropped)
        self.preview.objectSelected.connect(lambda sel: self.on_object_selected(sel or None))
        # queued: the big re-render runs after the inline editor has closed, not inside its key press
        # (1.6.2: a crash in Qt's macOS repaint right after renaming a lane)
        self.preview.textCommitted.connect(self.on_text_committed, Qt.QueuedConnection)
        self.preview.textResized.connect(self.on_text_resized)
        self.preview.textRotated.connect(lambda key, a: self.apply_style({"kind": "text", "key": key}, rot=a))
        self.preview.groupResized.connect(self.on_group_resized)
        self.preview.stackMoved.connect(self.on_stack_moved)
        self.preview.barMoved.connect(self.on_bar_moved)
        self.preview.keyAction.connect(self.on_key_action)
        self.preview.toolAction.connect(self.on_tool_action)
        self.preview.text_getter = self.sel_text
        self.preview.style_getter = self.sel_style
        pv = QtWidgets.QScrollArea()
        pv.setWidgetResizable(True)
        pv.setWidget(self.preview)
        self.preview_area = pv
        pv.viewport().installEventFilter(self)  # the preview follows the size of its pane
        from .ui import controls as _controls

        self.zoom_chip = _controls.ZoomChip(pv, lambda: self.zoom_preview(0.8), lambda: self.zoom_preview(1.25),
                                            lambda: self.zoom_preview(1.0 / self._pzoom))
        self.zoomChanged.connect(self.zoom_chip.set_zoom)
        self.size_label = QtWidgets.QLabel()
        _theme.hint(self.size_label)
        pw = QtWidgets.QWidget()
        pl = QtWidgets.QVBoxLayout(pw)
        pl.setContentsMargins(0, 0, 0, 0)
        pl.addWidget(pv, 1)
        foot = QtWidgets.QHBoxLayout()
        foot.addWidget(self.size_label)
        foot.addStretch(1)
        self.foot_msg = _controls_elide()  # messages of this window (no status line under the boxes); long ones end in …
        self.foot_msg.setStyleSheet("font-size: 11px;")
        foot.addWidget(self.foot_msg)
        pl.addLayout(foot)

        self.ref = ReferenceView()
        self.ref.clicked.connect(self.add_kda_at)
        self.ref.markerDropped.connect(lambda p: QtCore.QTimer.singleShot(0, lambda: self._load_marker(p)))
        self.ref.regionDrawn.connect(lambda x0, x1: self.set_strip_region(x0, x1, None))
        rw = QtWidgets.QWidget()
        rl = QtWidgets.QVBoxLayout(rw)
        rl.setContentsMargins(0, 0, 0, 0)
        hint = QtWidgets.QLabel(_t("왼쪽: 마커 이미지, 오른쪽: 블롯. 파란 상자 = 그림에 쓰는 마커 띠(끌어서 옮기기·가장자리로 폭 조절, 위아래로 끌면 세로 위치 보정), 점선 = 단백질 패널 범위. ⌘/Ctrl+휠: 확대"))
        hint.setWordWrap(True)
        _theme.hint(hint)
        rl.addWidget(hint)
        mb = QtWidgets.QHBoxLayout()
        mb.addWidget(QtWidgets.QLabel(_t("마우스로:")))
        self.ref_kda_btn = QtWidgets.QRadioButton(_t("클릭 = 크기(kDa/bp) 입력"))
        self.ref_region_btn = QtWidgets.QRadioButton(_t("드래그 = 마커 띠 영역 새로 그리기"))
        self.ref_kda_btn.setChecked(True)
        self.ref_kda_btn.toggled.connect(lambda on: setattr(self.ref, "mode", "kda" if on else "region"))
        mb.addWidget(self.ref_kda_btn)
        mb.addWidget(self.ref_region_btn)
        b = QtWidgets.QPushButton(_t("마커 영역 자동으로 찾기"))
        b.clicked.connect(self.auto_strip)
        mb.addWidget(b)
        mb.addStretch(1)
        rl.addLayout(mb)
        rl.addWidget(self.ref, 1)

        self.right = QtWidgets.QStackedWidget()  # 미리보기 | 마커 참고 (switched in the header)
        self.right.addWidget(pw)
        self.right.addWidget(rw)
        self.right.currentChanged.connect(lambda i: (i == 1 and QtCore.QTimer.singleShot(0, self.ref.fit),
                                                     self.view_seg.set_value("ref" if i == 1 else "preview")))
        head = QtWidgets.QHBoxLayout()
        head.setSpacing(10)
        self.pane_title = QtWidgets.QLabel(_t("미리보기"))
        self.pane_title.setStyleSheet("font-size: 15px; font-weight: 700;")
        head.addWidget(self.pane_title)
        self.pane_hint = QtWidgets.QLabel(_t("클릭: 선택 · 두 번 클릭/타이핑: 글자 고치기 · 레인 이름 긁기 → 우클릭: 그룹 · ⋮⋮ 끌기: 층 옮기기"))
        self.pane_hint.setToolTip(_t("그림의 대비는 보기용입니다. 정량값은 원본 raw intensity로 계산됩니다."))
        _theme.hint(self.pane_hint)
        self.pane_hint.setWordWrap(True)  # longer in English: wraps instead of widening the window
        self.pane_hint.setMinimumWidth(120)
        self.pane_hint.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Preferred)
        head.addWidget(self.pane_hint, 1)
        self.view_seg = _ctl.Segmented([("preview", _t("미리보기")), ("ref", _t("마커 참고"))], small=True)
        self.view_seg.changed.connect(lambda k: self.right.setCurrentIndex(1 if k == "ref" else 0))
        head.addWidget(self.view_seg)
        center = QtWidgets.QWidget()
        cl = QtWidgets.QVBoxLayout(center)
        cl.setContentsMargins(0, 0, 0, 0)
        cl.setSpacing(8)
        cl.addLayout(head)
        cl.addWidget(self.right, 1)
        self.right.currentChanged.connect(lambda i: self.pane_title.setText(_t("마커 참고") if i == 1 else _t("미리보기")))

        from .ui.hig_widgets import ChipTabs

        self.props_tabs = ChipTabs()  # page 0: the selected object · page 1: 그림 전체 (1.5.7: no chips, follows the selection)
        self.props_tabs.addTab(self._build_props(), _t("선택한 대상"))
        self.props_tabs.addTab(self._scrolled(whole), _t("그림 전체"))
        for i in range(self.props_tabs.count()):
            self.props_tabs.set_fixed(self.props_tabs.widget(i))
        _theme.unify(whole)
        fit_inspector(whole)  # 1.5.3: nothing wider than the fixed inspector box
        insp_body = QtWidgets.QWidget()
        il = QtWidgets.QVBoxLayout(insp_body)
        il.setContentsMargins(0, 0, 0, 0)
        il.setSpacing(10)
        self.props_tabs.chips.hide()
        self.props_tabs.setCurrentIndex(1)
        il.addWidget(self.props_tabs, 1)
        from .ui.hig_widgets import PaneSplitter

        def boxed(w, name, margins):
            box = QtWidgets.QWidget()
            box.setObjectName(name)
            box.setAttribute(Qt.WA_StyledBackground, True)
            lay = QtWidgets.QVBoxLayout(box)
            lay.setContentsMargins(*margins)
            lay.addWidget(w)
            return box

        insp_box = boxed(insp_body, "hig_inspector", (12, 12, 4, 10))
        # 1.5.7: 그림 안의 것 in its own box under the inspector, with [+] for new things
        objs = QtWidgets.QWidget()
        ol = QtWidgets.QVBoxLayout(objs)
        ol.setContentsMargins(0, 0, 0, 0)
        ol.setSpacing(4)
        oh = QtWidgets.QHBoxLayout()
        oh.addWidget(self.obj_title, 1)
        oh.addWidget(self.add_btn)
        ol.addLayout(oh)
        self.obj_list.setMinimumHeight(120)
        ol.addWidget(self.obj_list, 1)
        self.obj_box = boxed(objs, "hig_inspector", (12, 10, 8, 10))
        insp = QtWidgets.QSplitter(Qt.Vertical)  # the line between the two boxes can be dragged
        insp.setObjectName("figInspectorColumn")
        insp.setHandleWidth(10)
        insp.setChildrenCollapsible(False)
        insp.addWidget(insp_box)
        insp.addWidget(self.obj_box)
        insp.setStretchFactor(0, 3)
        insp.setStretchFactor(1, 2)
        insp.setSizes([560, 300])
        insp.setStyleSheet("QSplitter#figInspectorColumn::handle { background: transparent; }")
        insp.setFixedWidth(_theme.FIGURE_INSPECTOR_W)  # 1.5.3: fitted to the widest page, then fixed
        split = PaneSplitter()  # sidebar on the window's floor | preview box | properties box
        split.addWidget(scroll)
        split.addWidget(boxed(center, "hig_content", (20, 14, 20, 12)))
        split.addWidget(insp)
        split.setStretchFactor(0, 0)
        split.setStretchFactor(1, 1)
        split.setStretchFactor(2, 0)
        split.setChildrenCollapsible(False)
        self.split = split
        editor = QtWidgets.QWidget()
        el = QtWidgets.QVBoxLayout(editor)
        el.setContentsMargins(0, 0, 0, 0)
        el.addWidget(split, 1)
        self.placeholder = QtWidgets.QLabel(
            _t("TIF를 열고 '밴드 자동 검출'을 누르면 단백질/레인 그룹이 자동으로 제안되고, 여기서 바로 그림을 만들 수 있습니다."))
        self.placeholder.setAlignment(Qt.AlignCenter)
        self.placeholder.setWordWrap(True)
        self.stack = QtWidgets.QStackedLayout(self)
        self.stack.addWidget(self.placeholder)
        self.stack.addWidget(editor)
        self.dirty = True

    def status(self, msg):
        self.foot_msg.setText(f"● {msg}" if msg else "")
        self.foot_msg.setToolTip(msg)

    def fig_analysis(self, d=None):
        """The analysis the Figure draws for image ``d`` (1.5.7: lines alone are enough)."""
        d = d if d is not None else self.doc
        if d is None or d.raw is None:
            return d.analysis if d is not None else core.Analysis()
        return core.figure_analysis(d.analysis, d.raw.shape)

    def set_doc(self, doc):
        """Show the figure of ``doc`` (the image of the main window)."""
        self.doc = doc
        self.dirty = False
        if doc is None or doc.raw is None or not self.fig_analysis(doc).bands:
            self.stack.setCurrentIndex(0)
            return
        if doc.figure is None:
            doc.figure = figure.apply_mode_defaults(figure.default_settings(), self.fig_analysis(doc), doc.mode)
        self.s = doc.figure
        figure.sync_settings(self.s, self.fig_analysis(doc), doc.raw.shape)
        if self.s.get("marker_path") and os.path.exists(self.s["marker_path"]) and doc.marker is None:
            self._load_marker(self.s["marker_path"], quiet=True)
        self.stack.setCurrentIndex(1)
        self.load_from_settings()
        if getattr(self, "_props_doc", None) is not doc:
            self._props_doc = doc
            self.preview.select(None)  # 1.5.7: the inspector starts with 그림 전체
            self.on_object_selected(None)

    # ------------------------------------------------------------ building blocks
    @staticmethod
    def _scrolled(w):
        sc = QtWidgets.QScrollArea()
        sc.setWidgetResizable(True)
        sc.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        sc.setFrameShape(QtWidgets.QFrame.NoFrame)
        sc.setWidget(w)
        return sc

    def _group(self, title):
        g = QtWidgets.QGroupBox(title)
        return g

    def _build_layout(self):
        g = self._group(_t("그림 형태"))
        f = QtWidgets.QFormLayout(g)
        self.w_layout = QtWidgets.QComboBox()
        self.w_layout.addItem(_t("단백질(행)별로 가로로 잘라내기 (Western blot)"), "rows")
        self.w_layout.addItem(_t("겔 전체를 한 패널로 (DNA gel)"), "full")
        self.w_layout.currentIndexChanged.connect(lambda _: self.set_layout_kind(self.w_layout.currentData()))
        f.addRow(_t("형태"), self.w_layout)
        self.w_gc = [_spin(0, 100000, 0, 1, None, "") for _ in range(4)]  # x0, y0, x1, y1
        for sp in self.w_gc:
            theme.plain_number(sp)
            sp.setFixedWidth(72)
            sp.valueChanged.connect(lambda _=None: self.set_gel_crop([w.value() for w in self.w_gc]))
        self.gel_crop_row = QtWidgets.QWidget()  # 가로 x0 ~ x1 / 세로 y0 ~ y1, then 자동
        gv = QtWidgets.QFormLayout(self.gel_crop_row)
        gv.setContentsMargins(0, 0, 0, 0)
        for lab, a, b_ in ((_t("가로"), 0, 2), (_t("세로"), 1, 3)):
            hb = QtWidgets.QHBoxLayout()
            hb.addStretch(1)
            hb.addWidget(self.w_gc[a])
            hb.addWidget(QtWidgets.QLabel("~"))
            hb.addWidget(self.w_gc[b_])
            gv.addRow(lab, hb)
        b = QtWidgets.QPushButton(_t("범위 자동"))
        b.setToolTip(_t("모든 밴드를 감싸는 범위로 되돌립니다"))
        b.clicked.connect(lambda: (self.s.__setitem__("gel_box", None), self.load_from_settings()))
        gv.addRow(b)
        f.addRow(_t("겔 범위 (px)"), self.gel_crop_row)
        self.w_gel_label = QtWidgets.QLineEdit()
        self.w_gel_label.setPlaceholderText(_t("예: Myco PCR"))
        self.w_gel_label.editingFinished.connect(lambda: self.set("gel_label", self.w_gel_label.text()))
        f.addRow(_t("겔 왼쪽 라벨"), self.w_gel_label)
        hint = QtWidgets.QLabel(_t("겔 전체 패널을 클릭하면 생기는 가장자리 네모를 끌어 자를 수 있습니다."))
        hint.setWordWrap(True)
        theme.hint(hint)
        f.addRow(hint)
        return g

    def set_layout_kind(self, kind):
        if self._loading:
            return
        self.s["layout"] = kind
        self.load_from_settings()

    def set_gel_crop(self, vals):
        if self._loading:
            return
        x0, y0, x1, y1 = (int(v) for v in vals)
        if x1 - x0 >= 4 and y1 - y0 >= 4:
            self.s["gel_box"] = [x0, y0, x1, y1]
            self.refresh_reference()
            self.schedule()

    def _build_panels(self):
        g = self._group(_t("단백질 패널"))
        l = QtWidgets.QVBoxLayout(g)
        self.panel_table = QtWidgets.QTableWidget(0, 4)
        self.panel_table.setHorizontalHeaderLabels([_t("표시"), _t("라벨"), _t("위 여백"), _t("아래 여백")])
        ph = self.panel_table.horizontalHeader()
        ph.setSectionResizeMode(0, QtWidgets.QHeaderView.ResizeToContents)
        ph.setSectionResizeMode(1, QtWidgets.QHeaderView.Stretch)
        for col, short, full in ((2, _t("위쪽"), _t("위 여백")), (3, _t("아래쪽"), _t("아래 여백"))):
            ph.setSectionResizeMode(col, QtWidgets.QHeaderView.Fixed)  # 1.5.3: the label column takes the spare width
            self.panel_table.setColumnWidth(col, 72)
            hi = self.panel_table.horizontalHeaderItem(col)
            hi.setText(short)
            hi.setToolTip(full)
        self.panel_table.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.panel_table.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Preferred)
        self.panel_table.verticalHeader().setVisible(False)
        self.panel_table.setMaximumHeight(170)
        self.panel_table.itemChanged.connect(self.on_panel_item)
        l.addWidget(self.panel_table)
        return g

    def _build_style(self):
        g = self._group(_t("모양 (그림 전체 공통)"))
        f = QtWidgets.QFormLayout(g)
        self.w_width = _spin(1.0, 12.0, 3.2, 0.1, 2, " in")
        self.w_width.setToolTip(_t("블롯 패널의 가로 길이 (인치). 전체 그림은 라벨만큼 더 넓습니다."))
        self._keep(self.w_width)  # 1.5.7: on the blot's page (너비)
        self.w_font = QtWidgets.QComboBox()
        self.w_font.addItems(FONTS)
        self.w_font.setEditable(True)
        f.addRow(_t("글꼴"), self.w_font)
        self.w_bold = _controls_wrap(_t("IB 라벨 굵게"))
        f.addRow(self.w_bold)
        self.w_gap = _spin(0.0, 1.0, 0.06, 0.01, 2, " in")
        f.addRow(_t("패널 간격"), self.w_gap)
        hb = QtWidgets.QHBoxLayout()
        self.w_ml = _spin(-500, 2000, 8, 1, None, " px")
        self.w_mr = _spin(-500, 2000, 8, 1, None, " px")
        for w_ in (self.w_ml, self.w_mr):
            w_.setToolTip(_t("바깥쪽 레인 박스 밖으로 더 보여줄 블롯 픽셀 (음수 = 안쪽으로 자름). 모든 패널에 같이 적용"))
        self.w_frame = _spin(0.0, 3.0, 0.8, 0.1, 1, " pt")
        for w_ in (self.w_ml, self.w_mr, self.w_frame):  # 1.5.7: on the blot's page
            self._keep(w_)
        self.w_dpi = _spin(150, 2400, 600, 50, None, " dpi")
        self.w_dpi.setToolTip(_t("파일 → 'Figure 그림 저장'의 해상도"))
        self.w_dpi.valueChanged.connect(lambda v: self.set("export_dpi", int(v)))
        f.addRow(_t("저장 해상도"), self.w_dpi)
        for w, key in ((self.w_width, "width_in"), (self.w_gap, "panel_gap_in"),
                       (self.w_ml, "margin_left_px"), (self.w_mr, "margin_right_px"), (self.w_frame, "frame_lw")):
            w.valueChanged.connect(lambda v, key=key: self.set(key, v))
        self.w_font.currentTextChanged.connect(lambda t: self.set("font", t))
        self.w_bold.toggled.connect(lambda on: self.set("label_bold", on))
        return g

    def _keep(self, w):
        """A control that is no longer shown under 그림 전체 (1.5.7) but still kept in step."""
        w.setParent(self._unused)

    def _build_contrast(self):
        g = self._group(_t("표시 (그림에만 적용, 정량과 무관)"))
        f = QtWidgets.QFormLayout(g)
        lab = QtWidgets.QLabel(_t("밝기·대비는 블롯마다 고릅니다: 블롯을 우클릭하거나 블롯을 골라 바꾸세요 (처음엔 원본 그대로)."))
        lab.setWordWrap(True)
        theme.hint(lab)
        f.addRow(lab)
        self.w_corr = _controls_wrap(_t("배경 제거한 이미지로 표시"))
        f.addRow(self.w_corr)
        self.w_corr.toggled.connect(lambda on: self.set("use_corrected", on))
        return g

    def _build_ladder(self):
        g = self._group(_t("Ladder (마커)"))
        l = QtWidgets.QVBoxLayout(g)
        hb = QtWidgets.QHBoxLayout()
        b = QtWidgets.QPushButton(_t("마커 이미지 불러오기…"))
        b.setToolTip(_t("블롯과 같은 크기(가로세로 비율)의 마커/white-light TIF"))
        b.clicked.connect(self.open_marker)
        hb.addWidget(b)
        self.marker_label = QtWidgets.QLabel(_t("없음"))
        self.marker_label.setWordWrap(True)
        hb.addWidget(self.marker_label, 1)
        l.addLayout(hb)
        self.ladder_display = self._group(_t("마커 띠 · 크기 눈금 표시"))
        f = QtWidgets.QFormLayout(self.ladder_display)
        self.w_strip = _controls_wrap(_t("마커 이미지 띠를 패널 왼쪽에 표시"))
        f.addRow(self.w_strip)
        hb = QtWidgets.QHBoxLayout()
        self.w_sx0 = _spin(0, 100000, 0, 1, None, " px")
        self.w_sx1 = _spin(0, 100000, 0, 1, None, " px")
        for sp in (self.w_sx0, self.w_sx1):
            theme.plain_number(sp)
            sp.setFixedWidth(84)
        hb.addStretch(1)
        hb.addWidget(self.w_sx0)
        hb.addWidget(QtWidgets.QLabel("~"))
        hb.addWidget(self.w_sx1)
        f.addRow(_t("띠 가로 범위"), hb)
        b = QtWidgets.QPushButton(_t("띠 자동으로 찾기"))
        b.setToolTip(_t("마커 이미지에서 ladder 위치를 찾습니다. '마커 참고'나 메인 화면의 마커 위에서 파란 상자를 끌어 직접 정할 수도 있습니다"))
        b.clicked.connect(self.auto_strip)
        f.addRow(b)
        self.w_sdy = _spin(-5000, 5000, 0, 1, None, " px")
        self.w_sdy.setToolTip(_t("마커 사진이 블롯과 위아래로 어긋나 있을 때 마커 띠의 세로 위치를 보정합니다"))
        self.w_sdy.valueChanged.connect(lambda v: self.set("strip_dy", int(v)))
        f.addRow(_t("띠 세로 보정"), self.w_sdy)
        self.w_minv = _controls_wrap(_t("마커 띠 반전 (어두운 ladder / 흰 배경)"))
        f.addRow(self.w_minv)
        self.w_kda = _controls_wrap(_t("크기 눈금 표시 (kDa / bp)"))
        f.addRow(self.w_kda)
        self.w_unit = QtWidgets.QComboBox()
        self.w_unit.addItems(["kDa", "bp"])
        self.w_unit.currentTextChanged.connect(lambda t: self.set("unit", t))
        f.addRow(_t("단위"), self.w_unit)
        f2 = QtWidgets.QFormLayout()
        hb = QtWidgets.QHBoxLayout()
        self.w_preset = QtWidgets.QComboBox()
        self.w_preset.addItems(list(core.LADDER_PRESETS))
        hb.addWidget(self.w_preset, 1)
        f2.addRow(_t("ladder 종류"), hb)
        b = QtWidgets.QPushButton(_t("위에서부터 값 채우기"))
        b.setToolTip(_t("아래 표의 눈금(위쪽 밴드부터)에 고른 ladder의 크기를 차례로 넣습니다"))
        b.clicked.connect(self.fill_preset)
        f2.addRow(b)
        l.addLayout(f2)
        self.w_strip.toggled.connect(lambda on: self.set("show_strip", on))
        self.w_sx0.valueChanged.connect(lambda v: self.set("strip_x0", int(v)))
        self.w_sx1.valueChanged.connect(lambda v: self.set("strip_x1", int(v)))
        self.w_minv.toggled.connect(lambda on: self.set("marker_invert", on))
        self.w_kda.toggled.connect(lambda on: self.set("show_kda", on))
        self.kda_table = QtWidgets.QTableWidget(0, 2)
        self.kda_table.setHorizontalHeaderLabels([_t("크기"), "y (px)"])
        self.kda_table.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.Stretch)
        self.kda_table.verticalHeader().setVisible(False)
        self.kda_table.setMaximumHeight(170)
        self.kda_table.itemChanged.connect(self.on_kda_item)
        l.addWidget(self.kda_table)
        hb = QtWidgets.QHBoxLayout()
        b = QtWidgets.QPushButton(_t("눈금 추가 (직접 입력)"))
        b.clicked.connect(self.add_kda_row)
        hb.addWidget(b)
        b = QtWidgets.QPushButton(_t("선택 삭제"))
        b.clicked.connect(self.delete_kda)
        hb.addWidget(b)
        b = QtWidgets.QPushButton(_t("마커 보며 클릭으로 입력"))
        b.clicked.connect(lambda: self.right.setCurrentIndex(1))
        hb.addWidget(b)
        l.addLayout(hb)
        return g

    # ------------------------------------------------------------ settings <-> widgets
    def load_from_settings(self):
        if self.doc is not None and self.doc.figure is self.s and hasattr(self.main, "resolve_panel_refs"):
            self.main.resolve_panel_refs(self.doc)  # panels pointing at a file / at this image (≤1.4.1)
        s = self.s
        self._loading = True
        try:
            pairs = ((self.w_width, "width_in"), (self.w_gap, "panel_gap_in"),
                     (self.w_frame, "frame_lw"), (self.w_sx0, "strip_x0"), (self.w_sx1, "strip_x1"),
                     (self.w_sdy, "strip_dy"))
            for w, key in pairs:
                w.setValue(s[key])
            for w_, key in ((self.w_ml, "margin_left_px"), (self.w_mr, "margin_right_px")):
                w_.setValue(int(s["margin_px"] if s.get(key) is None else s[key]))
            self.w_font.setCurrentText(s["font"])
            for w, key in ((self.w_bold, "label_bold"), (self.w_corr, "use_corrected"),
                           (self.w_strip, "show_strip"), (self.w_minv, "marker_invert"), (self.w_kda, "show_kda")):
                w.setChecked(bool(s[key]))
            self.w_dpi.setValue(int(s.get("export_dpi", 600)))
            self.w_layout.setCurrentIndex(max(0, self.w_layout.findData(s.get("layout", "rows"))))
            full = s.get("layout") == "full"
            self.gel_crop_row.setEnabled(full)
            self.w_gel_label.setEnabled(full)
            self.w_gel_label.setText(s.get("gel_label", ""))
            if self.doc is not None and self.doc.raw is not None and self.fig_analysis().bands:
                crop = s.get("gel_box") or figure.default_gel_crop(self.fig_analysis(), self.doc.raw.shape)
                for sp, v in zip(self.w_gc, crop):
                    sp.setValue(int(v))
            self.w_unit.setCurrentText(s.get("unit", "kDa"))
            for key, sp in self.w_fonts.items():
                sp.setValue(float(s["fonts"].get(key, 8.0)))
            self.w_prot_side.setCurrentIndex(0 if s.get("protein_side", "left") == "left" else 1)
            self.w_kda_side.setCurrentIndex(0 if s.get("kda_side", "left") == "left" else 1)
            self.fill_panels()
            self.fill_tiers()
            self.fill_kda()
            self.fill_numbers()
            self._update_marker_label()
        finally:
            self._loading = False
        tip_choices(self.props_tabs.widget(1))  # a cut choice shows its whole text on hover
        self.refresh_reference()
        self.refresh_blots()
        self.refresh_objects()
        self.schedule()

    # ---- sidebar lists (mockup 1.0.1): 추가 / 그림 안의 것
    def refresh_objects(self):
        """그림 안의 것 (1.4.9): one list in the figure's order from top to bottom — tiers (with their
        group bars, which are only selected here), blots and number rows, each dragged by ⋮⋮ —
        then the blot settings and the things beside the blots."""
        s = self.s
        objs = []
        full = s.get("layout") == "full"
        src = self.sources() if self.doc is not None else {}
        own_tag = src.get("__own__", {}).get("tag", "")
        multi = any(p.get("doc") for p in s.get("panels", []))
        by_row = {p["row"]: p for p in s.get("panels", [])}
        items = self.preview.stack_items() if self.preview.layout_ else []
        if not items:  # nothing drawn yet: the tiers in their order
            items = [{"kind": "tier", "id": ti} for ti, t in enumerate(s.get("tiers", [])) if not t.get("off")]
        for it in items:
            kind, ident = it["kind"], it["id"]
            if kind == "tier":
                if not 0 <= ident < len(s["tiers"]):
                    continue
                t = s["tiers"][ident]
                if t.get("kind") == "lanes":
                    name = _t("레인 이름") if t.get("auto") else _t("이름 층 · ") + (
                        (t.get("condition") or "").strip() or " ".join(x for x in figure.tier_texts(s, t)[:4] if x))
                    objs.append((f"⋮⋮ {name}"[:40], own_tag if multi and t.get("auto") else "", {"kind": "tier", "ti": ident}))
                    if (t.get("condition") or "").strip():
                        objs.append((f"      {t['condition'].strip().replace('|', ' ')}"[:40], _t("조건 글자"),
                                     {"kind": "text", "key": f"cond:{ident}", "child": True}))
                else:
                    gs = t.get("groups", [])
                    title = _t("그룹 층 {0}").format(ident + 1)
                    if (t.get("condition") or "").strip():
                        title += f" · {t['condition'].strip()}"
                    objs.append((f"⋮⋮ {title}"[:40], _t("막대 {0}").format(len(gs)) if gs else _t("비어 있음"),
                                 {"kind": "tier", "ti": ident}))
                    for gi, g in enumerate(gs):
                        objs.append((f"      ━ {str(g.get('text', '')).replace('|', ' ')}"[:40],
                                     f"L{int(g['first']) + 1}–L{int(g['last']) + 1}",
                                     {"kind": "text", "key": f"group:{ident}:{gi}", "child": True}))
            elif kind == "panel":
                p = by_row.get(ident)
                if ident.startswith(figure.GEL_ROW):
                    did = ident.split(":", 1)[1] if ":" in ident else ""
                    tag = (src.get(did) or {}).get("tag", "") if did else own_tag
                    label = _t("블롯 (Full)") + (f" · {tag}" if tag else "")
                    objs.append((f"⋮⋮ {label}", "", {"kind": "panel", "row": ident}))
                    continue
                if p is None:
                    continue
                tag = (src.get(p["doc"]) or {}).get("tag", _t("닫힘")) if p.get("doc") else own_tag
                objs.append((f"⋮⋮ {p.get('label') or p['row']}", tag if multi else "", {"kind": "panel", "row": ident}))
            elif kind == "num" and 0 <= ident < len(s.get("numbers", [])):
                n = s["numbers"][ident]
                objs.append((_t("⋮⋮ 정량 숫자 · {0}").format(n.get('label', '')), "", {"kind": "num", "idx": ident}))
        n_own = sum(1 for p in s.get("panels", []) if not p.get("doc"))
        objs.append((_t("블롯 설정 · {0}").format(own_tag) + (" (Full)" if full else ""),
                     _t("패널 {0}").format(n_own) if not full else "", {"kind": "blot"}))
        if any(k.get("kda") not in (None, "") for k in s.get("kda", [])):
            objs.append((_t("   kDa 눈금"), "", {"kind": "text", "key": "kda:0"}))
        if self.doc is not None and getattr(self.doc, "marker", None) is not None and s.get("show_strip"):
            objs.append((_t("   마커 띠"), "", {"kind": "strip"}))
        self._objects = objs
        self.obj_title.setText(_t("그림 안의 것 · 끌어서 순서"))
        cur = next((i for i, o in enumerate(objs) if self._list_sel(o[2]) == self.selection), -1)
        self.obj_list.blockSignals(True)
        self.obj_list.set_rows([(t, n) for t, n, _ in objs], cur)
        grey = QtGui.QColor(142, 142, 147)
        for i, (_, _, sel) in enumerate(objs):  # tiers, blots and number rows can be dragged; bars only on the canvas
            it = self.obj_list.item(i)
            it.setData(Qt.UserRole, sel)
            fl = it.flags() & ~Qt.ItemIsDropEnabled
            it.setFlags(fl | Qt.ItemIsDragEnabled if sel.get("kind") in ("panel", "tier", "num") else fl & ~Qt.ItemIsDragEnabled)
            it.setForeground(grey if sel.get("child") else QtGui.QBrush())
        self.obj_list.blockSignals(False)

    def objects_menu(self, pos):
        """Right-click on a row of 그림 안의 것: take that thing out of the figure."""
        it = self.obj_list.itemAt(pos)
        row = self.obj_list.row(it) if it is not None else -1
        if not 0 <= row < len(self._objects):
            return
        title, _, sel = self._objects[row]
        self.select_from_list(row)
        menu = QtWidgets.QMenu(self)
        h = menu.addAction(title.replace("⋮⋮", "").strip()[:40])
        h.setEnabled(False)
        why = self._cannot_remove(sel)
        a = menu.addAction(_t("그림에서 빼기"), lambda: self.remove_object(sel))
        a.setEnabled(not why)
        if why:
            a.setToolTip(why)
            menu.setToolTipsVisible(True)
        menu.exec(self.obj_list.viewport().mapToGlobal(pos))

    def _cannot_remove(self, sel) -> str:
        """Why the row ``sel`` cannot be taken out ("" = it can)."""
        kind = sel.get("kind")
        if kind == "blot":
            return _t("블롯 설정은 뺄 수 없어요")
        return ""

    def remove_object(self, sel):
        s = self.s
        kind = sel.get("kind")
        if self._cannot_remove(sel):
            return
        if kind == "tier":
            self.delete_tier_at(sel["ti"])
            return
        if kind == "panel":
            row = sel["row"]
            if row == figure.GEL_ROW:  # the base image's whole blot
                self.toggle_own(False)
                return
            if row.startswith(figure.GEL_ROW + ":"):  # another image's whole blot: that image leaves the figure
                d = next((x for x in self.main.docs if self.doc_id(x) == row.split(":", 1)[1]), None)
                if d is not None:
                    self.toggle_image(d, False)
                return
            self.delete_selection(sel)
            return
        if kind == "num":
            if 0 <= sel["idx"] < len(s.get("numbers", [])):
                del s["numbers"][sel["idx"]]
            self.preview.select(None)
            self.fill_numbers()
            self.load_from_settings()
            return
        if kind == "strip":
            s["show_strip"] = False
            self.preview.select(None)
            self.load_from_settings()
            return
        key = sel.get("key", "")
        if key.startswith("kda:"):
            s["show_kda"] = False
            self.preview.select(None)
            self.load_from_settings()
        elif key.startswith("cond:"):
            s["tiers"][int(key.split(":")[1])]["condition"] = ""
            self.preview.select(None)
            self.load_from_settings()
        else:  # a group bar
            self.delete_selection(sel)

    def _on_objects_moved(self):
        """A row was dragged in 그림 안의 것: the figure follows the list's order (group bars go
        with their tier; they move between tiers only on the canvas)."""
        order = []
        for i in range(self.obj_list.count()):
            sel = self.obj_list.item(i).data(Qt.UserRole) or {}
            k = sel.get("kind")
            if k == "tier" and 0 <= sel["ti"] < len(self.s["tiers"]):
                order.append(("tier", self.s["tiers"][sel["ti"]]))
            elif k == "panel":
                order.append(("panel", sel["row"]))
            elif k == "num":
                order.append(("num", sel["idx"]))
        old = self.stack_order()
        if [(k, id(v) if k == "tier" else v) for k, v in order] == [(k, id(v) if k == "tier" else v) for k, v in old]:
            self.refresh_objects()  # e.g. a tier dropped among its own bars
            return
        sel = self.preview.selected
        tier = self.s["tiers"][sel["ti"]] if sel and sel.get("kind") == "tier" and 0 <= sel["ti"] < len(self.s["tiers"]) else None
        self.apply_stack(order)
        if tier is not None:
            ti = next(j for j, t in enumerate(self.s["tiers"]) if t is tier)
            sel = {"kind": "tier", "ti": ti}
            self.preview.select(sel)
            self.on_object_selected(sel)

    # ---- several images in one figure (Board B): 그림에 넣을 블롯
    @staticmethod
    def doc_id(d) -> str:
        """The id panels from other images use (ImageDoc.uid). Up to 1.4.0 this was the file path,
        so several blot regions of one file (I5 · x #1, I6 · x #2 …) shared it: ticking one image
        ticked them all, a second one could not be added and unticking removed the others."""
        return d.uid

    def sources(self) -> dict:
        """The other open images a panel may come from: {doc id: signal, analysis, tag, name}."""
        m = self.main
        out = {}
        for k, d in enumerate(m.docs):
            if d.raw is None or d is self.doc or not self.fig_analysis(d).bands:
                continue
            sig = m.get_corrected(d) if self.s.get("use_corrected") else d.signal
            mk = getattr(d, "marker", None)
            if mk is not None and d.figure is not None and int(d.figure.get("strip_x1", 0)) <= int(d.figure.get("strip_x0", 0)):
                d.figure["strip_x0"], d.figure["strip_x1"] = figure.guess_ladder_x(mk, self.fig_analysis(d))  # its marker strip
            out[self.doc_id(d)] = {"signal": sig, "rgb": d.rgb, "analysis": self.fig_analysis(d), "tag": m.doc_key(k), "name": d.name, "doc": d,
                               "figure": d.figure or {}, "marker": getattr(d, "marker", None)}
        if self.doc in m.docs:
            out["__own__"] = {"tag": m.doc_key(m.docs.index(self.doc)), "name": self.doc.name, "uid": self.doc.uid}
        return out

    def _foreign(self, did):
        return [p for p in self.s["panels"] if p.get("doc") == did]

    def refresh_blots(self):
        """그림에 넣을 블롯: every open image with a check box and its protein chips."""
        if self.doc is None or not hasattr(self, "blot_lay"):
            return
        from .ui import controls as _ctl

        while self.blot_lay.count():
            w = self.blot_lay.takeAt(0).widget()
            if w is not None:
                w.hide()  # gone at once: the old rows must not stay on screen under the new ones
                w.deleteLater()
        m = self.main
        for k, d in enumerate(m.docs):
            if d.raw is None:
                continue
            own = d is self.doc
            did = self.doc_id(d)
            panels = [p for p in self.s["panels"] if not p.get("doc")] if own else self._foreign(did)
            ready = own or bool(self.fig_analysis(d).bands)  # an image without bands stays listed, greyed out
            # the base image (기준) can be unticked too; it still places the lanes
            on = (not self.s.get("own_off")) if own else (ready and bool(panels))
            row = QtWidgets.QWidget()
            hl = QtWidgets.QHBoxLayout(row)
            hl.setContentsMargins(6, 2, 6, 0)
            cb = ElideCheckBox(f"{m.doc_key(k)} · {d.name}")
            cb.setChecked(on)
            cb.setEnabled(ready)
            hl.addWidget(cb, 1)
            if own:
                note = _t("기준") if on else _t("레인 기준")
                color = None
                cb.setToolTip(_t("{0}\n그림을 연 이미지입니다. 체크를 풀면 블롯은 빠지고, 레인 위치와 레인 이름은 계속 이 이미지를 따릅니다").format(d.name))
            elif not ready:
                note, color = _t("밴드 없음"), None
                cb.setToolTip(_t("{0}\n이 이미지에서 밴드를 먼저 찾으면 그림에 넣을 수 있습니다").format(d.name))
            elif d.mode == core.MODE_GEL:
                note, color = _t("겔"), None
            else:
                note, color = _t("레인 {0}개").format(len(figure.lane_centres(self.fig_analysis(d)))), None
            nl = QtWidgets.QLabel(note)
            if color:
                nl.setStyleSheet(f"color: {color}; font-size: 11px;")
            else:
                theme.hint(nl)
            hl.addWidget(nl)
            self.blot_lay.addWidget(row)
            if own:
                cb.toggled.connect(self.toggle_own)
            elif ready:
                cb.toggled.connect(lambda c, d=d: self.toggle_image(d, c))
            if not on:
                continue
            chips = QtWidgets.QWidget()
            fl = QtWidgets.QVBoxLayout(chips)  # rows of chips that fit the sidebar, left aligned
            fl.setSpacing(4)
            fl.setContentsMargins(30, 0, 6, 6)
            line, used_w = None, 0
            shown = ({p["row"] for p in panels if p.get("show", True)} if own
                     else {p.get("src_row") for p in panels})
            for r in self.fig_analysis(d).rows:
                b = QtWidgets.QPushButton(r.name)
                b.setCheckable(True)
                b.setChecked(r.name in shown)
                b.setStyleSheet("min-height: 20px; padding: 0 9px; font-size: 11px; border-radius: 10px;")
                b.toggled.connect(lambda c, d=d, name=r.name: self.toggle_protein(d, name, c))
                b.setSizePolicy(QtWidgets.QSizePolicy.Fixed, QtWidgets.QSizePolicy.Fixed)
                bw = b.fontMetrics().horizontalAdvance(r.name) + 22
                if bw > 190:  # one long protein name: cut to the sidebar
                    b.setText(b.fontMetrics().elidedText(r.name, Qt.ElideRight, 190 - 22))
                    b.setToolTip(r.name)
                    bw = 190
                b.setFixedWidth(bw)
                if line is None or used_w + bw > 190:
                    if line is not None:
                        line.addStretch(1)
                    line = QtWidgets.QHBoxLayout()
                    line.setSpacing(4)
                    fl.addLayout(line)
                    used_w = 0
                line.addWidget(b)
                used_w += bw + 4
            if line is not None:
                line.addStretch(1)
            self.blot_lay.addWidget(chips)
        # panels of images that are not open: listed too, so that unticking takes them out
        open_ids = {self.doc_id(d) for d in m.docs if d.raw is not None}
        gone = {}
        for p in self.s["panels"]:
            if p.get("doc") and p["doc"] not in open_ids:
                gone.setdefault(p["doc"], []).append(p)
        for did, ps in gone.items():
            row = QtWidgets.QWidget()
            hl = QtWidgets.QHBoxLayout(row)
            hl.setContentsMargins(6, 2, 6, 0)
            names = ", ".join(p.get("src_row") or p.get("label", "") for p in ps)
            cb = ElideCheckBox(_t("닫힌 이미지 · {0}").format(names))
            cb.setChecked(True)
            cb.setToolTip(cb.full_text() + "\n" + _t("이 패널의 이미지가 열려 있지 않습니다. 체크를 풀면 그림에서 뺍니다"))
            hl.addWidget(cb, 1)
            nl = QtWidgets.QLabel(_t("닫힘"))
            nl.setStyleSheet("color: #c93400; font-size: 11px;")
            hl.addWidget(nl)
            self.blot_lay.addWidget(row)
            cb.toggled.connect(lambda c, did=did: (not c) and self.drop_image(did))
        _ = _ctl

    def drop_image(self, did):
        self.s["panels"] = [p for p in self.s["panels"] if p.get("doc") != did]
        self.load_from_settings()

    def _new_foreign_panel(self, d, name):
        ri = next((i for i, r in enumerate(self.fig_analysis(d).rows) if r.name == name), 0)
        pad = int(round(0.6 * self.fig_analysis(d).rows[ri].height)) if self.fig_analysis(d).rows else 4
        key = core.unique_name(f"{name} · {d.name}", [p["row"] for p in self.s["panels"]])
        return {"row": key, "src_row": name, "doc": self.doc_id(d), "show": True, "label": f"IB: {name}",
                "pad_top": pad, "pad_bottom": pad}

    def toggle_image(self, d, on):
        did = self.doc_id(d)
        if on and not self._foreign(did):
            rows = self.fig_analysis(d).rows
            pick = next((r for r in rows if r.role != core.ROLE_CONTROL), rows[0] if rows else None)
            if pick is not None:
                self.s["panels"].append(self._new_foreign_panel(d, pick.name))
        elif not on:
            self.s["panels"] = [p for p in self.s["panels"] if p.get("doc") != did]
        self.load_from_settings()

    def toggle_own(self, on):
        """the base image's blot in or out of the figure (its protein choices are kept)."""
        self.s["own_off"] = not on
        self.preview.select(None)
        self.on_object_selected(None)
        QtCore.QTimer.singleShot(0, self.load_from_settings)

    def toggle_protein(self, d, name, on):
        if d is self.doc:
            for p in self.s["panels"]:
                if not p.get("doc") and p["row"] == name:
                    p["show"] = on
        else:
            did = self.doc_id(d)
            have = [p for p in self._foreign(did) if p.get("src_row") == name]
            if on and not have:
                self.s["panels"].append(self._new_foreign_panel(d, name))
            elif not on:
                self.s["panels"] = [p for p in self.s["panels"] if p not in have]
        QtCore.QTimer.singleShot(0, self.load_from_settings)

    def _report_missing(self, src):
        """빈 칸 in panels from other images: one line in the canvas footer."""
        msgs = []
        a = self.fig_analysis()
        a.ensure_lane_labels()
        for p in self.s["panels"]:
            sd = src.get(p.get("doc") or "")
            if not p.get("doc") or not p.get("show", True):
                continue
            if sd is None:
                msgs.append(_t("'{0}'의 이미지가 열려 있지 않습니다").format(p.get('label')))
                continue
        msgs = list(dict.fromkeys(msgs))
        if msgs:
            self.status(msgs[0] + (_t(" (외 {0}개)").format(len(msgs) - 1) if len(msgs) > 1 else ""))
        elif self.foot_msg.text().startswith("● ") and _t("열려 있지 않습니다") in self.foot_msg.text():
            self.status("")

    @staticmethod
    def _list_sel(sel: dict) -> dict:
        """The selection a row of 그림 안의 것 stands for."""
        if sel.get("kind") == "num":
            return {"kind": "text", "key": f"numlabel:{sel['idx']}"}
        return {k: v for k, v in sel.items() if k != "child"}

    def select_from_list(self, row):
        if 0 <= row < len(self._objects):
            sel = self._list_sel(self._objects[row][2])
            if not sel:
                return
            self.preview.select(sel)
            self.on_object_selected(sel)

    def add_from_list(self, what):
        if self.doc is None:
            return
        s = self.s
        sel = self.preview.selected or {}
        if what == "lanes":  # 이름 층: a new tier on top, every cell '–' (mockup board 2)
            self.add_tier_at(sel["ti"] if sel.get("kind") in ("tier", "cells") else 0)
            self.status(_t("새 이름 층: 칸을 클릭하거나 긁어서 고른 뒤 바로 타이핑하세요. 왼쪽 ⋮⋮ 를 끌면 층이 통째로 옮겨집니다"))
        elif what == "groups":
            if sel.get("kind") == "cells":
                self.make_group(sel["ti"], sel["lanes"])
                return
            lane_tiers = [i for i, t in enumerate(s["tiers"]) if t["kind"] == "lanes"]
            ti = lane_tiers[-1] if lane_tiers else 0
            n = len(s["lanes"])
            self.make_group(ti, list(range(min(2, n))))
            self.status(_t("레인 이름을 마우스로 긁어 고른 뒤 우클릭 › ‘그룹 막대로 묶기’ 로도 만들 수 있습니다"))
        elif what == "lanes_back":
            for ti, t in enumerate(s["tiers"]):
                if t.get("auto") and t.get("off"):
                    t.pop("off")
                    self.load_from_settings()
                    self.preview.select({"kind": "tier", "ti": ti})
                    self.on_object_selected({"kind": "tier", "ti": ti})
                    break
        elif what == "gtier":
            self.add_empty_group_tier()
        elif what == "cond":
            if not any(not t.get("off") for t in s["tiers"]):
                self.add_tier_at(0)
            ci = next(i for i, t in enumerate(s["tiers"]) if not t.get("off"))
            t = s["tiers"][ci]
            if not (t.get("condition") or "").strip():
                t["condition"] = "Condition"
            self.load_from_settings()
            self.select_from_key(f"cond:{ci}")
            self.preview.start_edit()
        elif what == "kda":
            self.right.setCurrentIndex(1)
            self.status(_t("마커 참고: 마커 밴드를 클릭하고 크기(kDa/bp)를 넣으세요"))
        elif what == "number":
            self.add_number()
            if s["numbers"]:
                self.load_from_settings()
                self.select_from_key(f"numlabel:{len(s['numbers']) - 1}")
        elif what == "image":
            self.main.open_image()

    def select_from_key(self, key):
        sel = {"kind": "text", "key": key}
        self.preview.select(sel)
        self.on_object_selected(sel)

    def set(self, key, value):
        if self._loading:
            return
        self.s[key] = value
        if key in ("strip_x0", "strip_x1", "strip_dy", "marker_invert", "use_corrected"):
            self.refresh_reference()
            if key != "use_corrected":
                self.main.refresh_marker_view()
        self.schedule()

    def schedule(self):
        self._timer.start()

    def analysis_changed(self):
        """Proteins/lanes/boxes changed in the main window."""
        self.set_doc(self.doc)

    # panels
    def fill_panels(self):
        t = self.panel_table
        t.blockSignals(True)
        t.setRowCount(len(self.s["panels"]))
        for i, p in enumerate(self.s["panels"]):
            it = QtWidgets.QTableWidgetItem(p["row"])
            it.setFlags(Qt.ItemIsUserCheckable | Qt.ItemIsEnabled)
            it.setCheckState(Qt.Checked if p.get("show", True) else Qt.Unchecked)
            t.setItem(i, 0, it)
            t.setItem(i, 1, QtWidgets.QTableWidgetItem(p["label"]))
            for col, key in ((2, "pad_top"), (3, "pad_bottom")):
                sp = _spin(-500, 2000, int(p.get(key, 0)), 1, None, " px")
                sp.valueChanged.connect(lambda v, p=p, key=key: self._panel_pad(p, key, v))
                t.setCellWidget(i, col, sp)
        t.blockSignals(False)

    def _panel_pad(self, p, key, v):
        p[key] = int(v)
        self.refresh_reference()
        self.schedule()

    def on_panel_item(self, item):
        p = self.s["panels"][item.row()]
        if item.column() == 0:
            p["show"] = item.checkState() == Qt.Checked
        elif item.column() == 1:
            p["label"] = item.text()
        self.refresh_reference()
        self.schedule()

    # ------------------------------------------------------------ header tiers
    ROTATIONS = (0, 30, 45, 60, 90)

    def _build_tiers(self):
        g = self._group(_t("레인 위 층 (위에서 아래 순서 · '|' = 줄바꿈)"))
        l = QtWidgets.QVBoxLayout(g)
        info = QtWidgets.QLabel(_t("층마다 '레인별 이름'(예: + − + −, 12h 24h) 또는 '그룹 막대'(여러 레인을 묶는 막대)를 고르고, 옆에 조건 설명(예: Dox, Cell number)을 넣을 수 있습니다. 표에서 층을 고르면 아래에서 내용을 고칩니다."))
        info.setWordWrap(True)
        theme.hint(info)
        l.addWidget(info)
        self.tier_table = QtWidgets.QTableWidget(0, 6)
        self.tier_table.setHorizontalHeaderLabels([_t("층"), _t("종류"), _t("조건 설명"), _t("설명 위치"), _t("회전"), _t("기울임")])
        self.tier_table.horizontalHeader().setSectionResizeMode(2, QtWidgets.QHeaderView.Stretch)
        self.tier_table.verticalHeader().setVisible(False)
        self.tier_table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.tier_table.setSelectionMode(QtWidgets.QAbstractItemView.SingleSelection)
        self.tier_table.setMaximumHeight(170)
        self.tier_table.itemChanged.connect(self.on_tier_item)
        self.tier_table.itemSelectionChanged.connect(self.on_tier_selected)
        l.addWidget(self.tier_table)
        hb = QtWidgets.QHBoxLayout()
        for text, fn in ((_t("+ 레인별 이름 층"), lambda: self.add_tier("lanes")), (_t("+ 그룹 막대 층"), lambda: self.add_tier("groups")),
                         ("▲", lambda: self.move_tier(-1)), ("▼", lambda: self.move_tier(1)), (_t("층 삭제"), self.delete_tier)):
            b = QtWidgets.QPushButton(text)
            b.clicked.connect(fn)
            hb.addWidget(b)
        hb.addStretch(1)
        l.addLayout(hb)
        # editor of the selected tier
        self.tier_detail = QtWidgets.QStackedWidget()
        self.tier_lane_table = QtWidgets.QTableWidget(0, 2)
        self.tier_lane_table.setHorizontalHeaderLabels([_t("레인"), _t("텍스트")])
        self.tier_lane_table.horizontalHeader().setSectionResizeMode(1, QtWidgets.QHeaderView.Stretch)
        self.tier_lane_table.verticalHeader().setVisible(False)
        self.tier_lane_table.itemChanged.connect(self.on_tier_lane_item)
        self.tier_detail.addWidget(self.tier_lane_table)
        gw = QtWidgets.QWidget()
        gl = QtWidgets.QVBoxLayout(gw)
        gl.setContentsMargins(0, 0, 0, 0)
        self.group_table = QtWidgets.QTableWidget(0, 3)
        self.group_table.setHorizontalHeaderLabels([_t("그룹 텍스트"), _t("시작 레인"), _t("끝 레인")])
        self.group_table.horizontalHeader().setSectionResizeMode(0, QtWidgets.QHeaderView.Stretch)
        self.group_table.verticalHeader().setVisible(False)
        self.group_table.itemChanged.connect(self.on_group_item)
        gl.addWidget(self.group_table, 1)
        hb = QtWidgets.QHBoxLayout()
        b = QtWidgets.QPushButton(_t("그룹 추가"))
        b.clicked.connect(self.add_group)
        hb.addWidget(b)
        b = QtWidgets.QPushButton(_t("선택 그룹 삭제"))
        b.clicked.connect(self.delete_group)
        hb.addWidget(b)
        self.w_bar = _controls_wrap(_t("막대 표시"))
        self.w_bar.toggled.connect(self.on_bar_toggled)
        hb.addWidget(self.w_bar)
        hb.addStretch(1)
        gl.addLayout(hb)
        self.tier_detail.addWidget(gw)
        self.tier_detail.setMinimumHeight(200)
        l.addWidget(self.tier_detail)
        self.cur_tier = 0
        return g

    def fill_tiers(self):
        t = self.tier_table
        t.blockSignals(True)
        tiers = self.s["tiers"]
        t.setRowCount(len(tiers))
        for i, tier in enumerate(tiers):
            it = QtWidgets.QTableWidgetItem(str(i + 1))
            it.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable)
            t.setItem(i, 0, it)
            kind = _t("레인별 이름") + (_t(" (레인 그룹)") if tier.get("auto") else "") if tier["kind"] == "lanes" else _t("그룹 막대")
            it = QtWidgets.QTableWidgetItem(kind)
            it.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable)
            t.setItem(i, 1, it)
            t.setItem(i, 2, QtWidgets.QTableWidgetItem(str(tier.get("condition", ""))))
            side = QtWidgets.QComboBox()
            side.addItem(_t("왼쪽"), "left")
            side.addItem(_t("오른쪽"), "right")
            side.setCurrentIndex(0 if tier.get("cond_side", "left") == "left" else 1)
            side.currentIndexChanged.connect(lambda _=None, tier=tier, cb=side: self._tier_set(tier, "cond_side", cb.currentData()))
            t.setCellWidget(i, 3, side)
            rot = QtWidgets.QComboBox()
            for r in self.ROTATIONS:
                rot.addItem(f"{r}°", r)
            rot.setCurrentIndex(max(0, rot.findData(int(tier.get("rotation", 0)))))
            rot.currentIndexChanged.connect(lambda _=None, tier=tier, cb=rot: self._tier_set(tier, "rotation", cb.currentData()))
            t.setCellWidget(i, 4, rot)
            it = QtWidgets.QTableWidgetItem()
            it.setFlags(Qt.ItemIsUserCheckable | Qt.ItemIsEnabled | Qt.ItemIsSelectable)
            it.setCheckState(Qt.Checked if tier.get("italic") else Qt.Unchecked)
            t.setItem(i, 5, it)
        self.cur_tier = min(self.cur_tier, len(tiers) - 1) if tiers else 0
        if tiers:
            t.selectRow(self.cur_tier)
        t.blockSignals(False)
        t.resizeColumnToContents(1)
        self.fill_tier_detail()

    def _tier_set(self, tier, key, value):
        tier[key] = value
        self.schedule()

    def on_tier_item(self, item):
        tier = self.s["tiers"][item.row()]
        if item.column() == 2:
            tier["condition"] = item.text()
        elif item.column() == 5:
            tier["italic"] = item.checkState() == Qt.Checked
        self.schedule()

    def on_tier_selected(self):
        rows = sorted({i.row() for i in self.tier_table.selectedIndexes()})
        if rows:
            self.cur_tier = rows[0]
            self.fill_tier_detail()

    def current_tier(self):
        tiers = self.s["tiers"]
        return tiers[self.cur_tier] if 0 <= self.cur_tier < len(tiers) else None

    def fill_tier_detail(self):
        tier = self.current_tier()
        if tier is None:
            self.tier_detail.setEnabled(False)
            return
        self.tier_detail.setEnabled(True)
        if tier["kind"] == "lanes":
            self.tier_detail.setCurrentIndex(0)
            t = self.tier_lane_table
            t.blockSignals(True)
            texts = figure.tier_texts(self.s, tier)
            t.setRowCount(len(texts))
            for i, tx in enumerate(texts):
                lab = self.s["lanes"][i]["label"] if i < len(self.s["lanes"]) else str(i + 1)
                it = QtWidgets.QTableWidgetItem(f"{i + 1}: {lab}")
                it.setFlags(Qt.ItemIsEnabled)
                t.setItem(i, 0, it)
                t.setItem(i, 1, QtWidgets.QTableWidgetItem(tx))
            t.blockSignals(False)
            t.resizeColumnToContents(0)
        else:
            self.tier_detail.setCurrentIndex(1)
            self.w_bar.blockSignals(True)
            self.w_bar.setChecked(bool(tier.get("bar", True)))
            self.w_bar.blockSignals(False)
            self.fill_groups()

    def on_tier_lane_item(self, item):
        tier = self.current_tier()
        if tier is None or item.column() != 1:
            return
        if tier.get("auto"):
            self.s["lanes"][item.row()]["text"] = item.text()
        else:
            tier["texts"][item.row()] = item.text()
        self.schedule()

    def add_tier(self, kind):
        i = self.add_tier_at(max(0, self.cur_tier), kind)
        if kind == "groups" and self.s["lanes"]:
            n = len(self.s["lanes"])
            self.s["tiers"][i]["groups"] = [{"text": "Group", "first": 0, "last": max(0, min(1, n - 1))}]
            self.load_from_settings()

    def move_tier(self, d):
        self.move_tier_to(self.cur_tier, self.cur_tier + d)

    def delete_tier(self):
        self.delete_tier_at(self.cur_tier)

    # groups of the selected group tier
    def _lane_combo(self, value, on_change):
        cb = QtWidgets.QComboBox()
        for i, l in enumerate(self.s["lanes"]):
            cb.addItem(f"{i + 1}: {l.get('text', '').replace('|', ' ')}", i)
        cb.setCurrentIndex(max(0, min(int(value), cb.count() - 1)))
        cb.currentIndexChanged.connect(lambda _: on_change(cb.currentData()))
        return cb

    def fill_groups(self):
        tier = self.current_tier()
        t = self.group_table
        t.blockSignals(True)
        groups = tier.get("groups", []) if tier and tier["kind"] == "groups" else []
        t.setRowCount(len(groups))
        for i, g in enumerate(groups):
            t.setItem(i, 0, QtWidgets.QTableWidgetItem(str(g["text"])))
            t.setCellWidget(i, 1, self._lane_combo(g["first"], lambda v, g=g: self._group_lane(g, "first", v)))
            t.setCellWidget(i, 2, self._lane_combo(g["last"], lambda v, g=g: self._group_lane(g, "last", v)))
        t.blockSignals(False)

    def _group_lane(self, g, key, v):
        g[key] = int(v)
        if g["first"] > g["last"]:
            g["first"], g["last"] = g["last"], g["first"]
            self.fill_groups()
        self.schedule()

    def on_group_item(self, item):
        tier = self.current_tier()
        if tier and item.column() == 0:
            tier["groups"][item.row()]["text"] = item.text()
            self.schedule()

    def on_bar_toggled(self, on):
        tier = self.current_tier()
        if tier and tier["kind"] == "groups":
            tier["bar"] = bool(on)
            self.schedule()

    def add_group(self):
        tier = self.current_tier()
        n = len(self.s["lanes"])
        if tier is None or tier["kind"] != "groups" or not n:
            return
        used = max((g["last"] for g in tier["groups"]), default=-1)
        first = min(used + 1, n - 1)
        tier["groups"].append({"text": "Group", "first": first, "last": min(first + 1, n - 1)})
        self.fill_groups()
        self.schedule()

    def delete_group(self):
        tier = self.current_tier()
        if tier is None or tier["kind"] != "groups":
            return
        for r in sorted({i.row() for i in self.group_table.selectedIndexes()}, reverse=True):
            del tier["groups"][r]
        self.fill_groups()
        self.schedule()

    # ------------------------------------------------------------ fonts and sides
    def _build_fonts(self):
        g = self._group(_t("글자 크기 (종류별)"))
        f = QtWidgets.QFormLayout(g)
        self.w_fonts = {}
        for key, (label, _) in figure.FONT_CATEGORIES.items():
            sp = _spin(3.0, 36.0, 8.0, 0.5, 1, " pt")
            sp.valueChanged.connect(lambda v, key=key: self.set_font(key, v))
            self.w_fonts[key] = sp
            f.addRow(label, sp)
        hb = QtWidgets.QHBoxLayout()
        for text, d in ((_t("모두 −0.5"), -0.5), (_t("모두 +0.5"), 0.5)):
            b = QtWidgets.QPushButton(text)
            b.clicked.connect(lambda _=None, d=d: self.bump_fonts(d))
            hb.addWidget(b)
        hb.addStretch(1)
        f.addRow(_t("모든 글자"), hb)
        b = QtWidgets.QPushButton(_t("글자별 조절 모두 초기화"))
        b.setToolTip(_t("우클릭/드래그로 바꾼 개별 글자의 크기·각도·위치를 모두 되돌립니다"))
        b.clicked.connect(self.reset_overrides)
        f.addRow(b)
        self.w_prot_side = QtWidgets.QComboBox()
        self.w_kda_side = QtWidgets.QComboBox()
        for cb, key in ((self.w_prot_side, "protein_side"), (self.w_kda_side, "kda_side")):
            cb.addItem(_t("왼쪽"), "left")
            cb.addItem(_t("오른쪽"), "right")
            cb.currentIndexChanged.connect(lambda _=None, cb=cb, key=key: self.set(key, cb.currentData()))
        self._keep(self.w_prot_side)  # 1.5.7: on the blot's page / the kDa tick's page
        self._keep(self.w_kda_side)
        return g

    def set_font(self, key, v):
        if self._loading:
            return
        self.s["fonts"][key] = float(v)
        self.schedule()

    def bump_fonts(self, d):
        for k in self.s["fonts"]:
            self.s["fonts"][k] = max(3.0, round(float(self.s["fonts"][k]) + d, 1))
        for o in self.s["overrides"].values():
            if o.get("size"):
                o["size"] = max(3.0, round(float(o["size"]) + d, 1))
        self.load_from_settings()

    def reset_overrides(self):
        self.s["overrides"] = {}
        self.schedule()

    # ------------------------------------------------------------ direct editing in the preview (1.2)
    @staticmethod
    def key_cat(key: str) -> str:
        head = key.split(":")[0]
        return {"numlabel": "number", "num": "number"}.get(head, head)

    def sel_keys(self, sel) -> List[str]:
        """Text keys a selection stands for (a tier: all its texts)."""
        sel = sel or {}
        kind = sel.get("kind")
        if kind == "text":
            return [sel["key"]]
        if kind == "texts":
            return list(sel["keys"])
        if kind == "cells":
            return [f"lane:{sel['ti']}:{li}" for li in sel["lanes"]]
        if kind == "tier" and 0 <= sel["ti"] < len(self.s["tiers"]):
            t = self.s["tiers"][sel["ti"]]
            if t["kind"] == "lanes":
                return [f"lane:{sel['ti']}:{li}" for li in range(len(self.s["lanes"]))]
            return [f"group:{sel['ti']}:{gi}" for gi in range(len(t.get("groups", [])))]
        return []

    def sel_text(self, sel) -> Optional[str]:
        """Current text of a selection for the in-place editor (None = not editable)."""
        keys = self.sel_keys(sel) if (sel or {}).get("kind") in ("text", "texts", "cells") else []
        vals = []
        for key in keys:
            try:
                acc = self._text_access(key)
            except (IndexError, KeyError, ValueError):
                acc = None
            if acc is None:
                return None
            vals.append(str(acc[0]()).replace("\n", "|"))
        if not vals:
            return None
        return vals[0] if len(set(vals)) == 1 else ""

    def on_text_committed(self, sel, text):
        for key in self.sel_keys(sel):
            acc = self._text_access(key)
            if acc is not None:
                acc[1](text)
        self.load_from_settings()
        self.preview.select(sel)
        self.on_object_selected(sel)

    def sel_style(self, sel) -> dict:
        keys = self.sel_keys(sel)
        if not keys:
            return {}
        st = [self._key_style(k) for k in keys]
        out = dict(st[0])
        out["mixed"] = len({x["size"] for x in st}) > 1
        return out

    def _key_style(self, key) -> dict:
        s = self.s
        cat = self.key_cat(key)
        o = s["overrides"].get(key, {})
        head, *rest = key.split(":")
        tier = s["tiers"][int(rest[0])] if head in ("lane", "group", "cond") and rest and int(rest[0]) < len(s["tiers"]) else {}
        bold_default = cat == "protein" and s.get("label_bold", True)
        rot = o.get("rot")
        if rot is None and head in ("lane", "group"):
            rot = tier.get("rotation", 0)
        return {"size": float(o.get("size") or s["fonts"].get(cat, s.get("font_size", 8.0))),
                "bold": bool(o.get("bold", bold_default)), "italic": bool(o.get("italic", tier.get("italic", False))),
                "rot": float(rot or 0)}

    def apply_style(self, sel, **kw):
        """size / bold / italic / rot for every text of a selection (a tier's angle is the tier's)."""
        if (sel or {}).get("kind") == "tier" and "rot" in kw:
            self.s["tiers"][sel["ti"]]["rotation"] = int(round(kw.pop("rot")))
        for key in self.sel_keys(sel):
            o = self.s["overrides"].setdefault(key, {})
            for k_, v in kw.items():
                if k_ == "rot" and not v:
                    o.pop("rot", None)
                else:
                    o[k_] = v
            if not o:
                self.s["overrides"].pop(key, None)
        self.render()
        self.preview.select(sel)
        self.on_object_selected(sel)

    def on_tool_action(self, act, value, sel):
        st = self.sel_style(sel)
        size = float(st.get("size", 8.0))
        if act == "size":
            self.apply_style(sel, size=float(value))
        elif act in ("bigger", "smaller"):
            self.apply_style(sel, size=max(3.0, size + (0.5 if act == "bigger" else -0.5)))
        elif act in ("bold", "italic"):
            self.apply_style(sel, **{act: bool(value)})
        elif act == "rot":
            self.apply_style(sel, rot=float(value))

    def on_text_resized(self, key, factor):
        size = self._key_style(key)["size"]
        self.apply_style({"kind": "text", "key": key}, size=max(3.0, round(size * factor * 2) / 2))

    def on_key_action(self, act, sel):
        kind = sel.get("kind")
        if act in ("bold", "italic"):
            self.apply_style(sel, **{act: not self.sel_style(sel).get(act)})
        elif act in ("bigger", "smaller"):
            self.on_tool_action(act, None, sel)
        elif act == "dup" and kind in ("tier", "cells"):
            self.duplicate_tier(sel["ti"])
        elif act == "group" and kind == "cells":
            self.make_group(sel["ti"], sel["lanes"])
        elif act == "delete":
            self.delete_selection(sel)

    def delete_selection(self, sel):
        s = self.s
        kind = sel.get("kind")
        if kind == "tier":
            self.delete_tier_at(sel["ti"])
            return
        if kind == "panel":
            p = next((p for p in s["panels"] if p["row"] == sel["row"]), None)
            if p is not None:
                p["show"] = False
                self.preview.select(None)
                self.load_from_settings()
                self.status(_t("'{0}' 패널을 그림에서 숨겼습니다 (왼쪽 칩으로 다시 켭니다)").format(p.get('label') or p['row']))
            return
        groups_gone = []
        for key in self.sel_keys(sel):
            head, *rest = key.split(":")
            if head == "group":
                groups_gone.append((int(rest[0]), int(rest[1])))
                continue
            if head == "protein":
                p = next((p for p in s["panels"] if p["row"] == key.split(":", 1)[1]), None)
                if p is not None:
                    p["show"] = False
                continue
            acc = self._text_access(key)
            if acc is not None:
                acc[1]("")
        for ti, gi in sorted(groups_gone, reverse=True):
            del s["tiers"][ti]["groups"][gi]
        self.preview.select(sel if kind == "cells" else None)
        self.load_from_settings()

    # ---- tiers
    def _set_tiers(self, new: list):
        """Replace the tier list; per-text adjustments (keyed by tier index) follow their tier."""
        old = self.s["tiers"]
        where = {id(t): i for i, t in enumerate(new)}
        remap = {i: where.get(id(t)) for i, t in enumerate(old)}
        ov = {}
        for key, o in self.s["overrides"].items():
            head, *rest = key.split(":")
            if head in ("lane", "group", "cond") and rest:
                j = remap.get(int(rest[0]))
                if j is None:
                    continue
                key = ":".join([head, str(j)] + rest[1:])
            ov[key] = o
        self.s["overrides"] = ov
        self.s["tiers"] = new

    def add_tier_at(self, i: int, kind: str = "lanes", pattern: str = "dash"):
        tiers = list(self.s["tiers"])
        below = None
        if pattern == "copy" and i < len(tiers) and tiers[i]["kind"] == "lanes":
            below = figure.tier_texts(self.s, tiers[i])
        tier = figure.default_tier(kind, len(self.s["lanes"]), pattern)
        if below is not None:
            tier["texts"] = figure.fill_texts("copy", len(self.s["lanes"]), below)
        i = max(0, min(i, len(tiers)))
        if i < len(tiers):
            tier["pos"] = tiers[i].get("pos", "top")  # right above that tier, wherever it is (1.4.9)
        tiers.insert(i, tier)
        self._set_tiers(tiers)
        self.cur_tier = i
        self.load_from_settings()
        sel = {"kind": "tier", "ti": i}
        self.preview.select(sel)
        self.on_object_selected(sel)
        return i

    def fill_tier(self, ti: int, pattern: str, lanes: Optional[List[int]] = None):
        t = self.s["tiers"][ti]
        if t["kind"] != "lanes":
            return
        n = len(self.s["lanes"])
        below = figure.tier_texts(self.s, self.s["tiers"][ti + 1]) if ti + 1 < len(self.s["tiers"]) and \
            self.s["tiers"][ti + 1]["kind"] == "lanes" else [l.get("text", "") for l in self.s["lanes"]]
        vals = figure.fill_texts(pattern, n, below)
        lanes = list(range(n)) if lanes is None else lanes
        for j, li in enumerate(sorted(lanes)):
            v = vals[li] if pattern in ("copy", "dash", "empty") else vals[j] if j < len(vals) else ""
            if t.get("auto"):
                self.s["lanes"][li]["text"] = v
            else:
                t["texts"][li] = v
        self.load_from_settings()

    def move_panel_to(self, row: str, n: int):
        """A blot dragged up/down in the preview (1.4.5): ``n`` = insertion point among the panels
        shown (0 = top). Hidden panels keep their places in the list."""
        shown = [p["row"] for p in (self.preview.layout_ or {}).get("panels", [])]
        if row not in shown:
            return
        i = shown.index(row)
        if n in (i, i + 1):
            return
        if row.startswith(figure.GEL_ROW):  # Full blot: a whole image moves (all its panels, as a block)
            doc_of = lambda r: r.split(":", 1)[1] if ":" in r else ""  # noqa: E731
            me_doc = doc_of(row)
            block = [p for p in self.s["panels"] if (p.get("doc") or "") == me_doc]
            rest = [p for p in self.s["panels"] if (p.get("doc") or "") != me_doc]
            if n < len(shown):
                tgt = doc_of(shown[n])
                at = next((j for j, p in enumerate(rest) if (p.get("doc") or "") == tgt), len(rest))
            else:
                at = len(rest)
            self.s["panels"] = rest[:at] + block + rest[at:]
            self.load_from_settings()
            self.render()
            self.status(_t("블롯을 {0}로 옮겼습니다").format(_t("위") if n < i else _t("아래")))
            return
        panels = list(self.s["panels"])
        me = next((p for p in panels if p["row"] == row), None)
        if me is None:
            return
        panels.remove(me)
        if n < len(shown):
            at = next(j for j, p in enumerate(panels) if p["row"] == shown[n])
        else:
            at = next(j for j, p in enumerate(panels) if p["row"] == shown[-1]) + 1
        panels.insert(at, me)
        self.s["panels"] = panels
        self.load_from_settings()
        self.render()
        sel = {"kind": "panel", "row": row}
        self.preview.select(sel)
        self.on_object_selected(sel)
        self.status(_t("블롯을 {0}로 옮겼습니다").format(_t("위") if n < i else _t("아래")))

    def move_tier_to(self, ti: int, to: int):
        """한 층 위로 / 아래로: one step up or down the whole stack (1.4.9)."""
        i = self.preview.stack_index("tier", ti)
        if i is None or to == ti:
            return
        self.on_stack_moved("tier", ti, i - 1 if to < ti else i + 2)

    # ---- the vertical stack: tiers, blots and number rows in one order (1.4.9)
    def stack_order(self) -> list:
        """[(kind, item)] from top to bottom as drawn: ("tier", tier dict), ("panel", row), ("num", index)."""
        out = []
        for it in self.preview.stack_items():
            if it["kind"] == "tier":
                if 0 <= it["id"] < len(self.s["tiers"]):
                    out.append(("tier", self.s["tiers"][it["id"]]))
            else:
                out.append((it["kind"], it["id"]))
        return out

    def apply_stack(self, order: list, sel: Optional[dict] = None):
        """Put everything in ``order`` (from stack_order, rearranged): every tier and number row
        gets its place (pos) between the blots, the tiers and the blots their order."""
        pos = figure.stack_positions([(k, id(v) if k == "tier" else v) for k, v in order])
        new_tiers = [v for k, v in order if k == "tier"]
        new_tiers += [t for t in self.s["tiers"] if all(t is not u for u in new_tiers)]
        for (k, v), ps in zip(order, pos):
            if k == "tier":
                v["pos"] = ps
            elif k == "num" and 0 <= int(v) < len(self.s["numbers"]):
                self.s["numbers"][int(v)]["pos"] = ps
        self._set_tiers(new_tiers)
        rows = [v for k, v in order if k == "panel"]
        if any(r.startswith(figure.GEL_ROW) for r in rows):  # Full blot: whole images move as blocks
            doc_of = lambda r: r.split(":", 1)[1] if ":" in r else ""  # noqa: E731
            docs = [doc_of(r) for r in rows]
            self.s["panels"] = sorted(self.s["panels"], key=lambda p: docs.index(p.get("doc") or "")
                                      if (p.get("doc") or "") in docs else len(docs))
        else:
            it = iter(rows)
            by = {p["row"]: p for p in self.s["panels"]}
            self.s["panels"] = [by[next(it)] if p["row"] in rows else p for p in self.s["panels"]]
        self.load_from_settings()
        self.render()
        if sel:
            self.preview.select(sel)
            self.on_object_selected(sel)

    def on_stack_moved(self, kind: str, ident, n: int):
        """A tier or a blot dragged (canvas ⋮⋮, 그림 안의 것, ⌘↑/⌘↓) to insertion point ``n``."""
        order = self.stack_order()
        tier = self.s["tiers"][ident] if kind == "tier" and 0 <= ident < len(self.s["tiers"]) else None
        i = next((j for j, (k, v) in enumerate(order) if k == kind and (v is tier if tier is not None else v == ident)), None)
        if i is None or n in (i, i + 1):
            return
        item = order.pop(i)
        order.insert(n - 1 if n > i else n, item)
        self.apply_stack(order)
        if tier is not None:
            ti = next(j for j, t in enumerate(self.s["tiers"]) if t is tier)
            self.cur_tier = ti
            sel = {"kind": "tier", "ti": ti}
        else:
            sel = {"kind": "panel", "row": ident} if kind == "panel" else None
        if sel:
            self.preview.select(sel)
            self.on_object_selected(sel)
        self.status(_t("순서를 바꿨습니다"))

    def bar_fits(self, tier: dict, first: int, last: int, skip=None) -> bool:
        return all(g is skip or int(g["last"]) < first or int(g["first"]) > last for g in tier.get("groups", []))

    def on_bar_moved(self, ti: int, gi: int, to, shift: int = 0):
        """One group bar dragged to another group tier, or to a new tier at stack insertion point
        ``to[1]`` (1.4.9). The tier it leaves stays, even when empty."""
        try:
            src = self.s["tiers"][ti]
            g = src["groups"][gi]
        except (IndexError, KeyError):
            return
        n = len(self.s["lanes"])
        first, last = int(g["first"]) + shift, int(g["last"]) + shift
        if first < 0 or last >= n:
            return
        if to[0] == "tier":
            dst = self.s["tiers"][to[1]]
            if dst["kind"] != "groups" or not self.bar_fits(dst, first, last, skip=g if dst is src else None):
                self.status(_t("그 층에는 같은 레인에 막대가 있어 놓을 수 없습니다"))
                return
            held = self._hold_group_overrides()
            src["groups"].remove(g)
            g["first"], g["last"] = first, last
            dst["groups"].append(g)
            dst["groups"].sort(key=lambda x: int(x["first"]))
            self._put_group_overrides(held)
            self.load_from_settings()
            self.render()
        else:
            order = self.stack_order()
            dst = figure.default_tier("groups", n)
            held = self._hold_group_overrides()
            src["groups"].remove(g)
            g["first"], g["last"] = first, last
            dst["groups"] = [g]
            order.insert(max(0, min(int(to[1]), len(order))), ("tier", dst))
            self.apply_stack(order)
            self._put_group_overrides(held)
            self.render()
        tj = next(j for j, t in enumerate(self.s["tiers"]) if t is dst)
        gj = next(j for j, x in enumerate(dst["groups"]) if x is g)
        sel = {"kind": "text", "key": f"group:{tj}:{gj}"}
        self.preview.select(sel)
        self.on_object_selected(sel)
        self.status(_t("그룹 막대를 옮겼습니다"))

    def _hold_group_overrides(self) -> list:
        """Take the per-bar text adjustments out, tied to their bars (put back with _put_group_overrides)."""
        held = []
        for key in [k for k in self.s["overrides"] if k.startswith("group:")]:
            _, ti, gi = key.split(":")
            o = self.s["overrides"].pop(key)
            try:
                t = self.s["tiers"][int(ti)]
                held.append((t["groups"][int(gi)], o))
            except (IndexError, KeyError, ValueError):
                pass
        return held

    def _put_group_overrides(self, held: list):
        for g, o in held:
            for ti, t in enumerate(self.s["tiers"]):
                gi = next((j for j, x in enumerate(t.get("groups", [])) if x is g), None)
                if gi is not None:
                    self.s["overrides"][f"group:{ti}:{gi}"] = o
                    break

    def add_empty_group_tier(self):
        """추가 › 그룹 층 (빈 층): an empty group tier above the selected tier (else on top)."""
        sel = self.preview.selected or {}
        tiers = list(self.s["tiers"])
        t = figure.default_tier("groups", len(self.s["lanes"]))
        if sel.get("kind") in ("tier", "cells") and 0 <= sel["ti"] < len(tiers):
            i = sel["ti"]
            t["pos"] = tiers[i].get("pos", "top")
        else:
            i = 0
        tiers.insert(i, t)
        self._set_tiers(tiers)
        self.cur_tier = i
        self.load_from_settings()
        self.render()
        sel = {"kind": "tier", "ti": i}
        self.preview.select(sel)
        self.on_object_selected(sel)
        self.status(_t("빈 그룹 층을 넣었습니다. 그룹 막대를 끌어다 놓으세요 (필요 없으면 층 삭제)"))

    def move_bar_menu(self, menu, ti: int, gi: int):
        """그룹 막대 우클릭 › 다른 층으로 옮기기 ▸"""
        g = self.s["tiers"][ti]["groups"][gi]
        sub = menu.addMenu(_t("다른 층으로 옮기기"))
        for tj, t in enumerate(self.s["tiers"]):
            if t["kind"] != "groups" or tj == ti:
                continue
            names = " · ".join(x.get("text", "") for x in t.get("groups", [])[:3]) or _t("비어 있음")
            a = sub.addAction(_t("그룹 층 {0} ({1})").format(tj + 1, names), lambda tj=tj: self.on_bar_moved(ti, gi, ("tier", tj)))
            a.setEnabled(self.bar_fits(t, int(g["first"]), int(g["last"])))
        sub.addSeparator()
        i = self.preview.stack_index("tier", ti)
        if i is not None:
            sub.addAction(_t("새 층 (위)"), lambda: self.on_bar_moved(ti, gi, ("new", i)))
            sub.addAction(_t("새 층 (아래)"), lambda: self.on_bar_moved(ti, gi, ("new", i + 1)))

    def duplicate_tier(self, ti: int):
        import copy as _copy

        tiers = list(self.s["tiers"])
        t = _copy.deepcopy(tiers[ti])
        t.pop("auto", None)
        if t["kind"] == "lanes":
            t["texts"] = figure.tier_texts(self.s, tiers[ti])
        tiers.insert(ti + 1, t)
        self._set_tiers(tiers)
        self.load_from_settings()
        self.preview.select({"kind": "tier", "ti": ti + 1})
        self.on_object_selected({"kind": "tier", "ti": ti + 1})

    def delete_tier_at(self, ti: int):
        tiers = list(self.s["tiers"])
        if not (0 <= ti < len(tiers)):
            return
        if tiers[ti].get("auto"):  # the lane names leave the figure (kept in the main window; [+] puts them back)
            tiers[ti]["off"] = True
            self.preview.select(None)
            self.on_object_selected(None)
            self.load_from_settings()
            self.status(_t("레인 이름 층을 그림에서 뺐습니다. 다시 넣으려면 [+] › 레인 이름 층"))
            return
        del tiers[ti]
        self._set_tiers(tiers)
        self.cur_tier = max(0, ti - 1)
        self.preview.select(None)
        self.on_object_selected(None)
        self.load_from_settings()

    # ---- groups
    def make_group(self, ti: int, lanes: List[int], text: str = "Group"):
        """그룹 막대로 묶기: a bar over the chosen lanes, in the group tier right above (a new one
        when there is none or the lanes are taken there); its text is edited at once."""
        if not lanes:
            return
        first, last = min(lanes), max(lanes)
        tiers = list(self.s["tiers"])
        order = self.stack_order()
        i = next((j for j, (k, v) in enumerate(order) if k == "tier" and v is tiers[ti]), None)
        up = order[i - 1] if i else None  # the row right above in the figure
        above = next((j for j, t in enumerate(tiers) if up and up[0] == "tier" and t is up[1]), -1)
        free = above >= 0 and tiers[above]["kind"] == "groups" and self.bar_fits(tiers[above], first, last)
        if not free:
            tier = figure.default_tier("groups", len(self.s["lanes"]))
            tier["pos"] = tiers[ti].get("pos", "top")
            tiers.insert(ti, tier)
            self._set_tiers(tiers)
            above = ti
        groups = self.s["tiers"][above].setdefault("groups", [])
        groups.append({"text": text, "first": first, "last": last})
        groups.sort(key=lambda g: int(g["first"]))
        gi = next(i for i, g in enumerate(groups) if int(g["first"]) == first and int(g["last"]) == last)
        self.load_from_settings()
        self.render()
        sel = {"kind": "text", "key": f"group:{above}:{gi}"}
        self.preview.select(sel)
        self.on_object_selected(sel)
        self.preview.start_edit()
        self.status(_t("그룹 이름을 바로 입력하세요 (Enter로 확정). 막대 끝 네모를 끌면 범위가 바뀝니다"))

    def on_group_resized(self, ti, gi, first, last):
        try:
            g = self.s["tiers"][ti]["groups"][gi]
        except (IndexError, KeyError):
            return
        g["first"], g["last"] = int(first), int(last)
        self.load_from_settings()
        self.render()
        sel = {"kind": "text", "key": f"group:{ti}:{gi}"}
        self.preview.select(sel)
        self.on_object_selected(sel)

    def number_cells(self, ti, lanes):
        t = self.s["tiers"][ti]
        for j, li in enumerate(sorted(lanes)):
            if t.get("auto"):
                self.s["lanes"][li]["text"] = str(j + 1)
            else:
                t["texts"][li] = str(j + 1)
        self.load_from_settings()

    def ask_same_text(self, sel):
        v, ok = QtWidgets.QInputDialog.getText(self, _t("같은 글자 넣기"), _t("고른 칸에 넣을 글자:"), text=self.sel_text(sel) or "")
        if ok:
            self.on_text_committed(sel, v)

    # ---- context menu (right-click)
    def on_context_menu(self, sel, gpos):
        if self.doc is None:
            return
        kind = sel.get("kind")
        menu = QtWidgets.QMenu(self)
        lanes_lab = lambda ls: ", ".join(  # noqa: E731
            str(self.s["lanes"][i].get("label", i + 1)) for i in ls[:6]) + (" …" if len(ls) > 6 else "")
        if kind == "cells":
            ti, ls = sel["ti"], sel["lanes"]
            t = menu.addAction(_t("레인 {0}개 ({1})").format(len(ls), lanes_lab(ls)))
            t.setEnabled(False)
            a = menu.addAction(_t("그룹 막대로 묶기"), lambda: self.make_group(ti, ls))
            a.setShortcut(QtGui.QKeySequence("Ctrl+G"))
            menu.addAction(_t("위에 이름 층 추가"), lambda: self.add_tier_at(ti))
            menu.addAction(_t("같은 글자 넣기…"), lambda: self.ask_same_text(sel))
            menu.addAction(_t("번호 매기기 (1, 2, 3 …)"), lambda: self.number_cells(ti, ls))
            sub = menu.addMenu(_t("이 칸들 채우기"))
            for pat, label in figure.TIER_FILLS:
                sub.addAction(label, lambda pat=pat: self.fill_tier(ti, pat, ls))
            menu.addSeparator()
            menu.addAction(_t("글자 크기…"), lambda: self._ask_sel_size(sel))
            menu.addAction(_t("칸 비우기"), lambda: self.delete_selection(sel))
        elif kind == "tier":
            ti = sel["ti"]
            tier = self.s["tiers"][ti]
            if tier["kind"] == "lanes":
                sub = menu.addMenu(_t("이 층 채우기"))
                for pat, label in figure.TIER_FILLS:
                    sub.addAction(label, lambda pat=pat: self.fill_tier(ti, pat))
            menu.addAction(_t("위에 이름 층 추가"), lambda: self.add_tier_at(ti))
            menu.addSeparator()
            a = menu.addAction(_t("한 층 위로"), lambda: self.move_tier_to(ti, ti - 1))
            a.setEnabled(ti > 0)
            a = menu.addAction(_t("한 층 아래로"), lambda: self.move_tier_to(ti, ti + 1))
            a.setEnabled(ti + 1 < len(self.s["tiers"]))
            menu.addAction(_t("층 복제"), lambda: self.duplicate_tier(ti))
            menu.addAction(_t("그림에서 빼기") if tier.get("auto") else _t("층 삭제"), lambda: self.delete_tier_at(ti))
        elif kind in ("text", "texts"):
            keys = self.sel_keys(sel)
            info = self._text_info(keys[0]) or {"text": keys[0]}
            t = menu.addAction(f"'{info['text'][:24]}'" + (_t(" 외 {0}개").format(len(keys) - 1) if len(keys) > 1 else ""))
            t.setEnabled(False)
            if self.sel_text(sel) is not None:
                menu.addAction(_t("글자 고치기\tEnter"), self.preview.start_edit)
            menu.addAction(_t("글자 크기…"), lambda: self._ask_sel_size(sel))
            st = self.sel_style(sel)
            menu.addAction(_t("각도… ({0:g}°)").format(st.get('rot', 0)), lambda: self._ask_sel_rot(sel))
            if any(self.s["overrides"].get(k) for k in keys):
                menu.addAction(_t("이 글자 조절 모두 초기화"), lambda: (
                    [self.s["overrides"].pop(k, None) for k in keys], self.render()))
            if kind == "text" and keys[0].startswith("group:"):
                _, ti, gi = keys[0].split(":")
                tier = self.s["tiers"][int(ti)]
                menu.addSeparator()
                a = menu.addAction(_t("막대 표시"))
                a.setCheckable(True)
                a.setChecked(bool(tier.get("bar", True)))
                a.toggled.connect(lambda on: (tier.__setitem__("bar", on), self.render()))
                self.move_bar_menu(menu, int(ti), int(gi))
                menu.addAction(_t("이 그룹 지우기"), lambda: self.delete_selection(sel))
            cat = self.key_cat(keys[0])
            if cat in figure.FONT_CATEGORIES:
                menu.addSeparator()
                label = figure.FONT_CATEGORIES[cat][0]
                menu.addAction(_t("'{0}' 전체 글자 크기… ({1:g} pt)").format(label, self.s['fonts'].get(cat, 8)), lambda: self._ask_cat_size(cat))
        elif kind in ("panel", "blot"):
            p = next((q for q in self.s["panels"] if q["row"] == sel.get("row")), None) if kind == "panel" else None
            did = (p or {}).get("doc") or "__own__"
            src = self.sources()
            tag = (src.get(did) or {}).get("tag", "") if did != "__own__" else src.get("__own__", {}).get("tag", "")
            t = menu.addAction(_t("밝기·대비 · 블롯 {0}").format(tag))
            t.setEnabled(False)
            cur = figure.brightness_of(self.s, did)
            grp = QtGui.QActionGroup(menu)
            for key, text in self.BRIGHTNESS:
                a = menu.addAction(_t(text))
                a.setCheckable(True)
                a.setChecked(key == cur)
                grp.addAction(a)
                a.triggered.connect(lambda _=False, key=key: self.set_brightness(did, key))
            if kind == "panel":
                menu.addSeparator()
                menu.addAction(_t("이 패널 그림에서 숨기기"), lambda: self.delete_selection(sel))
        else:
            menu.addAction(_t("위에 이름 층 추가"), lambda: self.add_tier_at(0))
        menu.exec(gpos)

    def _ask_sel_size(self, sel):
        v, ok = QtWidgets.QInputDialog.getDouble(self, _t("글자 크기"), _t("크기 (pt):"), float(self.sel_style(sel).get("size", 8.0)),
                                                 3.0, 72.0, 1)
        if ok:
            self.apply_style(sel, size=float(v))

    def _ask_sel_rot(self, sel):
        v, ok = QtWidgets.QInputDialog.getDouble(self, _t("글자 각도"), _t("각도 (도, 반시계 방향 +):"),
                                                 float(self.sel_style(sel).get("rot", 0)), -180.0, 180.0, 0)
        if ok:
            self.apply_style(sel, rot=float(v))

    # ---- inspector cards for the new selections
    def _props_cells(self, sel):
        ti, ls = sel["ti"], sel["lanes"]
        f = self._p_box(_t("이름 층 {0} · 칸 {1}개").format(ti + 1, len(ls)))
        e = QtWidgets.QLineEdit(self.sel_text(sel) or "")
        e.setPlaceholderText(_t("여러 값") if len(ls) > 1 else "")
        e.setToolTip(_t("'|' = 줄바꿈. 고른 칸 모두에 들어갑니다"))
        e.editingFinished.connect(lambda: e.text() != (self.sel_text(sel) or "") and self.on_text_committed(sel, e.text()))
        f.addRow(_t("내용"), e)
        self._props_style(f, sel)
        hb = QtWidgets.QHBoxLayout()
        b = QtWidgets.QPushButton(_t("그룹 막대로 묶기"))
        b.clicked.connect(lambda: self.make_group(ti, ls))
        hb.addWidget(b)
        b = QtWidgets.QPushButton(_t("위에 이름 층 추가"))
        b.clicked.connect(lambda: self.add_tier_at(ti))
        hb.addWidget(b)
        f.addRow(hb)
        self._props_tier_card(ti)

    def _props_style(self, f, sel):
        st = self.sel_style(sel)
        sp = _spin(3.0, 72.0, float(st.get("size", 8.0)), 0.5, 1, " pt")
        sp.valueChanged.connect(lambda v: self.apply_style(sel, size=float(v)))
        f.addRow(_t("글자 크기"), sp)
        hb = QtWidgets.QHBoxLayout()
        for key, label in (("bold", _t("굵게")), ("italic", _t("기울임"))):
            c = _controls_wrap(label)
            c.setChecked(bool(st.get(key)))
            c.toggled.connect(lambda on, key=key: self.apply_style(sel, **{key: on}))
            hb.addWidget(c)
        hb.addStretch(1)
        f.addRow(hb)

    def _props_texts(self, sel):
        f = self._p_box(_t("글자 {0}개").format(len(sel['keys'])))
        theme_lab = QtWidgets.QLabel(_t("여러 개를 골랐습니다. 공통 속성만 바꿉니다."))
        theme_lab.setWordWrap(True)
        theme.hint(theme_lab)
        f.addRow(theme_lab)
        self._props_style(f, sel)

    def _props_tier_card(self, ti, content: bool = False):
        t = self.s["tiers"][ti]
        kind = _t("이름 층") if t["kind"] == "lanes" else _t("그룹 막대 층")
        if content:  # 1.4.9: 내용 — the tier's title and every name in it, edited here
            c = self._p_box(_t("내용 · {0} {1}").format(kind, ti + 1))
            self._p_line(c, _t("조건 이름 (제목)"), t.get("condition", ""), lambda v: t.__setitem__("condition", v))
            if t["kind"] == "lanes":
                for li in range(len(self.s["lanes"])):
                    acc = self._text_access(f"lane:{ti}:{li}")
                    if acc:
                        self._p_line(c, f"L{li + 1}", acc[0](), acc[1])
            else:
                for gi, g in enumerate(t.get("groups", [])):
                    self._p_line(c, f"L{int(g['first']) + 1}–L{int(g['last']) + 1}", g.get("text", ""),
                                 lambda v, g=g: g.__setitem__("text", v))
                if not t.get("groups"):
                    lab = QtWidgets.QLabel(_t("빈 층입니다. 캔버스에서 그룹 막대를 끌어다 놓으세요."))
                    lab.setWordWrap(True)
                    c.addRow(lab)
        f = self._p_box(f"{kind} {ti + 1}" + (_t(" (레인 이름)") if t.get("auto") else ""))
        if not content:
            self._p_line(f, _t("조건 이름"), t.get("condition", ""), lambda v: t.__setitem__("condition", v))
        self._p_combo(f, _t("조건 위치"), [(_t("왼쪽"), "left"), (_t("오른쪽"), "right")], t.get("cond_side", "left"),
                      lambda v: t.__setitem__("cond_side", v))
        self._p_combo(f, _t("회전 (층 전체)"), [(f"{r}°", r) for r in self.ROTATIONS], int(t.get("rotation", 0)),
                      lambda v: t.__setitem__("rotation", v))
        self._p_check(f, _t("기울임 (층 전체)"), t.get("italic"), lambda on: t.__setitem__("italic", on))
        if t["kind"] == "lanes":
            cb = QtWidgets.QComboBox()
            cb.addItem(_t("채우기…"), None)
            for pat, label in figure.TIER_FILLS:
                cb.addItem(label, pat)
            cb.activated.connect(lambda i: cb.itemData(i) and self.fill_tier(ti, cb.itemData(i)))
            f.addRow(_t("이 층 채우기"), cb)
        else:
            self._p_check(f, _t("막대 표시"), t.get("bar", True), lambda on: t.__setitem__("bar", on))
        hb = QtWidgets.QHBoxLayout()
        for label, fn, ok in ((_t("복제"), lambda: self.duplicate_tier(ti), True),
                              (_t("그림에서 빼기") if t.get("auto") else _t("삭제"), lambda: self.delete_tier_at(ti), True)):
            b = QtWidgets.QPushButton(label)
            b.setEnabled(ok)
            b.clicked.connect(fn)
            hb.addWidget(b)
        f.addRow(hb)

    # ------------------------------------------------------------ per-text edits in the preview
    def _text_info(self, key):
        return next((t for t in self.preview.layout_.get("texts", []) if t["key"] == key), None)

    def _override(self, key, clear=False, **kw):
        ov = self.s["overrides"]
        if clear:
            ov.pop(key, None)
        else:
            o = ov.setdefault(key, {})
            for k, v in kw.items():
                if v is None:
                    o.pop(k, None)
                else:
                    o[k] = v
            if not o:
                ov.pop(key, None)
        self.render()

    def _ask_text_size(self, key, size):
        v, ok = QtWidgets.QInputDialog.getDouble(self, _t("글자 크기"), _t("이 글자의 크기 (pt):"), size, 3.0, 72.0, 1)
        if ok:
            self._override(key, size=float(v))

    def _ask_text_rot(self, key, o):
        v, ok = QtWidgets.QInputDialog.getDouble(self, _t("글자 각도"), _t("각도 (도, 반시계 방향 +):"), float(o.get("rot") or 0), -180.0, 180.0, 0)
        if ok:
            self._override(key, rot=float(v) if v else None)

    def _ask_cat_size(self, cat):
        v, ok = QtWidgets.QInputDialog.getDouble(self, _t("글자 크기"), _t("{0} 크기 (pt):").format(figure.FONT_CATEGORIES.get(cat, (cat,))[0]),
                                                 float(self.s["fonts"].get(cat, 8.0)), 3.0, 72.0, 1)
        if ok:
            self.s["fonts"][cat] = float(v)
            self.load_from_settings()

    def on_text_moved(self, key, dx, dy):
        o = self.s["overrides"].get(key, {})
        self._override(key, dx=float(o.get("dx", 0.0)) + dx, dy=float(o.get("dy", 0.0)) + dy)

    def on_strip_moved(self, dx):
        # dragging the strip left (dx < 0) opens a gap between the ladder and the blot
        self.s["strip_gap_in"] = max(0.0, float(self.s.get("strip_gap_in", 0.0)) - dx)
        self.render()

    def on_files_dropped(self, paths):
        def go():
            self.main.open_paths(paths)
            self.main.open_figure_window()
        QtCore.QTimer.singleShot(0, go)  # after the drop has finished (dialogs may open)

    # ladder / kDa
    def _update_marker_label(self):
        p = self.s.get("marker_path")
        if self.doc.marker is not None and p:
            self.marker_label.setText(os.path.basename(p))
        else:
            self.marker_label.setText(_t("없음 (kDa 눈금은 마커 없이도 입력 가능)"))

    def open_marker(self):
        start = os.path.dirname(self.doc.image_path or "")
        p, _ = QtWidgets.QFileDialog.getOpenFileName(self, _t("마커(ladder) 이미지 열기"), start,
                                                     "Images (*.tif *.tiff *.png *.jpg);;All files (*)")
        if p:
            self._load_marker(p)

    def _load_marker(self, p, quiet=False):
        if self.doc is None or not self.main.set_marker(self.doc, p, quiet=quiet):
            return
        if not quiet:
            self.right.setCurrentIndex(1)
            self.load_from_settings()
        self._update_marker_label()

    def set_strip_region(self, x0, x1, dy=None):
        """Marker strip region chosen with the mouse (here or in the main view)."""
        self.s["strip_x0"], self.s["strip_x1"] = int(x0), int(x1)
        if dy is not None:
            self.s["strip_dy"] = int(dy)
        self.s["show_strip"] = True
        self.load_from_settings()
        self.main.refresh_marker_view()
        self.status(_t("마커 띠 영역: x {0}~{1} px, 세로 보정 {2} px").format(x0, x1, self.s.get('strip_dy', 0)))

    def auto_strip(self):
        if self.doc is None or self.doc.marker is None:
            self.status(_t("먼저 마커 이미지를 불러오세요"))
            return
        x0, x1 = figure.guess_ladder_x(self.doc.marker, self.fig_analysis())
        self.set_strip_region(x0, x1, 0)

    def fill_kda(self):
        t = self.kda_table
        t.blockSignals(True)
        self.s["kda"].sort(key=lambda k: k["y"])
        t.setRowCount(len(self.s["kda"]))
        for i, k in enumerate(self.s["kda"]):
            t.setItem(i, 0, QtWidgets.QTableWidgetItem("" if k.get("kda") in (None, "") else f"{float(k['kda']):g}"))
            t.setItem(i, 1, QtWidgets.QTableWidgetItem(f"{float(k['y']):.0f}"))
        t.blockSignals(False)

    def on_kda_item(self, item):
        k = self.s["kda"][item.row()]
        try:
            v = float(item.text()) if item.text().strip() or item.column() == 1 else None
        except ValueError:
            self.fill_kda()
            return
        k["kda" if item.column() == 0 else "y"] = v
        self.fill_kda()
        self.refresh_reference()
        self.schedule()

    def add_kda_at(self, y: float):
        H = self.doc.raw.shape[0]
        if not 0 <= y < H:
            return
        unit = self.s.get("unit", "kDa")
        v, ok = QtWidgets.QInputDialog.getDouble(self, _t("크기 입력"), _t("y = {0:.0f} px 의 ladder 밴드 크기 ({1}):").format(y, unit), 100.0, 0.1, 100000.0, 1)
        if not ok:
            return
        self.s["kda"].append({"kda": v, "y": float(round(y))})
        self.s["show_kda"] = True
        self.w_kda.setChecked(True)
        self.fill_kda()
        self.refresh_reference()
        self.schedule()

    def add_kda_row(self):
        v, ok = QtWidgets.QInputDialog.getDouble(self, _t("눈금 추가"), _t("ladder 밴드 크기 ({0}):").format(self.s.get('unit', 'kDa')), 100.0, 0.1, 100000.0, 1)
        if not ok:
            return
        y, ok = QtWidgets.QInputDialog.getInt(self, _t("kDa 추가"), _t("그 밴드의 y 위치 (블롯 픽셀):"), 0, 0, self.doc.raw.shape[0] - 1)
        if not ok:
            return
        self.s["kda"].append({"kda": v, "y": float(y)})
        self.w_kda.setChecked(True)
        self.fill_kda()
        self.refresh_reference()
        self.schedule()

    def fill_preset(self):
        values = core.LADDER_PRESETS.get(self.w_preset.currentText(), [])
        marks = sorted(self.s["kda"], key=lambda k: k["y"])
        if not marks:
            QtWidgets.QMessageBox.information(self, _t("ladder 값"), _t("먼저 ladder 밴드 위치(눈금)가 있어야 합니다. DNA gel 모드에서는 검출된 ladder 밴드가 자동으로 들어옵니다."))
            return
        for k, v in zip(marks, values):
            k["kda"] = float(v)
        self.s["unit"] = "bp" if "DNA" in self.w_preset.currentText() else self.s.get("unit", "kDa")
        self.s["show_kda"] = True
        n = min(len(marks), len(values))
        self.status(_t("{0}: 위에서부터 {1}개 눈금에 크기를 넣었습니다").format(self.w_preset.currentText(), n)
                    + ("" if len(marks) == len(values) else _t(" (눈금 {0}개, ladder {1}개 — 확인하세요)").format(len(marks), len(values))))
        self.load_from_settings()

    def delete_kda(self):
        for r in sorted({i.row() for i in self.kda_table.selectedIndexes()}, reverse=True):
            del self.s["kda"][r]
        self.fill_kda()
        self.refresh_reference()
        self.schedule()

    # ------------------------------------------------------------ properties of the selected object
    def _build_props(self):
        w = QtWidgets.QWidget()
        w.setObjectName("hig_page")
        self.props_layout = QtWidgets.QVBoxLayout(w)
        self.props_layout.setContentsMargins(0, 0, 4, 12)
        scroll = self._scrolled(w)
        w.setAutoFillBackground(False)  # the inspector box shows through (no sheet over it)
        self.selection: Optional[dict] = None
        self.show_props(None)
        return scroll

    def _clear_props(self):
        while self.props_layout.count():
            it = self.props_layout.takeAt(0)
            if it.widget():
                it.widget().hide()
                it.widget().deleteLater()

    def _p_box(self, title):
        g = QtWidgets.QGroupBox(title)
        f = QtWidgets.QFormLayout(g)
        self.props_layout.addWidget(g)
        return f

    def _p_changed(self, sync=True):
        """A property changed: update the left-hand tables and redraw."""
        if sync:
            self.load_from_settings()
            if (self.selection or {}).get("kind") == "strip":
                self.main.refresh_marker_view()
        else:
            self.schedule()

    def _p_line(self, f, label, value, on_set):
        e = QtWidgets.QLineEdit(str(value))
        e.setToolTip(_t("'|' = 줄바꿈"))
        e.editingFinished.connect(lambda: (on_set(e.text()), self._p_changed()))
        f.addRow(label, e)
        return e

    def _p_num(self, f, label, value, lo, hi, step, dec, suffix, on_set, sync=True):
        sp = _spin(lo, hi, value, step, dec, suffix)
        sp.valueChanged.connect(lambda v: (on_set(v), self._p_changed(sync)))
        f.addRow(label, sp)
        return sp

    @staticmethod
    def _p_hint(text):
        lab = QtWidgets.QLabel(text)
        lab.setWordWrap(True)
        theme.hint(lab)
        return lab

    def _p_check(self, f, label, value, on_set, sync=True):
        c = _controls_wrap(label)
        c.setChecked(bool(value))
        c.toggled.connect(lambda on: (on_set(on), self._p_changed(sync)))
        f.addRow(c)
        return c

    BRIGHTNESS = (("raw", "원본 그대로"), ("auto", "자동 대비"))

    def set_brightness(self, did, mode):
        """1.5.7: 원본 그대로 / 자동 대비 of one blot (all its panels)."""
        b = self.s.setdefault("brightness", {})
        if mode == "raw":
            b.pop(did, None)
        else:
            b[did] = mode
        self.render()
        if self.selection:
            QtCore.QTimer.singleShot(0, lambda sel=dict(self.selection): self.show_props(sel))

    def _p_brightness(self, f, did):
        cb = QtWidgets.QComboBox()
        for key, text in self.BRIGHTNESS:
            cb.addItem(_t(text), key)
        cb.setCurrentIndex(max(0, cb.findData(figure.brightness_of(self.s, did))))
        cb.setToolTip(_t("원본 그대로: 이 블롯 이미지의 가장 약한 픽셀 = 흰색, 가장 강한 픽셀 = 검정, 그 사이는 직선.\n"
                         "자동 대비: 패널마다 0.5–99.8 % 구간을 늘려 흐린 밴드를 진하게 보여 줍니다.\n미리보기에서 블롯을 우클릭해도 바꿀 수 있습니다."))
        cb.currentIndexChanged.connect(lambda _=None: self.set_brightness(did, cb.currentData()))
        f.addRow(_t("밝기·대비"), cb)
        return cb

    def _p_combo(self, f, label, items, value, on_set, sync=True):
        cb = QtWidgets.QComboBox()
        for text, data in items:
            cb.addItem(text, data)
        cb.setCurrentIndex(max(0, cb.findData(value)))
        cb.currentIndexChanged.connect(lambda _=None: (on_set(cb.currentData()), self._p_changed(sync)))
        f.addRow(label, cb)
        return cb

    def on_object_selected(self, sel):
        self.selection = sel
        self.show_props(sel)
        self.props_tabs.setCurrentIndex(0 if sel else 1)  # 1.5.7: nothing selected = 그림 전체
        cur = next((i for i, o in enumerate(getattr(self, "_objects", [])) if self._list_sel(o[2]) == sel), -1)
        if hasattr(self, "obj_list"):
            self.obj_list.blockSignals(True)
            if cur >= 0:
                self.obj_list.setCurrentRow(cur)
            else:
                self.obj_list.clearSelection()
            self.obj_list.blockSignals(False)

    def show_props(self, sel):
        self._clear_props()
        if hasattr(self, "props_tabs"):
            self.props_tabs.setCurrentIndex(0 if sel else 1)  # 1.5.7: nothing selected = 그림 전체
        if not sel or self.doc is None:
            hint = QtWidgets.QLabel(_t("미리보기에서 글자, 단백질 패널, 마커 띠를 클릭하면 여기에서 그 대상을 고칠 수 있습니다.\n\n왼쪽 '그림 안의 것'에서 골라도 됩니다. 글자 크기·대비 같은 전체 설정은 '그림 전체'에 있습니다."))
            hint.setWordWrap(True)
            theme.hint(hint)
            self.props_layout.addWidget(hint)
            self.props_layout.addStretch(1)
            return
        s = self.s
        kind = sel["kind"]
        if kind == "cells":
            if len(sel["lanes"]) == 1:
                self._props_text(f"lane:{sel['ti']}:{sel['lanes'][0]}")
                self._props_tier_card(sel["ti"])
            else:
                self._props_cells(sel)
        elif kind == "tier":
            if 0 <= sel["ti"] < len(s["tiers"]):
                self._props_tier_card(sel["ti"], content=True)
        elif kind == "texts":
            self._props_texts(sel)
        elif kind == "text":
            key = sel["key"]
            self._props_text(key)
            head, *rest = key.split(":")
            if head in ("lane", "group", "cond"):
                self._props_tier(int(rest[0]), int(rest[1]) if head == "group" else None)
                self._props_tier_card(int(rest[0]))
            elif head == "protein":
                self._props_panel(key.split(":", 1)[1])
            elif head == "kda":
                self._props_kda(int(rest[0]))
            elif head in ("numlabel", "num"):
                self._props_number(int(rest[0]))
        elif kind == "panel":
            self._props_panel(sel["row"])
        elif kind == "blot":
            self._props_blot()
        elif kind == "strip":
            self._props_strip()
        b = QtWidgets.QPushButton(_t("선택 해제"))
        b.clicked.connect(lambda: (self.preview.select(None), self.on_object_selected(None)))
        self.props_layout.addWidget(b, 0, Qt.AlignLeft)
        self.props_layout.addStretch(1)
        theme.unify(self.props_layout.parentWidget())  # cards like every inspector
        fit_inspector(self.props_layout.parentWidget())
        _ = s

    # text content of a key: (getter, setter) or None for computed texts (numbers)
    def _text_access(self, key):
        s = self.s
        head, *rest = key.split(":")
        if head == "lane":
            ti, li = int(rest[0]), int(rest[1])
            t = s["tiers"][ti]
            if t.get("auto"):
                return (lambda: s["lanes"][li]["text"], lambda v: s["lanes"][li].__setitem__("text", v))
            return (lambda: t["texts"][li], lambda v: t["texts"].__setitem__(li, v))
        if head == "group":
            g = s["tiers"][int(rest[0])]["groups"][int(rest[1])]
            return (lambda: g["text"], lambda v: g.__setitem__("text", v))
        if head == "cond":
            t = s["tiers"][int(rest[0])]
            return (lambda: t.get("condition", ""), lambda v: t.__setitem__("condition", v))
        if head == "protein" and key.split(":", 1)[1] == figure.GEL_ROW:
            return (lambda: s.get("gel_label", ""), lambda v: s.__setitem__("gel_label", v))
        if head == "protein":
            row = key.split(":", 1)[1]
            p = next((p for p in s["panels"] if p["row"] == row), None)
            if p is not None:
                return (lambda: p["label"], lambda v: p.__setitem__("label", v))
        if head == "numlabel":
            n = s["numbers"][int(rest[0])]
            return (lambda: n.get("label", ""), lambda v: (n.__setitem__("label", v), n.__setitem__("_default_label", None)))
        return None

    def _props_text(self, key):
        info = self._text_info(key) or {"cat": "lane", "text": ""}
        cat = info["cat"]
        o = self.s["overrides"].get(key, {})
        f = self._p_box(_t("글자: {0}").format(info['text'][:30]))
        acc = self._text_access(key)
        if acc:
            get, put = acc
            self._p_line(f, _t("내용"), get(), put)
        elif key.startswith("num"):
            lab = QtWidgets.QLabel(_t("(정량값에서 계산된 숫자 — 아래 '정량 숫자 줄'에서 형식을 바꿉니다)"))
            lab.setWordWrap(True)
            f.addRow(lab)

        def ov(**kw):
            d = self.s["overrides"].setdefault(key, {})
            for k_, v in kw.items():
                if v is None:
                    d.pop(k_, None)
                else:
                    d[k_] = v
            if not d:
                self.s["overrides"].pop(key, None)

        base = float(self.s["fonts"].get(cat, 8.0))
        self._p_num(f, _t("글자 크기"), float(o.get("size") or base), 3.0, 72.0, 0.5, 1, " pt",
                    lambda v: ov(size=None if abs(v - base) < 1e-6 else float(v)), sync=False)
        self._p_num(f, _t("각도"), float(o.get("rot") or 0), -180.0, 180.0, 5.0, 0, "°",
                    lambda v: ov(rot=float(v) if v else None), sync=False)
        bold_default = cat == "protein" and self.s.get("label_bold", True)
        self._p_check(f, _t("굵게"), o.get("bold", bold_default), lambda on: ov(bold=on), sync=False)
        italic_default = False
        if key.split(":")[0] in ("lane", "group"):
            italic_default = bool(self.s["tiers"][int(key.split(":")[1])].get("italic"))
        self._p_check(f, _t("기울임"), o.get("italic", italic_default), lambda on: ov(italic=on), sync=False)
        self._p_num(f, _t("가로 이동"), float(o.get("dx", 0.0)) * 25.4, -100.0, 100.0, 0.5, 1, " mm",
                    lambda v: ov(dx=float(v) / 25.4 if v else None), sync=False)
        self._p_num(f, _t("세로 이동"), float(o.get("dy", 0.0)) * 25.4, -100.0, 100.0, 0.5, 1, " mm",
                    lambda v: ov(dy=float(v) / 25.4 if v else None), sync=False)
        b = QtWidgets.QPushButton(_t("이 글자 조절 모두 초기화"))
        b.clicked.connect(lambda: (self.s["overrides"].pop(key, None), self.render(), self.show_props(self.selection)))
        f.addRow(b)

    def _props_tier(self, ti, gi=None):
        """The selected group's lanes (the tier itself: _props_tier_card)."""
        t = self.s["tiers"][ti]
        if t["kind"] == "groups" and gi is not None and gi < len(t["groups"]):
            g = t["groups"][gi]
            f = self._p_box(_t("그룹 범위 (막대 끝 네모를 끌어도 됩니다)"))
            lanes = [(f"{i + 1}: {l.get('text', '').replace('|', ' ')}", i) for i, l in enumerate(self.s["lanes"])]
            self._p_combo(f, _t("시작 레인"), lanes, int(g["first"]), lambda v: g.__setitem__("first", min(v, g["last"])))
            self._p_combo(f, _t("끝 레인"), lanes, int(g["last"]), lambda v: g.__setitem__("last", max(v, g["first"])))

    def _props_panel(self, row):
        if row == figure.GEL_ROW:
            f = self._p_box(_t("겔 전체 패널"))
            s = self.s
            self._p_line(f, _t("왼쪽 라벨"), s.get("gel_label", ""), lambda v: s.__setitem__("gel_label", v))
            crop = s.get("gel_box") or figure.default_gel_crop(self.fig_analysis(), self.doc.raw.shape)
            s["gel_box"] = list(crop)
            for i, lab in enumerate((_t("왼쪽 x"), _t("위 y"), _t("오른쪽 x"), _t("아래 y"))):
                self._p_num(f, lab, int(crop[i]), 0, 100000, 1, None, " px", lambda v, i=i: s["gel_box"].__setitem__(i, int(v)))
            return
        p = next((p for p in self.s["panels"] if p["row"] == row), None)
        if p is None:
            return
        if p.get("doc"):
            self._props_foreign(p)
            return
        f = self._p_box(_t("단백질 패널: {0}").format(row))
        self._p_line(f, _t("라벨"), p["label"], lambda v: p.__setitem__("label", v))
        self._p_check(f, _t("그림에 표시"), p.get("show", True), lambda on: p.__setitem__("show", on))
        self._p_num(f, _t("위 여백"), int(p.get("pad_top", 0)), -500, 2000, 1, None, " px", lambda v: p.__setitem__("pad_top", int(v)))
        self._p_num(f, _t("아래 여백"), int(p.get("pad_bottom", 0)), -500, 2000, 1, None, " px",
                    lambda v: p.__setitem__("pad_bottom", int(v)))
        lab = QtWidgets.QLabel(_t("패널 너비(좌우 여백)는 모든 패널이 함께 씁니다: 패널을 클릭한 뒤 왼쪽·오른쪽 가장자리 네모를 끌어도 됩니다."))
        lab.setWordWrap(True)
        theme.hint(lab)
        f.addRow(lab)

    def _props_blot(self):
        """The blot of this image (1.5.7: its own settings only): 너비 · 좌우 여백 · 잘라낼 영역 /
        밝기·대비 · 테두리 / 단백질 이름 위치. Figure-wide things (fonts, sizes, gaps) are under 그림 전체."""
        s = self.s
        src = self.sources()
        tag = src.get("__own__", {}).get("tag", "")
        f = self._p_box(_t("블롯 · {0}").format(tag))
        self._p_num(f, _t("너비"), round(float(s["width_in"]) * 25.4, 1), 10, 400, 1, 1, " mm",
                    lambda v: s.__setitem__("width_in", float(v) / 25.4))
        for key, label in (("margin_left_px", _t("왼쪽 여백")), ("margin_right_px", _t("오른쪽 여백"))):
            v = int(s["margin_px"] if s.get(key) is None else s[key])
            sp = self._p_num(f, label, v, -500, 2000, 1, None, " px", lambda v, key=key: s.__setitem__(key, int(v)))
            if sp is not None:
                sp.setToolTip(_t("바깥쪽 레인 박스 밖으로 더 보여줄 블롯 픽셀 (음수 = 안쪽으로 자름). 모든 패널에 같이 적용"))
        b = QtWidgets.QPushButton(_t("초기화"))

        def reset_crop():
            s["margin_left_px"] = s["margin_right_px"] = None
            s["gel_box"] = None
            a = self.fig_analysis()
            for p in s["panels"]:
                if not p.get("doc"):
                    ri = next((i for i, r in enumerate(a.rows) if r.name == p["row"]), None)
                    if ri is not None:
                        p["pad_top"] = p["pad_bottom"] = int(round(0.6 * a.rows[ri].height))
            self._p_changed()
        b.clicked.connect(reset_crop)
        lab = QtWidgets.QLabel(_t("잘라낼 영역"))
        lab.setToolTip(_t("미리보기에서 더블클릭 후 패널 가장자리를 끌어 정합니다"))
        f.addRow(lab, b)
        f = self._p_box("")
        self._p_brightness(f, "__own__")
        if figure.brightness_of(s) == "auto":
            self._p_check(f, _t("패널마다 따로 대비 맞춤"), s.get("per_panel", True), lambda on: s.__setitem__("per_panel", on))
            self._p_num(f, _t("감마"), float(s["gamma"]), 0.2, 4.0, 0.05, 2, "", lambda v: s.__setitem__("gamma", float(v)))
        self._p_check(f, _t("테두리 선"), float(s.get("frame_lw", 0.8)) > 0,
                      lambda on: s.__setitem__("frame_lw", (s.get("_frame_lw_on") or 0.8) if on else
                                               (s.__setitem__("_frame_lw_on", s.get("frame_lw") or 0.8) or 0.0)))
        if float(s.get("frame_lw", 0.8)) > 0:
            self._p_num(f, _t("테두리 두께"), float(s.get("frame_lw", 0.8)), 0.1, 5.0, 0.1, 2, " pt",
                        lambda v: s.__setitem__("frame_lw", float(v)))
        f = self._p_box("")
        self._p_combo(f, _t("단백질 이름"), [(_t("왼쪽"), "left"), (_t("오른쪽"), "right")], s.get("protein_side", "left"),
                      lambda v: s.__setitem__("protein_side", v))
        if any(p.get("doc") for p in s["panels"]):
            self._props_multi()

    def _props_multi(self):
        """여러 블롯 card: lane matching, reference image, source tags, gap between images."""
        s = self.s
        src = self.sources()
        f = self._p_box(_t("여러 블롯 · 그림 전체"))
        self._p_combo(f, _t("숫자 줄 레인 맞추기"), [(_t("레인 이름"), "name"), (_t("순서대로"), "order")], s.get("lane_match", "name"),
                      lambda v: s.__setitem__("lane_match", v))
        ref = QtWidgets.QLabel(src.get("__own__", {}).get("tag", ""))
        ref.setToolTip(_t("레인 이름 줄 · 그룹 막대 · 조건 글자 · kDa 눈금은 기준 이미지 것을 씁니다.\n기준을 바꾸려면 메인 창에서 그 이미지를 고른 뒤 Figure를 여세요."))
        f.addRow(_t("기준 이미지"), ref)
        self._p_check(f, _t("출처 표시 (I1, I2…)"), s.get("show_src", True), lambda on: s.__setitem__("show_src", on))
        self._p_num(f, _t("이미지 사이 간격"), float(s.get("image_gap_pt", 6.0)), 0, 40, 1, 0, " pt",
                    lambda v: s.__setitem__("image_gap_pt", float(v)))

    def _props_foreign(self, p):
        """A panel from another image (Board B): 출처 이미지 · 단백질 줄 · 레인 / 밝기 · 감마 · 높이 / order."""
        s = self.s
        m = self.main
        src = self.sources()
        sd = src.get(p["doc"])
        f = self._p_box(_t("{0}  ·  {1}").format(p.get('label'), sd['tag'] if sd else _t("(닫힌 이미지)")))
        others = [(f"{m.doc_key(k)} · {d.name}", self.doc_id(d)) for k, d in enumerate(m.docs)
                  if d.raw is not None and d is not self.doc and self.fig_analysis(d).bands]

        def set_doc(did):
            d = src[did]["doc"]
            p["doc"] = did
            if p.get("src_row") not in [r.name for r in self.fig_analysis(d).rows] and self.fig_analysis(d).rows:
                p["src_row"] = self.fig_analysis(d).rows[0].name
                p["label"] = f"IB: {p['src_row']}"
            p.pop("lane_map", None)
            QtCore.QTimer.singleShot(0, lambda: self.on_object_selected({"kind": "panel", "row": p["row"]}))
        self._p_combo(f, _t("출처 이미지"), [(t.split(" · ")[0], did) for t, did in others], p["doc"], set_doc).setToolTip(
            "\n".join(t for t, _ in others))
        if sd is not None:
            rows = [(r.name, r.name) for r in sd["analysis"].rows]

            def set_row(name):
                p["src_row"] = name
                if p.get("label", "").startswith("IB: "):
                    p["label"] = f"IB: {name}"
            self._p_combo(f, _t("단백질 줄"), rows, p.get("src_row"), set_row)
            lab = QtWidgets.QLabel(_t("자르거나 늘리지 않고 첫·끝 레인 위치만 맞춤"))
            lab.setWordWrap(True)
            lab.setStyleSheet("color: #6b7280;")
            f.addRow(_t("레인"), lab)
        self._p_line(f, _t("라벨"), p.get("label", ""), lambda v: p.__setitem__("label", v))
        f = self._p_box("")
        self._p_brightness(f, p["doc"])
        if figure.brightness_of(s, p["doc"]) == "auto":
            self._p_check(f, _t("밝기 범위 자동 (이 이미지만)"), p.get("auto_range", True), lambda on: p.__setitem__("auto_range", on))
            self._p_num(f, _t("감마"), float(p.get("gamma", s["gamma"])), 0.2, 4.0, 0.05, 2, "",
                        lambda v: p.__setitem__("gamma", float(v)))
        self._p_num(f, _t("패널 높이"), float(p.get("height_k", 1.0)), 0.3, 4.0, 0.1, 1, " ×",
                    lambda v: p.__setitem__("height_k", float(v)))
        self._p_num(f, _t("위 여백"), int(p.get("pad_top", 0)), -500, 2000, 1, None, " px", lambda v: p.__setitem__("pad_top", int(v)))
        self._p_num(f, _t("아래 여백"), int(p.get("pad_bottom", 0)), -500, 2000, 1, None, " px",
                    lambda v: p.__setitem__("pad_bottom", int(v)))
        hb = QtWidgets.QHBoxLayout()
        hb.setSpacing(6)
        for text, d_ in (("↑", -1), ("↓", 1)):
            b = QtWidgets.QPushButton(text)
            b.setToolTip(_t("위로") if d_ < 0 else _t("아래로"))
            b.setFixedWidth(40)
            b.clicked.connect(lambda _=False, d_=d_: self.move_panel(p, d_))
            hb.addWidget(b)
        hb.addStretch(1)
        rm = QtWidgets.QPushButton(_t("빼기"))
        rm.setStyleSheet(f"color: {theme.color('red').name()};")
        rm.clicked.connect(lambda: self.remove_panel(p))
        hb.addWidget(rm)
        f.addRow(_t("순서"), hb)
        self._props_multi()

    def move_panel(self, p, d):
        ps = self.s["panels"]
        i = ps.index(p)
        j = max(0, min(len(ps) - 1, i + d))
        ps[i], ps[j] = ps[j], ps[i]
        self.load_from_settings()

    def remove_panel(self, p):
        self.s["panels"] = [q for q in self.s["panels"] if q is not p]
        self.preview.select({"kind": "blot"})
        self.load_from_settings()

    def _props_strip(self):
        s = self.s
        f = self._p_box(_t("마커 띠"))
        W = self.doc.raw.shape[1] if self.doc is not None and self.doc.raw is not None else 10000
        _ = W
        self._p_num(f, _t("세로 보정"), int(s.get("strip_dy", 0)), -5000, 5000, 1, None, " px", lambda v: s.__setitem__("strip_dy", int(v)))
        self._p_num(f, _t("블롯과의 간격"), float(s.get("strip_gap_in", 0.0)) * 25.4, 0.0, 50.0, 0.5, 1, " mm",
                    lambda v: s.__setitem__("strip_gap_in", float(v) / 25.4))
        self._p_check(f, _t("반전 (어두운 ladder / 흰 배경)"), s.get("marker_invert", True), lambda on: s.__setitem__("marker_invert", on))
        self._p_check(f, _t("그림에 표시"), s.get("show_strip"), lambda on: s.__setitem__("show_strip", on))
        f.addRow(self._p_hint(_t("마커 영역과 크기는 메인 창 '1 마커 정의'에서 정합니다.")))

    def _props_kda(self, i):
        kda = sorted((k for k in self.s["kda"] if k.get("kda") not in (None, "")), key=lambda k: k["y"])
        if i >= len(kda):
            return
        k = kda[i]
        unit = self.s.get("unit", "kDa")
        f = self._p_box(_t("크기 눈금 ({0})").format(unit))
        s = self.s
        now = s.get("kda_side", "left") if s.get("show_kda") else "hide"

        def set_side(v):
            s["show_kda"] = v != "hide"
            if v != "hide":
                s["kda_side"] = v
        self._p_combo(f, _t("눈금 위치 (전체)"), [(_t("왼쪽"), "left"), (_t("오른쪽"), "right"), (_t("숨김"), "hide")], now, set_side)
        f.addRow(self._p_hint(_t("눈금 값({0} {1})과 위치는 메인 창 '1 마커 정의'에서 정합니다.").format(k["kda"], unit)))

    def _props_number(self, ni):
        if ni >= len(self.s.get("numbers", [])):
            return
        n = self.s["numbers"][ni]
        f = self._p_box(_t("정량 숫자 줄"))
        self._p_combo(f, _t("값"), [(label, key) for key, label, _ in self.number_sources()], n.get("source"),
                      lambda v: n.__setitem__("source", v))
        self._p_combo(f, _t("위치"), [(label, key) for key, label in self.positions()], n.get("pos", "bottom"),
                      lambda v: n.__setitem__("pos", v))
        self._p_line(f, _t("왼쪽 라벨"), n.get("label", ""), lambda v: n.__setitem__("label", v))
        self._p_num(f, _t("소수점"), int(n.get("decimals", 2)), 0, 6, 1, None, "", lambda v: n.__setitem__("decimals", int(v)))
        lanes = [(_t("그대로"), None)] + [(f"{i + 1}: {l.get('text', '').replace('|', ' ')}", i) for i, l in enumerate(self.s["lanes"])]
        self._p_combo(f, _t("기준 레인 = 1"), lanes, n.get("rel_lane"), lambda v: n.__setitem__("rel_lane", v))

    # ------------------------------------------------------------ crop editing in the preview
    def on_crop_dragged(self, edge, row, d_in):
        """A panel edge was dragged by ``d_in`` inches in the preview."""
        scale = self.preview.layout_.get("scale") or 0
        if not scale:
            return
        d = int(round(d_in / scale))  # blot pixels
        if row.startswith(figure.GEL_ROW + ":"):  # Full blot of another image: its own crop
            sd = self.sources().get(row.split(":", 1)[1])
            if sd is None:
                return
            od = sd["doc"]
            if od.figure is None:
                od.figure = figure.default_settings()
            H, W = sd["signal"].shape
            x0, y0, x1, y1 = od.figure.get("gel_box") or figure.default_gel_crop(self.fig_analysis(od), (H, W))
            if edge == "top":
                y0 = min(max(0, y0 + d), y1 - 4)
            elif edge == "bottom":
                y1 = max(min(H, y1 + d), y0 + 4)
            elif edge == "left":
                x0 = min(max(0, x0 + d), x1 - 4)
            else:
                x1 = max(min(W, x1 + d), x0 + 4)
            od.figure["gel_box"] = [int(x0), int(y0), int(x1), int(y1)]
            self.render()
            return
        if self.s.get("layout") == "full":
            H, W = self.doc.raw.shape
            x0, y0, x1, y1 = self.s.get("gel_box") or figure.default_gel_crop(self.fig_analysis(), (H, W))
            if edge == "top":
                y0 = min(max(0, y0 + d), y1 - 4)
            elif edge == "bottom":
                y1 = max(min(H, y1 + d), y0 + 4)
            elif edge == "left":
                x0 = min(max(0, x0 + d), x1 - 4)
            else:
                x1 = max(min(W, x1 + d), x0 + 4)
            self.s["gel_box"] = [int(x0), int(y0), int(x1), int(y1)]
            self.load_from_settings()
            self.render()
            return
        if edge in ("top", "bottom"):
            p = next((p for p in self.s["panels"] if p["row"] == row), None)
            if p is None:
                return
            if edge == "top":
                p["pad_top"] = int(p.get("pad_top", 0)) - d
            else:
                p["pad_bottom"] = int(p.get("pad_bottom", 0)) + d
        else:
            key = "margin_left_px" if edge == "left" else "margin_right_px"
            cur = self.s.get(key)
            cur = int(self.s["margin_px"] if cur is None else cur)
            self.s[key] = cur - d if edge == "left" else cur + d
        self.load_from_settings()
        self.render()

    # ------------------------------------------------------------ numbers under the lanes
    def _build_numbers(self):
        g = self._group(_t("정량 숫자 넣기 (레인 아래 숫자 줄)"))
        l = QtWidgets.QVBoxLayout(g)
        info = QtWidgets.QLabel(_t("정량한 값을 골라 원하는 위치에 레인별 숫자로 넣습니다. '기준 레인=1'을 고르면 그 레인을 1.00으로 맞춥니다."))
        info.setWordWrap(True)
        theme.hint(info)
        l.addWidget(info)
        self.num_table = QtWidgets.QTableWidget(0, 5)
        self.num_table.setHorizontalHeaderLabels([_t("값"), _t("위치"), _t("왼쪽 라벨"), _t("소수점"), _t("기준 레인=1")])
        self.num_table.horizontalHeader().setSectionResizeMode(2, QtWidgets.QHeaderView.Stretch)
        self.num_table.verticalHeader().setVisible(False)
        self.num_table.setMaximumHeight(170)
        self.num_table.itemChanged.connect(self.on_number_item)
        l.addWidget(self.num_table)
        hb = QtWidgets.QHBoxLayout()
        b = QtWidgets.QPushButton(_t("숫자 줄 추가"))
        b.clicked.connect(self.add_number)
        hb.addWidget(b)
        b = QtWidgets.QPushButton(_t("선택 줄 삭제"))
        b.clicked.connect(self.delete_number)
        hb.addWidget(b)
        hb.addStretch(1)
        l.addLayout(hb)
        return g

    def number_sources(self):
        """[(key, label, values per lane)] of the current image's quantification."""
        d = self.doc
        out = []
        if d is None or not d.measurements:
            return out
        a = d.analysis
        for qid, name, v in self.main.quant_results(d):  # 1.6: the quantifications of the 정량 window
            if v.size > 1:
                v = core.group_values_on_lanes(a, d.basis, v) if d.basis else core.lanes_from_results(a, v)
                out.append((f"quant:{qid}:{name}", _t("정량 · {0}").format(name) + (f" [{d.basis}]" if d.basis else ""), v))
        res, _ = self.main.image_results(d)
        for name, v in res.items():
            if np.size(v) > 1:
                v = np.asarray(v, float)
                if d.basis:  # per group of a grouping set: under the lanes of each group's target boxes
                    v = core.group_values_on_lanes(a, d.basis, v)
                else:  # marker / excluded lanes are not in the results: keep every value under its own lane
                    v = core.lanes_from_results(a, v)
                out.append((f"res:{name}", name + (f" [{d.basis}]" if d.basis else ""), v))
        for ri, r in enumerate(a.rows):
            out.append((f"net:{r.name}", f"{r.name} (Net, raw)", core.row_vector(a, d.measurements, ri)))
        out += self.multi_sources()
        out += self.foreign_number_sources()
        return out

    def foreign_number_sources(self):
        """Results of the other images in the figure, moved onto this figure's lane columns."""
        out = []
        src = self.sources()
        seen = set()
        for p in self.s.get("panels", []):
            did = p.get("doc")
            if not did or did in seen or did not in src:
                continue
            seen.add(did)
            d = src[did]["doc"]
            if not d.measurements:
                continue
            lm = figure.panel_lane_map(self.fig_analysis(), self.s, p, self.fig_analysis(d),
                                       figure.lane_pairs(self.fig_analysis(), self.doc.uid, self.fig_analysis(d), did))
            res, _ = self.main.image_results(d)
            items = [(f"quant:{qid}:{name}", _t("정량 · {0}").format(name), v) for qid, name, v in self.main.quant_results(d)]
            items += [(f"res:{name}", name, v) for name, v in res.items()]
            for key, name, v in items:
                if np.size(v) <= 1:
                    continue
                v = np.asarray(v, float)
                v = core.group_values_on_lanes(d.analysis, d.basis, v) if d.basis else core.lanes_from_results(d.analysis, v)
                fig_v = np.array([v[j] if j is not None and j < v.size else np.nan for j in lm], float)
                out.append((f"src:{did}:{key}", f"{src[did]['tag']} · {name}", fig_v))
        return out

    def multi_sources(self):
        """Results of tab 5 (big groups, cross-image formulas) on this image's lanes.

        Lanes are matched by lane group name (or lane big group) as in tab 5.
        """
        m = self.main
        if self.doc not in m.docs or len(m.loaded_docs()) < 2:
            return []
        k = m.docs.index(self.doc)
        try:
            common, results, _, _ = m.compute_multi()
        except Exception:
            return []
        keys = m.image_lane_keys().get(k)
        if not keys or not common:
            return []
        out = []
        for name, r in results.items():
            mean = np.atleast_1d(np.asarray(r["mean"], float))
            if mean.size != len(common):
                continue
            vals = np.array([mean[common.index(key)] if key in common else np.nan for key in keys])
            label = _t("{0} (평균, n={1})").format(name, int(np.nanmax(r['n']))) if r.get("n") is not None and np.size(r["n"]) else name
            out.append((f"multi:{name}", _t("[여러 이미지] {0}").format(label), vals))
        return out

    def positions(self):
        out = [("bottom", _t("맨 아래")), ("top", _t("맨 위 (레인 이름 아래)"))]
        for p in self.s["panels"]:
            out += [(f"above:{p['row']}", _t("'{0}' 위").format(p['row'])), (f"below:{p['row']}", _t("'{0}' 아래").format(p['row']))]
        return out

    def fill_numbers(self):
        t = self.num_table
        t.blockSignals(True)
        nums = self.s.setdefault("numbers", [])
        t.setRowCount(len(nums))
        sources = self.number_sources()
        for i, n in enumerate(nums):
            cb = QtWidgets.QComboBox()
            for key, label, _ in sources:
                cb.addItem(label, key)
            if cb.findData(n.get("source")) < 0:
                cb.addItem(_t("(없음) {0}").format(n.get('source', '')), n.get("source"))
            cb.setCurrentIndex(cb.findData(n.get("source")))
            cb.currentIndexChanged.connect(lambda _=None, n=n, cb=cb: self._number_source(n, cb))
            t.setCellWidget(i, 0, cb)
            pc = QtWidgets.QComboBox()
            for key, label in self.positions():
                pc.addItem(label, key)
            pc.setCurrentIndex(max(0, pc.findData(n.get("pos", "bottom"))))
            pc.currentIndexChanged.connect(lambda _=None, n=n, pc=pc: self._number_set(n, "pos", pc.currentData()))
            t.setCellWidget(i, 1, pc)
            t.setItem(i, 2, QtWidgets.QTableWidgetItem(n.get("label", "")))
            sp = _spin(0, 6, int(n.get("decimals", 2)))
            sp.valueChanged.connect(lambda v, n=n: self._number_set(n, "decimals", int(v)))
            t.setCellWidget(i, 3, sp)
            rc = QtWidgets.QComboBox()
            rc.addItem(_t("그대로"), None)
            for li, lane in enumerate(self.s["lanes"]):
                rc.addItem(f"{li + 1}: {lane.get('text', '').replace('|', ' ')}", li)
            rc.setCurrentIndex(0 if n.get("rel_lane") is None else max(0, rc.findData(n.get("rel_lane"))))
            rc.currentIndexChanged.connect(lambda _=None, n=n, rc=rc: self._number_set(n, "rel_lane", rc.currentData()))
            t.setCellWidget(i, 4, rc)
        t.blockSignals(False)
        t.resizeColumnToContents(0)

    def _number_set(self, n, key, value):
        n[key] = value
        self.schedule()

    def _number_source(self, n, cb):
        old_default = n.get("_default_label")
        n["source"] = cb.currentData()
        label = cb.currentText().replace(" (Net, raw)", "").replace(_t("[여러 이미지] "), "").replace(_t("정량 · {0}").format(""), "")
        if not n.get("label") or n.get("label") == old_default:
            n["label"] = label
            n["_default_label"] = label
            self.fill_numbers()
        self.schedule()

    def on_number_item(self, item):
        if item.column() == 2:
            self.s["numbers"][item.row()]["label"] = item.text()
            self.schedule()

    def add_number(self):
        sources = self.number_sources()
        if not sources:
            QtWidgets.QMessageBox.information(self, _t("정량 숫자"), _t("먼저 정량값이 있어야 합니다 (밴드 박스와 단백질 그룹)."))
            return
        key, label, _ = sources[0]
        label = label.replace(" (Net, raw)", "").replace(_t("정량 · {0}").format(""), "")
        self.s["numbers"].append({"source": key, "label": label, "_default_label": label, "pos": "bottom",
                                  "decimals": 2, "rel_lane": None})
        self.fill_numbers()
        self.schedule()

    def delete_number(self):
        for r in sorted({i.row() for i in self.num_table.selectedIndexes()}, reverse=True):
            del self.s["numbers"][r]
        self.fill_numbers()
        self.schedule()

    def resolve_numbers(self):
        """Number rows with their texts for the renderer."""
        values = {key: v for key, _, v in self.number_sources()}
        out = []
        n_lanes = len(self.s["lanes"])
        for i, n in enumerate(self.s.get("numbers", [])):
            key = _number_key(n.get("source"), values)
            if key != n.get("source") and key in values:
                n["source"] = key  # an older row now points at the renamed value
            v = values.get(key)
            if v is None:
                continue
            v = np.concatenate([v, np.full(max(0, n_lanes - v.size), np.nan)])[:n_lanes]
            texts, suffix = figure.format_numbers(v, int(n.get("decimals", 2)), n.get("rel_lane"))
            out.append({"label": n.get("label", "") + suffix, "pos": n.get("pos", "bottom"), "texts": texts, "idx": i})
        return out

    # ------------------------------------------------------------ reference view
    def refresh_reference(self):
        if not self.ready():
            return
        sc = self.ref.scene()
        sc.clear()
        self.ref.cursor_line = None
        d = self.doc
        H, W = d.raw.shape
        gap = 20
        x_blot = 0
        if d.marker is not None:
            m = figure._stretch(d.marker, 1, 99.5, 1.0)
            if self.s.get("marker_invert", True):
                m = 1 - m
            mitem = sc.addPixmap(QtGui.QPixmap.fromImage(_gray_qimage(m)))
            x_blot = W + gap
            StripRegionItem(self.s["strip_x0"], self.s["strip_x1"], int(self.s.get("strip_dy", 0)), H, W,
                            lambda x0, x1, dy: self.set_strip_region(x0, x1, dy), parent=mitem)
            self.ref.marker_w = W
            t = sc.addSimpleText(_t("마커"))
            t.setFlag(QtWidgets.QGraphicsItem.ItemIgnoresTransformations)
            t.setPos(4, -30)
        blot = figure._stretch(self._display_source(), 0.5, 99.8, 0.6)
        item = sc.addPixmap(QtGui.QPixmap.fromImage(_gray_qimage(1 - blot)))
        item.setPos(x_blot, 0)
        t = sc.addSimpleText(_t("블롯"))
        t.setFlag(QtWidgets.QGraphicsItem.ItemIgnoresTransformations)
        t.setPos(x_blot + 4, -30)
        pen = QtGui.QPen(QtGui.QColor("#e65100"), 1.5, Qt.DashLine)
        pen.setCosmetic(True)
        panels, x0, x1 = figure.layout_panels(self.fig_analysis(d), self.s, (H, W))
        for p, _, y0, y1 in panels:
            sc.addRect(x_blot + x0, y0, x1 - x0, y1 - y0, pen)
        total_w = x_blot + W
        kpen = QtGui.QPen(QtGui.QColor("#c62828"), 1)
        kpen.setCosmetic(True)
        f = QtGui.QFont()
        f.setPointSize(10)
        for k in self.s["kda"]:
            sc.addLine(0, k["y"], total_w, k["y"], kpen)
            t = sc.addSimpleText(("?" if k.get("kda") in (None, "") else f"{float(k['kda']):g}") + f" {self.s.get('unit', 'kDa')}", f)
            t.setBrush(QtGui.QColor("#c62828"))
            t.setFlag(QtWidgets.QGraphicsItem.ItemIgnoresTransformations)
            t.setPos(total_w + 6, k["y"] - 8)
        cpen = QtGui.QPen(QtGui.QColor(0, 150, 0, 160), 1)
        cpen.setCosmetic(True)
        self.ref.cursor_line = sc.addLine(0, 0, total_w, 0, cpen)
        self.ref.width_px = total_w
        sc.setSceneRect(QtCore.QRectF(-10, -0.06 * H, total_w * 1.1 + 40, H * 1.1))

    def _display_source(self) -> np.ndarray:
        d = self.doc
        if self.s.get("use_corrected"):
            c = self.main.get_corrected(d)
            if c is not None:
                return c
        return d.signal

    # ------------------------------------------------------------ preview / export
    def ready(self) -> bool:
        d = self.doc
        return d is not None and d.raw is not None and bool(self.fig_analysis(d).bands)

    def render(self):
        if not self.ready():
            return
        try:
            src = self.sources()
            layout = figure.render(self.fig, self._display_source(), self.fig_analysis(), self.s, self.doc.marker,
                                   self.resolve_numbers(), sources=src, rgb=self.doc.rgb)
            self._report_missing(src)
            self._set_empty(not layout.get("panels"))
            self.preview.set_layout(layout)
            self.refresh_objects()  # 그림 안의 것 follows the figure's order (1.4.9)
            buf = io.BytesIO()
            self.fig.savefig(buf, format="png", dpi=PREVIEW_DPI, facecolor="white")
            pm = QtGui.QPixmap()
            pm.loadFromData(buf.getvalue(), "PNG")
            self._png = pm
            w, h = self.fig.get_size_inches()
            self.size_label.setText(_t("그림 크기: {0:.2f} × {1:.2f} in ({2:.1f} × {3:.1f} cm)").format(w, h, w * 2.54, h * 2.54))
            self._show_preview()
        except Exception as e:  # keep the window usable while settings are half-edited
            self.size_label.setText(_t("그림을 그릴 수 없습니다: {0}").format(e))

    def _show_preview(self):
        if self._png is None:
            return
        vp = self.preview_area.viewport()
        m = 2 * (PreviewLabel.PAPER_PAD + 10)  # room for the paper's edge and shadow
        aw, ah = vp.width() - m, vp.height() - m
        pm = self._png
        if aw > 50 and ah > 50 and (pm.width() > aw or pm.height() > ah):  # fit the window, keep the aspect ratio
            pm = pm.scaled(aw, ah, Qt.KeepAspectRatio, Qt.SmoothTransformation)
        if abs(self._pzoom - 1.0) > 1e-3:
            pm = pm.scaled(max(1, int(pm.width() * self._pzoom)), max(1, int(pm.height() * self._pzoom)),
                           Qt.KeepAspectRatio, Qt.SmoothTransformation)
        self.preview.setPixmap(pm)

    def showEvent(self, e):
        super().showEvent(e)
        QtCore.QTimer.singleShot(0, self._fit_panes)
        if self.dirty or self.doc is not self.main.doc:
            self.set_doc(self.main.doc)

    def _fit_panes(self):
        """Sidebar | preview (takes the rest) | inspector at its fixed width."""
        sz = self.split.sizes()
        total = sum(sz)
        if total > 600:
            side = max(220, min(260, sz[0]))
            insp = theme.FIGURE_INSPECTOR_W
            self.split.setSizes([side, max(200, total - side - insp), insp])

    def resizeEvent(self, e):
        super().resizeEvent(e)
        QtCore.QTimer.singleShot(0, self._fit_panes)
        QtCore.QTimer.singleShot(0, self._show_preview)

    def eventFilter(self, obj, e):
        if e.type() == QtCore.QEvent.Resize and obj is self.preview_area.viewport():
            QtCore.QTimer.singleShot(0, self._show_preview)
            if getattr(self, "empty_note", None) is not None:
                self.empty_note.setGeometry(self.preview_area.viewport().geometry())
        return super().eventFilter(obj, e)

    def is_empty(self) -> bool:
        """every blot is unticked in 그림에 넣을 블롯 (nothing to draw or export)."""
        return bool(getattr(self, "_empty", False))

    def _set_empty(self, empty: bool):
        """Over the preview: a note that no blot is in the figure; Figure image export is off."""
        self._empty = empty
        if empty and getattr(self, "empty_note", None) is None:
            w = QtWidgets.QWidget(self.preview_area)
            w.setObjectName("figEmptyNote")
            w.setAttribute(Qt.WA_StyledBackground, True)
            w.setStyleSheet("QWidget#figEmptyNote { background: palette(window); }")
            lay = QtWidgets.QVBoxLayout(w)
            lay.addStretch(2)
            icon = QtWidgets.QLabel("▭")
            icon.setStyleSheet("font-size: 40px; color: #aeaeb2;")
            head = QtWidgets.QLabel(_t("그림에 넣은 블롯이 없어요"))
            head.setStyleSheet("font-size: 17px; font-weight: 700;")
            body = QtWidgets.QLabel(_t("왼쪽 ‘그림에 넣을 블롯’에서 블롯을 체크하면 다시 나타납니다.\n"
                                       "레인 이름·그룹 층·글자 설정은 그대로 남아 있어요."))
            theme.hint(body)
            for x in (icon, head, body):
                x.setAlignment(Qt.AlignCenter)
                lay.addWidget(x)
            lay.addStretch(3)
            self.empty_note = w
        note = getattr(self, "empty_note", None)
        if note is not None:
            note.setGeometry(self.preview_area.viewport().geometry())
            note.setVisible(empty)
            if empty:
                note.raise_()
        if getattr(self, "image_menu", None) is not None:
            self.image_menu.setEnabled(not empty)

    def export(self, fmt: Optional[str] = None):
        if not self.ready():
            return
        if self.is_empty():
            self.status(_t("그림에 넣은 블롯이 없어요. 왼쪽에서 블롯을 체크하세요"))
            return
        m = self.main
        fmt = fmt or m.prefs['export'].get('image_format', 'png')
        p = m._save_path(_t("그림 저장"), f"figure.{fmt}", m._image_filter(fmt))
        if p:
            self.write_figure(p)
            self.status(_t("저장했습니다: {0}").format(p))

    def write_figure(self, p: str, dpi: Optional[int] = None):
        self.render()
        self.main.save_figure_file(self.fig, p, int(dpi or self.w_dpi.value()), tight=False)

    def numbers_table(self):  # noqa: C901
        """The numbers rows of the figure as they are shown: (header, rows) per lane."""
        values = {key: v for key, _, v in self.number_sources()}
        lanes = self.s.get("lanes", [])
        header = [_t("레인"), _t("레인 이름")]
        cols = []
        for n in self.s.get("numbers", []):
            v = values.get(_number_key(n.get("source"), values))
            if v is None:
                continue
            v = np.concatenate([v, np.full(max(0, len(lanes) - v.size), np.nan)])[: len(lanes)]
            texts, suffix = figure.format_numbers(v, int(n.get("decimals", 2)), n.get("rel_lane"))
            label = (n.get("label") or n.get("source", "")) + suffix
            header += [_t("{0} (표시)").format(label), _t("{0} (값)").format(label)]
            cols.append((texts, v))
        rows = []
        for i, ln in enumerate(lanes):
            row = [str(i + 1), str(ln.get("text", ln.get("label", ""))).replace("|", " ")]
            for texts, v in cols:
                row += [texts[i] if i < len(texts) else "", f"{v[i]:.6g}" if i < v.size and np.isfinite(v[i]) else ""]
            rows.append(row)
        marks = sorted((k for k in self.s.get("kda", []) if k.get("kda") not in (None, "")), key=lambda k: k["y"])
        if marks:  # marker sizes and where they are (blot px)
            unit = self.s.get("unit", "kDa")
            rows.append([""] * len(header))
            for k in marks:
                rows.append([unit, f"{float(k['kda']):g}"] + [f"y {float(k['y']):.0f} px"] + [""] * (len(header) - 3))
        return header, rows

    def write_numbers_csv(self, p: str):
        import csv

        header, rows = self.numbers_table()
        with open(p, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            w.writerow([_t("# Figure 숫자 줄 · {0}").format(self.doc.name if self.doc else '')])
            if len(header) == 2:
                w.writerow([_t("# Figure에 숫자 줄이 없습니다 (Figure 만들기 → 정량 숫자 넣기)")])
            w.writerow(header)
            w.writerows(rows)


class FigureWindow(QtWidgets.QMainWindow):
    """Figure 창 (spec §7, §9): toolbar 레인별 자르기 / Full blot, zoom and 내보내기; the editor
    (add tools left, properties right, double-click to edit) in the middle."""

    def __init__(self, main, editor: "FigureEditor"):
        super().__init__(main, Qt.Window)
        # 1.3: no title bar line + see-through background (macOS, ui/glass.py)
        self.setProperty("hig_titlebar", True)
        self.setProperty("hig_glass", glass.prepare(self))
        from .ui import controls
        from .ui import theme as _theme

        self.main = main
        self.editor = editor
        self.setWindowTitle("Figure")
        self.resize(1440, 900)
        # 1.5.5: one top row (on macOS the title bar itself, beside the traffic lights)
        from .ui.hig_widgets import TopBar, capsule_button

        self.topbar = TopBar()
        self.sub = self.topbar.title
        self.layout_seg = controls.Segmented([("rows", _t("레인별 자르기")), ("full", "Full blot")])
        self.layout_seg.changed.connect(self.set_layout)
        self.topbar.set_centre(self.layout_seg)
        b = capsule_button(_t("내보내기"))
        b.setPopupMode(QtWidgets.QToolButton.InstantPopup)
        m = QtWidgets.QMenu(b)
        im = m.addMenu(_t("Figure 이미지"))
        editor.image_menu = im  # off while no blot is in the figure
        for ext, name in (("png", "PNG"), ("tif", "TIFF"), ("pdf", "PDF"), ("svg", "SVG")):
            im.addAction(f"{name}…", lambda ext=ext: editor.export(fmt=ext))
        m.addAction(_t("Figure에 쓰인 데이터 (CSV)…"), main.export_figure_numbers)
        m.addSeparator()
        m.addAction(_t("여러 개 골라서 내보내기…"), main.open_export_dialog).setShortcut("Ctrl+E")
        b.setMenu(m)
        self.export_btn = b
        self.topbar.add_trailing(b)
        editor.setObjectName("hig_floor")  # the window's base around the preview and properties boxes
        editor.setAttribute(Qt.WA_StyledBackground, True)
        g = _theme.BOX_GAP
        editor.split.setContentsMargins(0, 0, g, g)  # the top row above is the gap: boxes start right under it
        central = QtWidgets.QWidget()
        cl = QtWidgets.QVBoxLayout(central)
        cl.setContentsMargins(0, 0, 0, 0)
        cl.setSpacing(0)
        cl.addWidget(self.topbar)
        cl.addWidget(editor, 1)
        self.setCentralWidget(central)

    def set_titlebar(self, height, lights_end):
        """glass.unify_titlebar (macOS): the top row is the title bar, after the lights."""
        self.topbar.set_titlebar(height, lights_end)

    def set_layout(self, kind):
        self.editor.w_layout.setCurrentIndex(max(0, self.editor.w_layout.findData(kind)))

    def show_for(self, doc):
        self.editor.set_doc(doc)
        self.sub.setText(f"{doc.project + ' · ' if getattr(doc, 'project', '') else ''}{doc.name}")
        self.layout_seg.set_value((self.editor.s or {}).get("layout", "rows"))
        self.show()
        self.raise_()
        self.activateWindow()

    def keyPressEvent(self, e):
        if e.key() == Qt.Key_BracketRight:
            self.editor.zoom_preview(1.25)
            return
        if e.key() == Qt.Key_BracketLeft:
            self.editor.zoom_preview(0.8)
            return
        super().keyPressEvent(e)
