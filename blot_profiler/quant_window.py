"""정량 창 (1.6.0): look at the blot and quantify the bands you want, in one page.

Sidebar (정량 목록 · 이미지) | blot with its boxes + the value table under its lanes + graph or
table | inspector (계산 · 그래프 모양). The calculation is quant.py; the graph is the main window's
PRISM plot (main.plot), shown at the shape it is exported at."""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt

from . import core, quant
from .i18n import _t  # noqa: E402
from .ui import controls, glass, theme

BLUE, ORANGE, PURPLE, RED, GREY = "#0066cc", "#ff8d28", "#8944ab", "#d70015", "#8e8e93"
KIND_COL = {"T": BLUE, "C": ORANGE, "F": PURPLE, "N": "#c7c7cc"}


def fmt(v) -> str:
    if v is None or not np.isfinite(v):
        return "—"
    a = abs(v)
    if a >= 1e6:
        return f"{v / 1e6:.2f}M"
    if a >= 1e4:
        return f"{v / 1e3:.1f}k"
    if a >= 100:
        return f"{v:.0f}"
    if a >= 10:
        return f"{v:.1f}"
    return f"{v:.3f}" if a < 1 else f"{v:.2f}"


def _tok(name):
    return theme.TOKENS[theme.scheme()][name]


def _link(text, fn):
    b = QtWidgets.QPushButton(text)
    b.setFlat(True)
    b.setCursor(Qt.PointingHandCursor)
    b.setStyleSheet(f"text-align: left; color: {_tok('blue')}; background: transparent; border: none; font-weight: 600; padding: 2px 4px;")
    b.clicked.connect(fn)
    return b


class FlowLayout(QtWidgets.QLayout):
    """Widgets in rows that wrap (chips)."""

    def __init__(self, parent=None, spacing=4):
        super().__init__(parent)
        self._items = []
        self._sp = spacing
        self.setContentsMargins(0, 0, 0, 0)

    def addItem(self, item):
        self._items.append(item)

    def count(self):
        return len(self._items)

    def itemAt(self, i):
        return self._items[i] if 0 <= i < len(self._items) else None

    def takeAt(self, i):
        return self._items.pop(i) if 0 <= i < len(self._items) else None

    def hasHeightForWidth(self):
        return True

    def heightForWidth(self, w):
        return self._do(QtCore.QRect(0, 0, w, 0), True)

    def setGeometry(self, r):
        super().setGeometry(r)
        self._do(r, False)

    def sizeHint(self):
        return self.minimumSize()

    def minimumSize(self):
        s = QtCore.QSize()
        for it in self._items:
            s = s.expandedTo(it.minimumSize())
        return s

    def _do(self, r, test):
        x, y, lh = r.x(), r.y(), 0
        for it in self._items:
            sh = it.sizeHint()
            if x + sh.width() > r.right() + 1 and lh:
                x, y, lh = r.x(), y + lh + self._sp, 0
            if not test:
                it.setGeometry(QtCore.QRect(QtCore.QPoint(x, y), sh))
            x += sh.width() + self._sp
            lh = max(lh, sh.height())
        return y + lh - r.y()


def pill(text, color, fg="white", closable=False, on_close=None, on_click=None):
    b = QtWidgets.QToolButton()
    b.setText(text + ("  ✕" if closable else ""))
    b.setCursor(Qt.PointingHandCursor)
    b.setStyleSheet(f"QToolButton {{ background: {color}; color: {fg}; border: none; border-radius: 10px; padding: 2px 9px;"
                    f" font-weight: 700; font-size: 12px; }}")
    if on_close:
        b.clicked.connect(on_close)
    elif on_click:
        b.clicked.connect(on_click)
    return b


# ----------------------------------------------------------------------------- formula box
class FormulaField(QtWidgets.QWidget):
    """The formula as chips: proteins (with their image), + − × ÷ ^, ( ), numbers, functions.
    Click to place the cursor; type numbers, operators and brackets; ⌫ deletes."""

    edited = QtCore.Signal(list)
    H = 28

    def __init__(self, parent=None):
        super().__init__(parent)
        self.tokens: List[tuple] = []
        self.cursor = 0
        self.formula_mode = False
        self.key_of = lambda uid: uid
        self.error_at: Optional[int] = None
        self.setFocusPolicy(Qt.StrongFocus)
        self.setCursor(Qt.IBeamCursor)
        self.setMinimumHeight(self.H + 12)
        self.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Preferred)
        self._rects = []

    def set_tokens(self, tokens, formula_mode: bool):
        self.tokens = [tuple(t) for t in tokens or []]
        self.cursor = min(self.cursor, len(self.tokens)) if self.hasFocus() else len(self.tokens)
        self.formula_mode = formula_mode
        self._relayout()
        self.update()

    # -- layout of the chips
    def _text(self, t):
        k = t[0]
        if k == "t":
            return t[2]
        if k == "o":
            return t[1]
        if k == "n":
            return str(t[1])
        if k == "f":
            return t[1]
        return k

    def _chip_w(self, t, fm, small):
        w = fm.horizontalAdvance(self._text(t))
        if t[0] == "t":
            w += 16 + (small.horizontalAdvance(self.key_of(t[1])) + 4 if t[1] else 0)
        else:
            w += 8
        return w

    def _relayout(self):
        fm = QtGui.QFontMetrics(self._font())
        small = QtGui.QFontMetrics(self._small())
        x, y, W = 6, 6, max(60, self.width() - 12)
        self._rects = []
        for t in self.tokens:
            w = self._chip_w(t, fm, small)
            if x + w > W + 6 and x > 6:
                x, y = 6, y + self.H + 4
            self._rects.append(QtCore.QRect(x, y, w, self.H))
            x += w + 3
        h = y + self.H + 6
        if self.minimumHeight() != h:
            self.setMinimumHeight(h)
            self.updateGeometry()

    def _font(self):
        f = self.font()
        f.setPixelSize(13)
        f.setBold(True)
        return f

    def _small(self):
        f = self.font()
        f.setPixelSize(9)
        f.setBold(True)
        return f

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self._relayout()

    def sizeHint(self):
        return QtCore.QSize(260, self.minimumHeight())

    def paintEvent(self, e):
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        r = self.rect().adjusted(1, 1, -1, -1)
        border = QtGui.QColor(RED if self.error_at is not None else (BLUE if self.hasFocus() else "#c6c6c8"))
        p.setPen(QtGui.QPen(border, 1.5 if self.hasFocus() or self.error_at is not None else 1))
        p.setBrush(QtGui.QColor(_tok("region-box")))
        p.drawRoundedRect(r, 9, 9)
        pairs = quant.bracket_pairs(self.tokens)
        bad = quant.bracket_problem(self.tokens)
        bad_i = bad[0] if bad else None
        near = {self.cursor - 1, self.cursor}
        lit = set()
        for i in near:
            if i in pairs:
                lit |= {i, pairs[i]}
        fm, small = self._font(), self._small()
        terms = 0
        for i, (t, rc) in enumerate(zip(self.tokens, self._rects)):
            if t[0] == "t":
                if self.formula_mode:
                    col = PURPLE
                else:
                    col = BLUE if terms == 0 else ORANGE
                terms += 1
                p.setPen(Qt.NoPen)
                p.setBrush(QtGui.QColor(col))
                p.drawRoundedRect(rc, 7, 7)
                p.setPen(QtGui.QColor("white"))
                x = rc.x() + 8
                if t[1]:
                    p.setFont(small)
                    k = self.key_of(t[1])
                    p.drawText(QtCore.QRect(x, rc.y(), 40, rc.height()), Qt.AlignVCenter | Qt.AlignLeft, k)
                    x += QtGui.QFontMetrics(small).horizontalAdvance(k) + 4
                p.setFont(fm)
                p.drawText(QtCore.QRect(x, rc.y(), rc.right() - x, rc.height()), Qt.AlignVCenter | Qt.AlignLeft, t[2])
            else:
                if i in lit:
                    p.setPen(Qt.NoPen)
                    p.setBrush(QtGui.QColor(137, 68, 171, 50))
                    p.drawRoundedRect(rc, 5, 5)
                if i == bad_i:
                    p.setPen(Qt.NoPen)
                    p.setBrush(QtGui.QColor(215, 0, 21, 40))
                    p.drawRoundedRect(rc, 5, 5)
                p.setFont(fm)
                p.setPen(QtGui.QColor(RED if i == bad_i else _tok("label")))
                p.drawText(rc, Qt.AlignCenter, self._text(t))
        if self.hasFocus():
            if self.tokens and self.cursor > 0:
                rc = self._rects[self.cursor - 1]
                cx, cy = rc.right() + 2, rc.y()
            elif self._rects:
                cx, cy = self._rects[0].x() - 2, self._rects[0].y()
            else:
                cx, cy = 8, 6
            p.setPen(QtGui.QPen(QtGui.QColor(BLUE), 1.5))
            p.drawLine(cx, cy + 4, cx, cy + self.H - 4)
        elif not self.tokens:
            p.setPen(QtGui.QColor(_tok("label-tertiary")))
            p.setFont(self.font())
            p.drawText(self.rect().adjusted(10, 0, 0, 0), Qt.AlignVCenter | Qt.AlignLeft, _t("단백질을 넣어 수식을 만드세요"))

    def focusInEvent(self, e):
        super().focusInEvent(e)
        self.update()
        self.parent() and self.window()  # noqa: B018
        self.focus_changed and self.focus_changed(True)

    def focusOutEvent(self, e):
        super().focusOutEvent(e)
        self.update()

    focus_changed = None

    def mousePressEvent(self, e):
        self.setFocus()
        pos = e.position().toPoint()
        best, bd = len(self.tokens), 1e9
        for i, rc in enumerate(self._rects):
            for gap, x in ((i, rc.x()), (i + 1, rc.right())):
                d = abs(x - pos.x()) + 3 * abs(rc.center().y() - pos.y())
                if d < bd:
                    best, bd = gap, d
        self.cursor = best
        self.update()

    def insert(self, toks):
        toks = [tuple(t) for t in toks]
        self.tokens[self.cursor:self.cursor] = toks
        self.cursor += len(toks)
        self._changed()

    def _changed(self):
        self._relayout()
        self.update()
        self.edited.emit(list(self.tokens))

    def backspace(self):
        if self.cursor <= 0:
            return
        t = self.tokens[self.cursor - 1]
        if t[0] == "n" and len(str(t[1])) > 1:
            self.tokens[self.cursor - 1] = ("n", str(t[1])[:-1])
        else:
            del self.tokens[self.cursor - 1]
            self.cursor -= 1
            # a function goes with the bracket right after it
            if t[0] == "(" and self.cursor > 0 and self.tokens[self.cursor - 1][0] == "f":
                del self.tokens[self.cursor - 1]
                self.cursor -= 1
        self._changed()

    def keyPressEvent(self, e):
        k, txt = e.key(), e.text()
        if k in (Qt.Key_Backspace,):
            self.backspace()
        elif k == Qt.Key_Delete:
            if self.cursor < len(self.tokens):
                del self.tokens[self.cursor]
                self._changed()
        elif k == Qt.Key_Left:
            self.cursor = max(0, self.cursor - 1)
            self.update()
        elif k == Qt.Key_Right:
            self.cursor = min(len(self.tokens), self.cursor + 1)
            self.update()
        elif k == Qt.Key_Home:
            self.cursor = 0
            self.update()
        elif k == Qt.Key_End:
            self.cursor = len(self.tokens)
            self.update()
        elif txt and (txt.isdigit() or txt == "."):
            if self.cursor > 0 and self.tokens[self.cursor - 1][0] == "n":
                self.tokens[self.cursor - 1] = ("n", str(self.tokens[self.cursor - 1][1]) + txt)
                self._changed()
            else:
                self.insert([("n", txt)])
        elif txt in ("+", "-", "*", "/", "x", "X", "^", "÷", "×", "−"):
            self.insert([("o", {"-": "−", "*": "×", "x": "×", "X": "×", "/": "÷"}.get(txt, txt))])
        elif txt in ("(", ")"):
            self.insert([(txt,)])
        else:
            super().keyPressEvent(e)


# ----------------------------------------------------------------------------- blot + values
class BlotStrip(QtWidgets.QWidget):
    """The blot of one image with the boxes of the quantification, and the value table lined up
    under its lanes. Boxes and protein names are clickable; cells of other images drag."""

    TOP = 22
    PILL_W = 104
    ROW_H = 19

    def __init__(self, win: "QuantWindow"):
        super().__init__()
        self.win = win
        self.doc = None
        self._img = None
        self._img_key = None
        self.hl = None  # (row name, lane) picked in the table
        self.drag = None  # (term index, from column, current pos)
        self.setMouseTracking(True)
        self.setMinimumHeight(140)
        self.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed)

    # -- geometry
    def set_doc(self, d):
        self.doc = d
        self._img_key = None
        self.relayout()

    def _crop(self):
        d = self.doc
        a = d.analysis
        img = d.signal if d.signal is not None else d.raw
        H, W = img.shape[:2]
        if not a.bands:
            return 0, 0, W, H
        boxes = [b.box(a.rows) for b in a.bands]
        x0 = max(0, min(x for x, _, _, _ in boxes) - 30)
        x1 = min(W, max(x + w for x, _, w, _ in boxes) + 30)
        y0 = max(0, min(y for _, y, _, _ in boxes) - 24)
        y1 = min(H, max(y + h for _, y, _, h in boxes) + 24)
        return x0, y0, x1, y1

    def _image(self):
        d = self.doc
        key = (id(d), id(d.signal), d.invert, len(d.analysis.bands))
        if key != self._img_key:
            from .gui import rgb_qimage, to_qimage

            img = d.signal if d.signal is not None else d.raw
            if img.ndim == 3:
                img = img.mean(axis=2)
            x0, y0, x1, y1 = self._crop()
            sub = np.asarray(img[y0:y1, x0:x1], float)
            lo, hi = np.percentile(sub, [1, 99.7]) if sub.size else (0, 1)
            rgb = d.rgb
            self._img = rgb_qimage(rgb[y0:y1, x0:x1]) if rgb is not None else to_qimage(sub, lo, hi, invert=True)
            self._img_key = key
        return self._img

    def _detail(self):
        if self.doc is None:
            return None
        return (self.win.main.__dict__.get("_quant_detail") or {}).get(self.doc.uid)

    def strip_rows(self):
        """[(label, colour, values per column, bold, term index or None)] under the lanes."""
        det = self._detail()
        if not det:
            return []
        q = self.win.q()
        rows = []
        for ti, (lab, kind, vec, how, other, m) in enumerate(det["terms"]):
            rows.append((f"{lab} Net", KIND_COL.get(kind, GREY), vec, False, ti if other else None))
        names = list(det["raw"].keys())
        if names:
            s = names[0]
            rows.append((_t("수식 값") if quant.is_formula(q) else s,
                         _tok("label"), det["raw"][s], False, None))
            if q.get("ref"):
                rows.append((_t("상대값 ({0}=1)").format(q["ref"]), _tok("label"), det["rel"][s], True, None))
        return rows

    def relayout(self):
        if self.doc is None or self.doc.raw is None:
            self.setFixedHeight(120)
            self.update()
            return
        x0, y0, x1, y1 = self._crop()
        W = max(200, self.width() - self.PILL_W - 8)
        maxh = max(90, int(self.win.height() * 0.30))
        self.scale = min(W / max(1, x1 - x0), maxh / max(1, y1 - y0))
        self.img_rect = QtCore.QRectF(0, self.TOP, (x1 - x0) * self.scale, (y1 - y0) * self.scale)
        self.origin = (x0, y0)
        n = len(self.strip_rows())
        self.strip_top = int(self.img_rect.bottom()) + 8
        extra = 22 if any(r[4] is not None for r in self.strip_rows()) else 0
        self.setFixedHeight(self.strip_top + n * self.ROW_H + extra + (18 if extra else 0) + 6 + (24 if not n else 0))
        self.update()

    def resizeEvent(self, e):
        super().resizeEvent(e)
        if e.oldSize().width() != e.size().width():
            self.relayout()

    def to_w(self, x, y):
        return QtCore.QPointF(self.img_rect.x() + (x - self.origin[0]) * self.scale,
                              self.img_rect.y() + (y - self.origin[1]) * self.scale)

    def lane_x(self) -> List[float]:
        from . import figure

        a = self.doc.analysis
        xs = figure.lane_centres(a)
        out = []
        for i, x in enumerate(xs):
            if not np.isfinite(x) and i < len(a.lane_lines) and a.lane_lines[i]:
                x = float(np.mean([p[0] for p in a.lane_lines[i]]))
            out.append(self.to_w(x, 0).x() if np.isfinite(x) else np.nan)
        return out

    def columns(self) -> List[float]:
        """x of each value column (lanes, or groups of a grouping set)."""
        det = self._detail()
        n = len(det["labels"]) if det else self.doc.analysis.n_lanes
        if not (getattr(self.doc, "basis", "") or ""):
            xs = self.lane_x()
            if len(xs) == n and all(np.isfinite(xs)):
                return xs
        w = self.img_rect.width()
        return [self.img_rect.x() + w * (i + 0.5) / max(1, n) for i in range(n)]

    def row_y(self) -> Dict[str, float]:
        a = self.doc.analysis
        out = {}
        for ri, r in enumerate(a.rows):
            ys = [b.cy for b in a.bands if b.row == ri]
            if ys:
                out[r.name] = self.to_w(0, float(np.median(ys))).y()
        return out

    def role_of(self, name) -> str:
        q = self.win.q()
        if quant.is_formula(q):
            used = {p for img, p in quant.expression(q["tokens"])[1] if not img or img == self.doc.uid}
            return "F" if name in used else "N"
        if name in (q.get("targets") or []):
            return "T"
        if name and name == q.get("control"):
            return "C"
        return "N"

    # -- painting
    def paintEvent(self, e):
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        d = self.doc
        if d is None or d.raw is None:
            p.setPen(QtGui.QColor(_tok("label-secondary")))
            p.drawText(self.rect(), Qt.AlignCenter, _t("열린 이미지가 없어요"))
            return
        q = self.win.q()
        a = d.analysis
        p.drawImage(self.img_rect, self._image())
        # lane names on top, the 1.0 lanes in blue with a bar
        f = self.font()
        f.setPixelSize(11)
        f.setBold(True)
        p.setFont(f)
        ref = q.get("ref")
        xs = self.lane_x()
        labels = a.lane_labels
        for i, x in enumerate(xs):
            if not np.isfinite(x) or i >= len(labels):
                continue
            is_ref = ref and labels[i] == ref
            p.setPen(QtGui.QColor(BLUE if is_ref else _tok("label-secondary")))
            p.drawText(QtCore.QRectF(x - 40, 0, 80, 16), Qt.AlignCenter, labels[i])
            if is_ref:
                p.setPen(Qt.NoPen)
                p.setBrush(QtGui.QColor(0, 102, 204, 60))
                p.drawRoundedRect(QtCore.QRectF(x - 26, 16, 52, 4), 2, 2)
        # boxes
        for b in a.bands:
            name = a.rows[b.row].name
            x, y, w, h = b.box(a.rows)
            tl, br = self.to_w(x - 3, y - 3), self.to_w(x + w + 3, y + h + 3)
            rc = QtCore.QRectF(tl, br)
            role = self.role_of(name)
            ex = role != "N" and quant.excluded(q, d.uid, name, b.lane)
            col = QtGui.QColor(KIND_COL[role])
            if ex:
                p.setPen(QtGui.QPen(QtGui.QColor(GREY), 1.2, Qt.DashLine))
                p.setBrush(QtGui.QColor(255, 255, 255, 150))
                p.drawRect(rc)
                p.setPen(QtGui.QPen(QtGui.QColor(RED), 1.6))
                p.drawLine(rc.topLeft() + QtCore.QPointF(3, 3), rc.bottomRight() - QtCore.QPointF(3, 3))
                p.drawLine(rc.topRight() + QtCore.QPointF(-3, 3), rc.bottomLeft() + QtCore.QPointF(3, -3))
                continue
            if role == "N":
                p.setPen(QtGui.QPen(col, 1, Qt.DashLine))
                p.setBrush(Qt.NoBrush)
            else:
                pen_w = 2.6 if self.hl == (name, b.lane) else 1.6
                p.setPen(QtGui.QPen(col, pen_w))
                fill = QtGui.QColor(col)
                fill.setAlpha(34 if role in ("T", "F") else 0)
                p.setBrush(fill)
            p.drawRect(rc)
        # protein names at the right
        f.setPixelSize(11)
        p.setFont(f)
        px = self.img_rect.right() + 8
        self._pills = {}
        last = -1e9
        for name, y in sorted(self.row_y().items(), key=lambda kv: kv[1]):
            y = max(y, last + 22)  # rows close together: the names stack instead of overlapping
            last = y
            role = self.role_of(name)
            col = QtGui.QColor(KIND_COL[role] if role != "N" else "#e5e5ea")
            rc = QtCore.QRectF(px, y - 10, self.PILL_W - 8, 20)
            p.setPen(Qt.NoPen)
            p.setBrush(col)
            p.drawRoundedRect(rc, 10, 10)
            p.setPen(QtGui.QColor("white" if role != "N" else _tok("label-secondary")))
            fm = QtGui.QFontMetrics(f)
            p.drawText(rc.adjusted(8, 0, -18, 0), Qt.AlignVCenter | Qt.AlignLeft, fm.elidedText(name, Qt.ElideRight, int(rc.width()) - 26))
            mark = {"T": "T", "C": "C", "F": "ƒ", "N": "–"}[role]
            p.drawText(rc.adjusted(0, 0, -8, 0), Qt.AlignVCenter | Qt.AlignRight, mark)
            self._pills[name] = rc
        # value table under the lanes
        rows = self.strip_rows()
        cols = self.columns()
        y = self.strip_top
        p.setPen(QtGui.QPen(QtGui.QColor(60, 60, 67, 30), 1))
        p.drawLine(QtCore.QPointF(0, y - 4), QtCore.QPointF(self.img_rect.right(), y - 4))
        f.setPixelSize(11)
        self._cells = []
        if not rows:
            f.setBold(False)
            p.setFont(f)
            p.setPen(QtGui.QColor(_tok("label-secondary")))
            msg = self._empty_msg()
            p.drawText(QtCore.QRectF(0, y, self.width(), 20), Qt.AlignVCenter | Qt.AlignLeft, msg)
            return
        for (lab, color, vals, bold, tterm) in rows:
            h = self.ROW_H if tterm is None else self.ROW_H + 8
            if bold:
                p.setPen(Qt.NoPen)
                p.setBrush(QtGui.QColor(0, 102, 204, 18))
                p.drawRoundedRect(QtCore.QRectF(-2, y - 1, self.img_rect.right() + 4, h), 5, 5)
            f.setBold(bold)
            p.setFont(f)
            if tterm is not None:
                self._paint_drag_row(p, f, y, h, cols, tterm, vals)
            else:
                p.setPen(QtGui.QColor(color))
                for i, x in enumerate(cols):
                    v = vals[i] if i < len(vals) else np.nan
                    p.drawText(QtCore.QRectF(x - 40, y, 80, h), Qt.AlignCenter, fmt(v))
            f.setBold(True)
            p.setFont(f)
            p.setPen(QtGui.QColor(color))
            p.drawText(QtCore.QRectF(self.img_rect.right() + 8, y, self.PILL_W + 40, h), Qt.AlignVCenter | Qt.AlignLeft, lab)
            y += h + (4 if tterm is not None else 0)
        if any(r[4] is not None for r in rows):
            f.setBold(False)
            f.setPixelSize(11)
            p.setFont(f)
            p.setPen(QtGui.QColor(_tok("label-secondary")))
            p.drawText(QtCore.QRectF(0, y + 2, self.width(), 16), Qt.AlignVCenter | Qt.AlignLeft,
                       _t("다른 이미지 칸을 끌어서 다른 레인 아래로 옮기면 짝이 바뀝니다 · 빈칸으로 끌면 그 레인은 빠집니다"))
        if self.drag:
            ti, i0, pos = self.drag
            det = self._detail()
            lab, kind, vec, how, other, m = det["terms"][ti]
            j = m[i0]
            rc = QtCore.QRectF(pos.x() - 31, pos.y() - 11, 62, 24)
            p.setPen(QtGui.QPen(QtGui.QColor(PURPLE), 1.5))
            p.setBrush(QtGui.QColor("white"))
            p.drawRoundedRect(rc, 6, 6)
            self._chip_text(p, f, rc, other, j, vec[i0])

    def _empty_msg(self):
        q = self.win.q()
        msgs = self.win.main.__dict__.get("_quant_msgs") or []
        if msgs:
            return "⚠ " + msgs[0]
        if self.doc not in self.win.main.quant_docs():
            return _t("이 이미지는 정량에 쓰이지 않아요 (왼쪽 이미지 목록에서 켜기)")
        if quant.is_formula(q):
            terms = quant.expression(q["tokens"])[1]
            if terms and all(img for img, _ in terms):
                first = next(img for img, _ in terms)
                return _t("이 수식은 {0} 레인을 기준으로 계산돼요").format(self.win.key_of(first))
        return _t("이 이미지에는 계산할 단백질이 없어요")

    def _chip_text(self, p, f, rc, other, j, v):
        f2 = QtGui.QFont(f)
        f2.setPixelSize(9)
        f2.setBold(True)
        p.setFont(f2)
        p.setPen(QtGui.QColor(PURPLE))
        p.drawText(rc.adjusted(0, 1, 0, -rc.height() / 2), Qt.AlignCenter, f"{self.win.key_of(other)}·L{j + 1}" if j is not None else "")
        f2.setPixelSize(10)
        f2.setBold(False)
        p.setFont(f2)
        p.setPen(QtGui.QColor(_tok("label")))
        p.drawText(rc.adjusted(0, rc.height() / 2 - 2, 0, 0), Qt.AlignCenter, fmt(v))

    def _paint_drag_row(self, p, f, y, h, cols, ti, vals):
        det = self._detail()
        lab, kind, vec, how, other, m = det["terms"][ti]
        p.setPen(Qt.NoPen)
        p.setBrush(QtGui.QColor(137, 68, 171, 14))
        p.drawRoundedRect(QtCore.QRectF(-2, y - 2, self.img_rect.right() + 4, h + 4), 7, 7)
        for i, x in enumerate(cols):
            rc = QtCore.QRectF(x - 31, y, 62, h)
            self._cells.append((ti, i, rc))
            j = m[i] if i < len(m) else None
            if self.drag and self.drag[0] == ti and self.drag[1] == i:
                p.setPen(QtGui.QPen(QtGui.QColor(PURPLE), 1, Qt.DashLine))
                p.setBrush(Qt.NoBrush)
                p.drawRoundedRect(rc, 6, 6)
                continue
            if self.drag and self.drag[0] == ti and rc.contains(self.drag[2]):
                p.setPen(QtGui.QPen(QtGui.QColor(BLUE), 2))
                p.setBrush(QtGui.QColor(0, 102, 204, 20))
                p.drawRoundedRect(rc, 6, 6)
                continue
            if j is None:
                p.setPen(QtGui.QPen(QtGui.QColor("#c7c7cc"), 1, Qt.DashLine))
                p.setBrush(Qt.NoBrush)
                p.drawRoundedRect(rc, 6, 6)
                f2 = QtGui.QFont(f)
                f2.setPixelSize(10)
                f2.setBold(False)
                p.setFont(f2)
                p.setPen(QtGui.QColor(_tok("label-tertiary")))
                p.drawText(rc, Qt.AlignCenter, _t("빈칸"))
                continue
            p.setPen(QtGui.QPen(QtGui.QColor(137, 68, 171, 110), 1))
            p.setBrush(QtGui.QColor(_tok("region-box")))
            p.drawRoundedRect(rc, 6, 6)
            self._chip_text(p, f, rc, other, j, vals[i] if i < len(vals) else np.nan)

    # -- mouse
    def _band_at(self, pos):
        d = self.doc
        a = d.analysis
        for b in a.bands:
            x, y, w, h = b.box(a.rows)
            rc = QtCore.QRectF(self.to_w(x - 3, y - 3), self.to_w(x + w + 3, y + h + 3))
            if rc.contains(pos):
                return b
        return None

    def _lane_at_top(self, pos):
        if pos.y() > self.TOP:
            return None
        for i, x in enumerate(self.lane_x()):
            if np.isfinite(x) and abs(pos.x() - x) < 30:
                return i
        return None

    def mouseMoveEvent(self, e):
        pos = e.position()
        if self.drag:
            self.drag = (self.drag[0], self.drag[1], pos)
            self.update()
            return
        hit = self.doc is not None and self.doc.raw is not None and (
            self._band_at(pos) is not None or any(rc.contains(pos) for rc in getattr(self, "_pills", {}).values())
            or any(rc.contains(pos) for _, _, rc in getattr(self, "_cells", [])) or self._lane_at_top(pos) is not None)
        self.setCursor(Qt.PointingHandCursor if hit else Qt.ArrowCursor)

    def mousePressEvent(self, e):
        if self.doc is None or self.doc.raw is None:
            return
        pos = e.position()
        for ti, i, rc in getattr(self, "_cells", []):
            if rc.contains(pos):
                det = self._detail()
                m = det["terms"][ti][5]
                if e.button() == Qt.RightButton:
                    self._cell_menu(ti, i, e.globalPosition().toPoint())
                elif i < len(m) and m[i] is not None:
                    self.drag = (ti, i, pos)
                    self.update()
                return
        for name, rc in getattr(self, "_pills", {}).items():
            if rc.contains(pos):
                self.win.protein_menu(self.doc, name, e.globalPosition().toPoint())
                return
        b = self._band_at(pos)
        if b is not None:
            self.win.box_menu(self.doc, b, e.globalPosition().toPoint())
            return
        lane = self._lane_at_top(pos)
        if lane is not None:
            self.win.lane_menu(self.doc, lane, e.globalPosition().toPoint())

    def mouseReleaseEvent(self, e):
        if not self.drag:
            return
        ti, i0, _ = self.drag
        self.drag = None
        pos = e.position()
        for tj, i, rc in getattr(self, "_cells", []):
            if tj == ti and rc.contains(pos) and i != i0:
                self.win.move_cell(self.doc, ti, i0, i)
                return
        self.update()

    def _cell_menu(self, ti, i, gpos):
        m = QtWidgets.QMenu(self)
        m.addAction(_t("이 칸 비우기 (그 레인은 계산에서 빠짐)"), lambda: self.win.move_cell(self.doc, ti, i, None))
        m.addAction(_t("순서대로 되돌리기"), lambda: self.win.reset_map(self.doc, ti))
        m.exec(gpos)


class AspectBox(QtWidgets.QWidget):
    """The graph at the shape it is exported at (size_mm), centred on a grey floor."""

    def __init__(self, main):
        super().__init__()
        self.main = main
        self.setObjectName("quant_graph_floor")
        self.setAttribute(Qt.WA_StyledBackground, True)
        self.setStyleSheet(f"#quant_graph_floor {{ background: {_tok('region-canvas')}; border-radius: 10px; }}")
        sc = getattr(main, "plot_scroll", None)
        if sc is not None and sc.widget() is main.plot:
            sc.takeWidget()  # the hidden 1.5 page must not resize the graph any more
        self.plot = main.plot
        self.plot.setParent(self)
        self.plot.show()
        self.setMinimumSize(200, 160)

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self.fit()

    def fit(self):
        w_mm, h_mm = self.main.graph_opts.get("size_mm") or [90, 60]
        W, H = self.width() - 16, self.height() - 16
        if W <= 10 or H <= 10:
            return
        k = min(W / w_mm, H / h_mm)
        w, h = int(w_mm * k), int(h_mm * k)
        fig = self.plot.fig
        canvas = self.plot.canvas
        ratio = getattr(canvas, "device_pixel_ratio", 1) or 1
        dpi = w / (w_mm / 25.4)  # the figure is w_mm wide: fonts and lines as in the export
        fig._original_dpi = dpi
        fig.set_dpi(dpi * ratio)
        fig.set_size_inches(w_mm / 25.4, h_mm / 25.4, forward=False)
        self.plot.setGeometry((self.width() - w) // 2, (self.height() - h) // 2, w, h)
        key = (round(w_mm), round(h_mm))
        if getattr(self, "_drawn_for", None) != key:  # names turn / margins depend on the size in mm
            self._drawn_for = key
            self.main.replot()
        else:
            canvas.draw_idle()


# ----------------------------------------------------------------------------- the window
class QuantWindow(QtWidgets.QMainWindow):
    PAGES = (("quant", _t("정량")),)

    def __init__(self, main):
        super().__init__(main, Qt.Window)
        self.setProperty("hig_titlebar", True)
        self.setProperty("hig_glass", glass.prepare(self))
        self.main = main
        self.setWindowTitle(_t("정량"))
        self.resize(1440, 900)
        from .ui.hig_widgets import PaneSplitter, TopBar, capsule_button

        self.topbar = TopBar()
        self.topbar.title.setText(_t("정량"))
        self.sub = QtWidgets.QLabel()
        theme.secondary(self.sub)
        self.topbar.lay.insertWidget(1, self.sub, 0, Qt.AlignVCenter)
        self.seg = controls.Segmented(self.PAGES)  # (kept: older code asks for the page)
        self.seg.hide()
        self.export_btn = capsule_button(_t("내보내기"))
        self.export_btn.setPopupMode(QtWidgets.QToolButton.InstantPopup)
        m = QtWidgets.QMenu(self.export_btn)
        m.addAction(_t("이 그래프의 데이터 (CSV)…"), main.export_graph_csv)
        im = m.addMenu(_t("이 그래프 이미지"))
        for ext, name in (("png", "PNG"), ("pdf", "PDF"), ("svg", "SVG")):
            im.addAction(f"{name}…", lambda ext=ext: main.export_plot(fmt=ext))
        m.addAction(_t("데이터 + 이미지 함께…"), main.export_graph_both)
        m.addSeparator()
        act = m.addAction(_t("여러 개 골라서 내보내기…"), main.open_export_dialog)
        act.setShortcut("Ctrl+E")
        self.export_btn.setMenu(m)
        self.topbar.add_trailing(self.export_btn)

        self._view_uid = None
        self._building = False
        self.side = self._build_side()
        self.center = self._build_center()
        self.insp = self._build_inspector()
        root = PaneSplitter()
        root.setContentsMargins(0, 0, theme.BOX_GAP, theme.BOX_GAP)
        root.setChildrenCollapsible(False)
        root.addWidget(self.side)
        root.addWidget(self.center)
        root.addWidget(self.insp)
        root.setStretchFactor(0, 0)
        root.setStretchFactor(1, 1)
        root.setStretchFactor(2, 0)
        root.setSizes([236, 100000, theme.INSPECTOR_W])
        central = QtWidgets.QWidget()
        cl = QtWidgets.QVBoxLayout(central)
        cl.setContentsMargins(0, 0, 0, 0)
        cl.setSpacing(0)
        cl.addWidget(self.topbar)
        cl.addWidget(root, 1)
        self.setCentralWidget(central)
        main.plot.canvas.mpl_connect("button_press_event", self._press)
        main.plot.canvas.mpl_connect("motion_notify_event", self._motion)
        main.plot.canvas.mpl_connect("button_release_event", self._release)
        self._drag = None
        self._zoom = 1.0

    def set_titlebar(self, height, lights_end):
        self.topbar.set_titlebar(height, lights_end)

    # ------------------------------------------------------------------ model helpers
    def q(self) -> dict:
        return self.main.active_quant()

    def key_of(self, uid) -> str:
        return self.main.key_of_uid(uid)

    def changed(self, recompute=True):
        """The active quantification was edited by hand."""
        q = self.q()
        q["auto"] = False
        if recompute:
            self.main.recompute_results()

    # ------------------------------------------------------------------ sidebar
    def _build_side(self):
        side = QtWidgets.QWidget()
        side.setObjectName("hig_sidebar")
        side.setAttribute(Qt.WA_StyledBackground, True)
        lay = QtWidgets.QVBoxLayout(side)
        lay.setContentsMargins(10, 4, 10, 10)
        lay.setSpacing(2)
        lay.addWidget(controls.section(_t("정량 목록")))
        self.qlist_box = QtWidgets.QVBoxLayout()
        self.qlist_box.setSpacing(2)
        lay.addLayout(self.qlist_box)
        self.new_btn = _link("＋ " + _t("새 정량"), self.new_quant_popup)
        lay.addWidget(self.new_btn)
        lay.addWidget(controls.section(_t("이미지")))
        self.img_box = QtWidgets.QVBoxLayout()
        self.img_box.setSpacing(0)
        lay.addLayout(self.img_box)
        self.warn = QtWidgets.QFrame()
        self.warn.setObjectName("quant_warn")
        self.warn.setStyleSheet("#quant_warn { background: rgba(255,141,40,0.16); border-radius: 10px; }")
        wl = QtWidgets.QVBoxLayout(self.warn)
        wl.setContentsMargins(10, 8, 10, 8)
        self.warn_text = QtWidgets.QLabel()
        self.warn_text.setWordWrap(True)
        wl.addWidget(self.warn_text)
        wl.addWidget(_link(_t("이름 맞추기…"), self.match_names))
        self.warn.hide()
        lay.addWidget(self.warn)
        lay.addStretch(1)
        lay.addWidget(controls.hint(_t("정량마다 고른 밴드·기준·그래프 모양이 함께 저장됩니다.")))
        sc = QtWidgets.QScrollArea()
        sc.setWidgetResizable(True)
        sc.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        sc.setFrameShape(QtWidgets.QFrame.NoFrame)
        sc.setWidget(side)
        sc.setMinimumWidth(220)
        sc.setMaximumWidth(280)
        return sc

    def fill_side(self):
        box = self.qlist_box
        while box.count():
            w = box.takeAt(0).widget()
            if w:
                w.deleteLater()
        act = self.q()
        for q in self.main.quants:
            fr = QtWidgets.QFrame()
            fr.setCursor(Qt.PointingHandCursor)
            sel = q is act
            fr.setObjectName("qrow")
            fr.setStyleSheet(f"#qrow {{ background: {BLUE if sel else 'transparent'}; border-radius: 9px; }}")
            fl = QtWidgets.QVBoxLayout(fr)
            fl.setContentsMargins(10, 6, 10, 6)
            fl.setSpacing(1)
            t = QtWidgets.QLabel(quant.name_of(q, self.key_of))
            t.setWordWrap(True)
            t.setStyleSheet(f"font-weight: 700; color: {'white' if sel else _tok('label')}; background: transparent;")
            s = QtWidgets.QLabel(self._quant_sub(q))
            s.setStyleSheet(f"font-size: 11px; color: {'rgba(255,255,255,0.8)' if sel else _tok('label-secondary')}; background: transparent;")
            fl.addWidget(t)
            fl.addWidget(s)
            fr.mousePressEvent = lambda e, q=q: self._row_pressed(e, q)
            box.addWidget(fr)
        box2 = self.img_box
        while box2.count():
            w = box2.takeAt(0).widget()
            if w:
                w.deleteLater()
        for k, d in enumerate(self.main.docs):
            if d.raw is None:
                continue
            cb = QtWidgets.QCheckBox(f"{self.main.doc_key(k)} · {d.name}")
            cb.setChecked(getattr(d, "in_quant", True))
            cb.setToolTip(d.project or "")
            cb.toggled.connect(lambda on, d=d: (setattr(d, "in_quant", on), self.main.recompute_results()))
            box2.addWidget(cb)
        self._check_names()

    def _quant_sub(self, q):
        keys = "·".join(self.main.doc_key(self.main.docs.index(d)) for d in self.main.quant_docs())
        ref = q.get("ref")
        return f"{keys}" + (f" · {ref} = 1.0" if ref else "")

    def _row_pressed(self, e, q):
        if e.button() == Qt.RightButton:
            m = QtWidgets.QMenu(self)
            m.addAction(_t("복제"), lambda: self.duplicate(q))
            a = m.addAction(_t("삭제"), lambda: self.delete_quant(q))
            a.setEnabled(len(self.main.quants) > 1)
            m.exec(e.globalPosition().toPoint())
            return
        self.select_quant(q)

    def select_quant(self, q):
        self.main.set_active_quant(q)

    def duplicate(self, q):
        c = quant.clone(q)
        self.main.quants.insert(self.main.quants.index(q) + 1, c)
        self.main.set_active_quant(c)

    def delete_quant(self, q):
        if len(self.main.quants) <= 1:
            return
        i = self.main.quants.index(q)
        self.main.quants.remove(q)
        self.main.set_active_quant(self.main.quants[min(i, len(self.main.quants) - 1)])

    def all_proteins(self) -> List[str]:
        names = []
        for d in self.main.loaded_docs():
            for r in d.analysis.rows:
                if r.name not in names and not (d.analysis.ladder_row and r.name == d.analysis.ladder_row):
                    names.append(r.name)
        return names

    def all_lane_names(self) -> List[str]:
        names = []
        for d in self.main.quant_docs() or self.main.loaded_docs():
            a, _ = self.main.basis_of(d)
            for lab in a.lane_labels:
                if lab not in names:
                    names.append(lab)
        return names

    def new_quant_popup(self):
        dlg = NewQuantDialog(self)
        dlg.move(self.new_btn.mapToGlobal(QtCore.QPoint(0, self.new_btn.height() + 4)))
        if dlg.exec() == QtWidgets.QDialog.Accepted:
            q = quant.new_quant(dlg.targets(), dlg.control(), dlg.ref())
            g = self.q().get("graph")
            q["graph"] = dict(self.main.graph_opts)
            q["graph"].update({"series": {}, "labels": {}, "texts": []})
            self.main.quants.append(q)
            self.main.set_active_quant(q)

    def _check_names(self):
        docs = self.main.quant_docs()
        if len(docs) < 2:
            self.warn.hide()
            return
        base = list(self.main.basis_of(docs[0])[0].lane_labels)
        msgs = []
        for d in docs[1:]:
            labs = self.main.basis_of(d)[0].lane_labels
            odd = [x for x in dict.fromkeys(labs) if x not in base]
            if odd:
                msgs.append((d, odd))
        if not msgs:
            self.warn.hide()
            return
        d, odd = msgs[0]
        k = self.main.doc_key(self.main.docs.index(d))
        self.warn_text.setText(_t("<b>⚠ {0} 레인 이름 {1}개가 {2}과 달라요</b><br>{3} → 그래프에서 따로 섭니다").format(
            k, len(odd), self.main.doc_key(self.main.docs.index(docs[0])), ", ".join(odd[:4])))
        self.warn.show()

    def match_names(self):
        docs = self.main.quant_docs()
        if len(docs) < 2:
            return
        dlg = LaneNameDialog(self, docs)
        if dlg.exec() == QtWidgets.QDialog.Accepted:
            for d, old, new in dlg.changes():
                a = d.analysis
                a.lane_labels = [new if x == old else x for x in a.lane_labels]
                a.named_lanes = [new if x == old else x for x in a.named_lanes]
            self.main.refresh_after_lane_names()

    # ------------------------------------------------------------------ centre
    def _build_center(self):
        box = QtWidgets.QWidget()
        box.setObjectName("hig_content")
        box.setAttribute(Qt.WA_StyledBackground, True)
        lay = QtWidgets.QVBoxLayout(box)
        lay.setContentsMargins(16, 12, 16, 12)
        lay.setSpacing(6)
        hb = QtWidgets.QHBoxLayout()
        t = QtWidgets.QLabel(_t("블롯"))
        t.setStyleSheet("font-size: 15px; font-weight: 800;")
        hb.addWidget(t)
        self.img_seg_host = QtWidgets.QHBoxLayout()
        hb.addLayout(self.img_seg_host)
        self.img_seg = None
        hb.addStretch(1)
        self.blot_hint = controls.hint(_t("박스를 누르면 빼기·넣기 · 단백질 이름을 누르면 Target / Control"))
        self.blot_hint.setWordWrap(False)
        hb.addWidget(self.blot_hint)
        lay.addLayout(hb)
        self.strip = BlotStrip(self)
        lay.addWidget(self.strip)
        hb = QtWidgets.QHBoxLayout()
        self.view_seg = controls.Segmented([("graph", _t("그래프")), ("table", _t("표"))], small=True)
        self.view_seg.changed.connect(self._show_view)
        hb.addWidget(self.view_seg)
        self.graph_sub = controls.hint("")
        self.graph_sub.setWordWrap(False)
        hb.addWidget(self.graph_sub, 1)
        lay.addLayout(hb)
        self.views = QtWidgets.QStackedWidget()
        g = QtWidgets.QWidget()
        gl = QtWidgets.QVBoxLayout(g)
        gl.setContentsMargins(0, 0, 0, 0)
        gl.setSpacing(3)
        self.aspect = AspectBox(self.main)
        gl.addWidget(self.aspect, 1)
        cap = QtWidgets.QHBoxLayout()
        self.cap_l = controls.hint("")
        self.cap_r = controls.hint("")
        self.cap_l.setWordWrap(False)
        self.cap_r.setWordWrap(False)
        cap.addWidget(self.cap_l)
        cap.addStretch(1)
        cap.addWidget(self.cap_r)
        gl.addLayout(cap)
        self.views.addWidget(g)
        t = QtWidgets.QWidget()
        tl = QtWidgets.QVBoxLayout(t)
        tl.setContentsMargins(0, 0, 0, 0)
        self.table = QtWidgets.QTableWidget(0, 0)
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QtWidgets.QAbstractItemView.SingleSelection)
        self.table.verticalHeader().setVisible(False)
        self.table.itemSelectionChanged.connect(self._table_pick)
        self.table.setMinimumHeight(60)
        tl.addWidget(self.table, 1)
        from .gui import PlotCanvas

        self.profile = PlotCanvas()
        self.profile.toolbar.hide()
        self.profile.setFixedHeight(100)
        self.profile_title = controls.hint(_t("행을 고르면 그 박스의 세로 프로파일이 보입니다"))
        tl.addWidget(self.profile_title)
        tl.addWidget(self.profile)
        self.views.addWidget(t)
        lay.addWidget(self.views, 1)
        return box

    def _show_view(self, key):
        self.views.setCurrentIndex(0 if key == "graph" else 1)
        if key == "table":
            self.fill_table()

    def view_doc(self):
        docs = self.main.loaded_docs()
        d = next((x for x in docs if x.uid == self._view_uid), None)
        if d is None:
            qd = self.main.quant_docs()
            d = qd[0] if qd else (docs[0] if docs else None)
        return d

    def fill_img_seg(self):
        docs = self.main.loaded_docs()
        keys = [(d.uid, self.main.doc_key(self.main.docs.index(d))) for d in docs]
        if self.img_seg is None or list(self.img_seg.buttons) != [k for k, _ in keys] or \
                [b.text() for b in self.img_seg.buttons.values()] != [t for _, t in keys]:
            if self.img_seg is not None:
                self.img_seg.setParent(None)
                self.img_seg.deleteLater()
            self.img_seg = controls.Segmented(keys, small=True)
            self.img_seg.changed.connect(self._pick_image)
            self.img_seg_host.addWidget(self.img_seg)
            self.img_seg.setVisible(len(keys) > 1)
        d = self.view_doc()
        if d is not None:
            self.img_seg.set_value(d.uid)

    def _pick_image(self, uid):
        self._view_uid = uid
        self.strip.set_doc(self.view_doc())

    # ------------------------------------------------------------------ inspector
    def _build_inspector(self):
        pane = QtWidgets.QWidget()
        pane.setObjectName("hig_inspector")
        pane.setAttribute(Qt.WA_StyledBackground, True)
        pl = QtWidgets.QVBoxLayout(pane)
        pl.setContentsMargins(12, 12, 4, 10)
        self.insp_seg = controls.Segmented([("calc", _t("계산")), ("look", _t("그래프 모양"))])
        for b in self.insp_seg.buttons.values():
            b.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed)
        self.insp_seg.changed.connect(lambda k: self.insp_stack.setCurrentIndex(0 if k == "calc" else 1))
        hb = QtWidgets.QHBoxLayout()
        hb.setContentsMargins(0, 0, 8, 0)
        hb.addWidget(self.insp_seg, 1)
        pl.addLayout(hb)
        self.insp_stack = QtWidgets.QStackedWidget()
        self.insp_stack.addWidget(self._scroll(self._build_calc()))
        self.insp_stack.addWidget(self._scroll(self._build_look()))
        pl.addWidget(self.insp_stack, 1)
        pane.setFixedWidth(theme.INSPECTOR_W)
        for i in range(self.insp_stack.count()):
            page = self.insp_stack.widget(i).widget()
            theme.unify(page)
            for lay in page.findChildren(QtWidgets.QFormLayout):
                lay.setRowWrapPolicy(QtWidgets.QFormLayout.WrapLongRows)
            for g in page.findChildren(QtWidgets.QGroupBox):
                g.setMinimumWidth(1)
        return pane

    @staticmethod
    def _scroll(w):
        sc = QtWidgets.QScrollArea()
        sc.setWidgetResizable(True)
        sc.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        sc.setFrameShape(QtWidgets.QFrame.NoFrame)
        sc.setWidget(w)
        return sc

    def _build_calc(self):
        w = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(w)
        lay.setContentsMargins(0, 4, 8, 0)
        lay.setSpacing(10)
        g, f = controls.card(_t("무엇을"))
        self.target_host = QtWidgets.QWidget()
        self.target_flow = FlowLayout(self.target_host)
        self.target_lab = QtWidgets.QLabel("Target")
        f.addRow(self.target_lab)
        f.addRow(self.target_host)
        self.ctrl_cb = QtWidgets.QComboBox()
        self.ctrl_cb.activated.connect(self._ctrl_picked)
        self.ctrl_lab = QtWidgets.QLabel(_t("÷ Control (로딩)"))
        f.addRow(self.ctrl_lab, self.ctrl_cb)
        self.pair_cb = QtWidgets.QComboBox()
        self.pair_cb.activated.connect(self._pair_picked)
        f.addRow(_t("짝짓기"), self.pair_cb)
        lay.addWidget(g)
        g, f = controls.card(_t("기준과 반복"))
        self.ref_cb = QtWidgets.QComboBox()
        self.ref_cb.activated.connect(self._ref_picked)
        f.addRow(_t("1.0 기준"), self.ref_cb)
        hb = QtWidgets.QHBoxLayout()
        self.n_lab = controls.hint("")
        self.n_lab.setWordWrap(False)
        hb.addStretch(1)
        hb.addWidget(self.n_lab)
        self.pool_cb = QtWidgets.QComboBox()
        self.pool_cb.addItem(_t("묶어서 평균"), True)
        self.pool_cb.addItem(_t("레인마다 따로"), False)
        self.pool_cb.activated.connect(lambda _=None: self.main.set_graph_opt("by_condition", bool(self.pool_cb.currentData())))
        hb.addWidget(self.pool_cb)
        f.addRow(_t("같은 이름 레인"), hb)
        self.ex_host = QtWidgets.QWidget()
        self.ex_flow = FlowLayout(self.ex_host)
        f.addRow(QtWidgets.QLabel(_t("뺀 박스")))
        f.addRow(self.ex_host)
        lay.addWidget(g)
        # the formula, always shown and editable
        g = QtWidgets.QGroupBox(_t("수식"))
        gl = QtWidgets.QVBoxLayout(g)
        gl.setContentsMargins(12, 8, 12, 10)
        self.back_btn = _link(_t("Target ÷ Control로 되돌리기"), self.back_to_ratio)
        gl.addWidget(self.back_btn, 0, Qt.AlignRight)
        self.ffield = FormulaField()
        self.ffield.key_of = self.key_of
        self.ffield.edited.connect(self._formula_edited)
        self.ffield.focus_changed = lambda on: self.keys.setVisible(True)
        gl.addWidget(self.ffield)
        self.fmsg = QtWidgets.QLabel()
        self.fmsg.setWordWrap(True)
        gl.addWidget(self.fmsg)
        self.keys = QtWidgets.QWidget()
        kf = FlowLayout(self.keys, 5)
        pb = self._key(_t("단백질") + " ⌄")
        pb.setPopupMode(QtWidgets.QToolButton.InstantPopup)
        self.term_menu = QtWidgets.QMenu(pb)
        self.term_menu.aboutToShow.connect(self._fill_term_menu)
        pb.setMenu(self.term_menu)
        kf.addWidget(pb)
        for txt, tok in (("(", [("(",)]), (")", [(")",)]), ("+", [("o", "+")]), ("−", [("o", "−")]),
                         ("×", [("o", "×")]), ("÷", [("o", "÷")]), ("x²", [("o", "^"), ("n", "2")])):
            b = self._key(txt)
            b.clicked.connect(lambda _=None, tok=tok: self._insert(tok))
            kf.addWidget(b)
        b = self._key("123")
        b.setToolTip(_t("숫자 넣기 (키보드로 바로 쳐도 됩니다)"))
        b.clicked.connect(self._insert_number)
        kf.addWidget(b)
        fb = self._key("ƒ ⌄")
        fb.setPopupMode(QtWidgets.QToolButton.InstantPopup)
        fm = QtWidgets.QMenu(fb)
        for fn in quant.FUNCS:
            fm.addAction(f"{fn}( )", lambda fn=fn: self._insert([("f", fn), ("(",)]))
        fb.setMenu(fm)
        kf.addWidget(fb)
        b = self._key("⌫")
        b.clicked.connect(lambda: (self.ffield.setFocus(), self.ffield.backspace()))
        kf.addWidget(b)
        gl.addWidget(self.keys)
        self.fhint = controls.hint("")
        gl.addWidget(self.fhint)
        lay.addWidget(g)
        lay.addStretch(1)
        return w

    def _key(self, text):
        b = QtWidgets.QToolButton()
        b.setText(text)
        b.setFocusPolicy(Qt.NoFocus)
        b.setMinimumSize(30, 28)
        b.setStyleSheet(f"QToolButton {{ background: {_tok('region-box')}; border: 1px solid rgba(0,0,0,0.14); border-radius: 7px;"
                        " font-weight: 700; font-size: 13px; padding: 0 7px; } QToolButton::menu-indicator { image: none; }")
        return b

    def _build_look(self):
        w = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(w)
        lay.setContentsMargins(0, 4, 8, 0)
        lay.setSpacing(10)
        main = self.main
        self._look = {}
        g, f = controls.card(_t("그래프"))
        kind = controls.Segmented([("bar_points", _t("막대+점")), ("bars", _t("막대")), ("points_mean", _t("점"))], small=True)
        kind.changed.connect(lambda v: main.set_graph_opt("kind", v))
        f.addRow(_t("종류"), kind)
        self._look["kind"] = kind
        err = controls.Segmented([("sd", "SD"), ("sem", "SEM")], small=True)
        err.changed.connect(lambda v: main.set_graph_opt("err", v))
        f.addRow(_t("오차 막대"), err)
        self._look["err"] = err
        from . import prefs

        col = QtWidgets.QComboBox()
        for k, t in prefs.COLOR_SCHEMES:
            col.addItem(t, k)
        col.activated.connect(lambda _=None: main.set_graph_opt("colors", col.currentData()))
        f.addRow(_t("색"), col)
        self._look["colors"] = col
        for key, label in (("y0", _t("Y축 0부터")), ("split_images", _t("이미지마다 따로")), ("legend", _t("범례"))):
            sw = controls.switch("", False)
            sw.toggled.connect(lambda on, key=key: main.set_graph_opt(key, on))
            f.addRow(label, sw)
            self._look[key] = sw
        lay.addWidget(g)
        g, f = controls.card(_t("축과 글자"))
        yt = QtWidgets.QLineEdit()
        yt.setPlaceholderText(_t("자동"))
        yt.editingFinished.connect(lambda: main.set_graph_opt("y_title", yt.text().strip()))
        f.addRow(_t("Y축 이름"), yt)
        self._look["y_title"] = yt
        tt = QtWidgets.QLineEdit()
        tt.setPlaceholderText(_t("제목 없음"))
        tt.editingFinished.connect(lambda: main.set_graph_opt("title", tt.text().strip()))
        f.addRow(_t("제목"), tt)
        self._look["title"] = tt
        self.ymin, self.ymax = QtWidgets.QDoubleSpinBox(), QtWidgets.QDoubleSpinBox()
        for sp in (self.ymin, self.ymax):
            sp.setRange(-1e9, 1e9)
            sp.setDecimals(2)
            sp.setFixedWidth(76)
            theme.plain_number(sp)
        self.yauto = controls.switch("", True)
        f.addRow(_t("Y 범위 자동"), self.yauto)
        hb = QtWidgets.QHBoxLayout()
        hb.addStretch(1)
        hb.addWidget(self.ymin)
        hb.addWidget(QtWidgets.QLabel("–"))
        hb.addWidget(self.ymax)

        def yset(*_):
            on = self.yauto.isChecked()
            self.ymin.setEnabled(not on)
            self.ymax.setEnabled(not on)
            main.graph_opts["y_min"] = None if on else self.ymin.value()
            main.graph_opts["y_max"] = None if on else self.ymax.value()
            main.replot()
        self.yauto.toggled.connect(yset)
        self.ymin.valueChanged.connect(yset)
        self.ymax.valueChanged.connect(yset)
        f.addRow(_t("Y 최소 – 최대"), hb)
        xr = controls.Segmented([("auto", _t("자동")), ("0", "0°"), ("45", "45°"), ("90", "90°")], small=True)
        xr.changed.connect(lambda v: main.set_graph_opt("x_rot", v if v == "auto" else int(v)))
        f.addRow(_t("X 글자 기울기"), xr)
        self._look["x_rot"] = xr
        fc = QtWidgets.QComboBox()
        fc.setEditable(True)
        fc.addItems(["Arial", "Helvetica", "Helvetica Neue", "Times New Roman"])
        fc.currentTextChanged.connect(lambda t: main.set_graph_opt("font", t))
        f.addRow(_t("글꼴"), fc)
        self._look["font"] = fc
        fs = QtWidgets.QDoubleSpinBox()
        fs.setRange(4, 40)
        fs.setSingleStep(0.5)
        fs.setSuffix(" pt")
        fs.valueChanged.connect(self._font_size)
        f.addRow(_t("글자 크기"), fs)
        self._look["label_size"] = fs
        bold = controls.switch("", True)
        bold.toggled.connect(lambda on: main.set_graph_opt("bold", on))
        f.addRow(_t("굵게"), bold)
        self._look["bold"] = bold
        lay.addWidget(g)
        g, f = controls.card(_t("내보낼 크기"))
        hb = QtWidgets.QHBoxLayout()
        self.size_w, self.size_h = QtWidgets.QSpinBox(), QtWidgets.QSpinBox()
        for sp in (self.size_w, self.size_h):
            sp.setRange(20, 400)
            sp.setSingleStep(5)
            sp.setFixedWidth(64)
            theme.plain_number(sp)
            sp.valueChanged.connect(self._size_changed)
        hb.addStretch(1)
        hb.addWidget(self.size_w)
        hb.addWidget(QtWidgets.QLabel("×"))
        hb.addWidget(self.size_h)
        hb.addWidget(QtWidgets.QLabel("mm"))
        f.addRow(_t("크기"), hb)
        lay.addWidget(g)
        g, f = controls.card(_t("그래프 영역"))
        self.area_auto = controls.switch("", True)
        self.area_auto.toggled.connect(self._area_auto)
        f.addRow(_t("자동 맞춤"), self.area_auto)
        self.margin_sp = []
        for label in (_t("왼쪽 여백"), _t("아래 여백"), _t("오른쪽 여백"), _t("위 여백")):
            sp = QtWidgets.QDoubleSpinBox()
            sp.setRange(0, 60)
            sp.setDecimals(1)
            sp.setSingleStep(1)
            sp.setSuffix(" %")
            sp.setFixedWidth(76)
            theme.plain_number(sp)
            sp.valueChanged.connect(self._margins_changed)
            f.addRow(label, sp)
            self.margin_sp.append(sp)
        lay.addWidget(g)
        b = _link("＋ " + _t("글자 상자"), lambda: (main.add_text_box(), main.replot()))
        lay.addWidget(b)
        lay.addWidget(controls.hint(_t("그래프의 막대를 누르면 색·점 모양·범례 이름을 바꿉니다. 제목·범례·글자 상자는 끌어서 옮기고 더블클릭으로 고칩니다.")))
        lay.addStretch(1)
        return w

    def _area_auto(self, on):
        """Auto off: start from where the axes are now, then each margin is set by hand."""
        if on:
            self.main.graph_opts["margins"] = None
        else:
            ax = getattr(self.main, "_graph_ax", None)
            p = ax.get_position() if ax is not None else None
            mg = [p.x0, p.y0, 1 - p.x1, 1 - p.y1] if p is not None else [0.15, 0.2, 0.05, 0.05]
            self.main.graph_opts["margins"] = [round(v * 100, 1) for v in mg]
        self._sync_margins()
        self.main.replot()

    def _margins_changed(self, *_):
        if self._building or self.area_auto.isChecked():
            return
        self.main.graph_opts["margins"] = [sp.value() for sp in self.margin_sp]
        self.main.replot()

    def _sync_margins(self):
        mg = self.main.graph_opts.get("margins")
        self.area_auto.blockSignals(True)
        self.area_auto.setChecked(not mg)
        self.area_auto.blockSignals(False)
        for sp, v in zip(self.margin_sp, mg or [0, 0, 0, 0]):
            sp.blockSignals(True)
            sp.setValue(float(v))
            sp.setEnabled(bool(mg))
            sp.blockSignals(False)

    def _font_size(self, v):
        o = self.main.graph_opts
        base = float(o.get("label_size") or self.main.prefs["graph"].get("label_size", 12))
        k = v / base if base else 1
        for key in ("tick_size", "legend_size", "title_size"):
            o[key] = round(float(o.get(key) or self.main.prefs["graph"].get(key, 12)) * k, 1)
        self.main.set_graph_opt("label_size", float(v))

    def _size_changed(self, *_):
        if self._building:
            return
        self.main.graph_opts["size_mm"] = [self.size_w.value(), self.size_h.value()]
        self.aspect.fit()
        self.refresh_captions()

    def sync_look(self):
        o = self.main.graph_opts
        gp = self.main.prefs["graph"]
        self._building = True
        try:
            for key, w in self._look.items():
                v = o.get(key, gp.get(key))
                w.blockSignals(True)
                if isinstance(w, controls.Segmented):
                    w.set_value(str(v) if key == "x_rot" else v)
                elif isinstance(w, QtWidgets.QComboBox):
                    if w.isEditable():
                        w.setCurrentText(v or "Arial")
                    else:
                        w.setCurrentIndex(max(0, w.findData(v)))
                elif isinstance(w, QtWidgets.QCheckBox):
                    w.setChecked(bool(v if v is not None else (key != "split_images")))
                elif isinstance(w, QtWidgets.QLineEdit):
                    w.setText(v or "")
                elif isinstance(w, QtWidgets.QDoubleSpinBox):
                    w.setValue(float(v or 12))
                w.blockSignals(False)
            for sp, key in ((self.ymin, "y_min"), (self.ymax, "y_max")):
                sp.blockSignals(True)
                sp.setValue(float(o.get(key) or 0))
                sp.blockSignals(False)
            self.yauto.blockSignals(True)
            self.yauto.setChecked(o.get("y_min") is None and o.get("y_max") is None)
            self.yauto.blockSignals(False)
            self.ymin.setEnabled(not self.yauto.isChecked())
            self.ymax.setEnabled(not self.yauto.isChecked())
            w_mm, h_mm = o.get("size_mm") or [90, 60]
            self.size_w.setValue(int(w_mm))
            self.size_h.setValue(int(h_mm))
            self.pool_cb.setCurrentIndex(0 if o.get("by_condition", True) else 1)
            self._sync_margins()
        finally:
            self._building = False
        self.aspect.fit()

    # ------------------------------------------------------------------ calc page
    def fill_calc(self):
        q = self.q()
        fm = quant.is_formula(q)
        while self.target_flow.count():
            w = self.target_flow.takeAt(0).widget()
            if w:
                w.deleteLater()
        self.target_lab.setText(_t("Target · Control — 수식으로 정함") if fm else "Target")
        self.target_host.setVisible(not fm)
        self.ctrl_lab.setVisible(not fm)
        self.ctrl_cb.setVisible(not fm)
        if not fm:
            for t in q.get("targets") or []:
                self.target_flow.addWidget(pill(t, BLUE, closable=True, on_close=lambda _=None, t=t: self.set_role(t, "N")))
            add = pill("＋", "rgba(118,118,128,0.16)", fg=_tok("label"))
            add.setPopupMode(QtWidgets.QToolButton.InstantPopup)
            m = QtWidgets.QMenu(add)
            for n in self.all_proteins():
                if n not in (q.get("targets") or []) and n != q.get("control"):
                    m.addAction(n, lambda n=n: self.set_role(n, "T"))
            add.setMenu(m)
            add.setStyleSheet(add.styleSheet() + " QToolButton::menu-indicator { image: none; }")
            self.target_flow.addWidget(add)
        self.target_host.updateGeometry()
        self.target_lab.setEnabled(not fm)
        cb = self.ctrl_cb
        cb.clear()
        if fm:
            cb.addItem(_t("수식으로 정함"), None)
        else:
            cb.addItem(_t("나누지 않음 (Net)"), "")
            for n in self.all_proteins():
                cb.addItem(n, n)
            cb.setCurrentIndex(max(0, cb.findData(q.get("control") or "")))
        pc = self.pair_cb
        pc.clear()
        pc.addItem(_t("같은 레인끼리"), "")
        names = []
        for d in self.main.loaded_docs():
            for gset in d.analysis.groupings:
                if gset["name"] not in names:
                    names.append(gset["name"])
        for n in names:
            pc.addItem(_t("묶음 세트 '{0}'").format(n), n)
        pc.addItem(_t("묶음 세트 편집…"), "__edit__")
        cur = next((d.basis for d in self.main.quant_docs() if d.basis), "")
        pc.setCurrentIndex(max(0, pc.findData(cur or "")))
        rc = self.ref_cb
        rc.clear()
        rc.addItem(_t("나누지 않음"), None)
        for n in self.all_lane_names():
            rc.addItem(n, n)
        rc.setCurrentIndex(max(0, rc.findData(q.get("ref"))))
        # left-out boxes
        while self.ex_flow.count():
            w = self.ex_flow.takeAt(0).widget()
            if w:
                w.deleteLater()
        ex = q.get("exclude") or []
        if not ex:
            lab = controls.hint(_t("없음 · 블롯에서 박스를 눌러 빼기"))
            self.ex_flow.addWidget(lab)
        for uid, row, lane in ex:
            d = next((x for x in self.main.docs if x.uid == uid), None)
            if d is None:
                continue
            lab = d.analysis.lane_labels[lane] if lane < len(d.analysis.lane_labels) else f"L{lane + 1}"
            text = f"{self.key_of(uid)} · {lab} · {row}"
            self.ex_flow.addWidget(pill(text, "rgba(215,0,21,0.10)", fg=RED, closable=True,
                                        on_close=lambda _=None, k=(uid, row, lane): self.toggle_box(*k)))
        self.ex_host.updateGeometry()
        # formula
        self.back_btn.setVisible(fm)
        toks = q["tokens"] if fm else quant.default_tokens(q)
        if not self.ffield.hasFocus() or list(self.ffield.tokens) != list(toks):
            self.ffield.set_tokens(toks, fm)
        self.keys.setVisible(fm or self.ffield.hasFocus())
        self.fhint.setText(_t("블롯의 단백질 이름을 누르거나 [단백질 ⌄]에서 고르면 커서 자리에 들어갑니다. 괄호는 짝끼리 함께 강조됩니다.") if fm
                           else _t("Target·Control을 고르면 이 수식이 바뀝니다. 눌러서 직접 고칠 수 있어요."))
        if not fm and len(q.get("targets") or []) > 1:
            self.fhint.setText(_t("Target마다 같은 식으로 따로 계산해요 ({0}). 눌러서 직접 고칠 수 있어요.").format(", ".join(q["targets"])))
        self.fill_formula_msg()

    def fill_formula_msg(self):
        q = self.q()
        msgs = self.main.__dict__.get("_quant_msgs") or []
        prob = quant.bracket_problem(q.get("tokens")) if quant.is_formula(q) else None
        self.ffield.error_at = prob[0] if prob else None
        self.ffield.update()
        warn = self._lane_warnings()
        if prob:
            self.fmsg.setText("⚠ " + prob[1])
            self.fmsg.setStyleSheet(f"color: {RED}; font-size: 12px;")
        elif msgs:
            self.fmsg.setText("⚠ " + " · ".join(dict.fromkeys(msgs)))
            self.fmsg.setStyleSheet(f"color: {RED}; font-size: 12px;")
        elif warn:
            self.fmsg.setText(warn)
            self.fmsg.setStyleSheet("color: #c25e00; font-size: 12px;")
        elif quant.is_formula(q):
            n = sum(len(v["labels"]) for v in (self.main.__dict__.get("_quant_detail") or {}).values())
            manual = any(True for _ in (q.get("lane_maps") or {}))
            self.fmsg.setText("✓ " + (_t("레인 {0}개 계산").format(n)) + (_t(" · 다른 이미지 레인은 직접 맞춤") if manual else ""))
            self.fmsg.setStyleSheet(f"color: {_tok('green')}; font-size: 12px;")
        else:
            self.fmsg.setText("")
        self.fmsg.setVisible(bool(self.fmsg.text()))

    def _lane_warnings(self) -> str:
        q = self.q()
        if not quant.is_formula(q):
            return ""
        det = self.main.__dict__.get("_quant_detail") or {}
        for buid, dd in det.items():
            for lab, kind, vec, how, other, m in dd["terms"]:
                if other and how == "differ":
                    b = next(x for x in self.main.docs if x.uid == buid)
                    o = next(x for x in self.main.docs if x.uid == other)
                    empty = sum(1 for j in m if j is None)
                    return _t("⚠ {0}은 레인 {1}개, {2}은 {3}개 · 첫째 레인부터 맞춰 넣었어요 (빈칸 {4}개)").format(
                        self.key_of(other), o.analysis.n_lanes, self.key_of(buid), b.analysis.n_lanes, empty)
        return ""

    def _formula_edited(self, tokens):
        q = self.q()
        was = quant.is_formula(q)
        if not was and tokens == quant.default_tokens(q):
            return
        q["auto"] = False
        q["tokens"] = [tuple(t) for t in tokens] or [("n", "")][:0]
        if not q["tokens"]:
            q["tokens"] = []
            q["_empty_formula"] = True
        self.changed()
        self._maybe_warn_lanes()

    def _insert(self, toks):
        self.ffield.setFocus()
        q = self.q()
        if not quant.is_formula(q) and self.ffield.tokens == quant.default_tokens(q):
            self.ffield.cursor = len(self.ffield.tokens)
        self.ffield.insert(toks)

    def _insert_number(self):
        v, ok = QtWidgets.QInputDialog.getDouble(self, _t("숫자"), _t("숫자:"), 1.0, -1e12, 1e12, 4)
        if ok:
            self._insert([("n", f"{v:g}")])

    def _fill_term_menu(self):
        m = self.term_menu
        m.clear()
        h = m.addAction(_t("이미지마다 (체크한 이미지 각각에서 계산)"))
        h.setEnabled(False)
        for n in self.all_proteins():
            m.addAction(n, lambda n=n: self._insert([("t", "", n)]))
        base = self.view_doc()
        for k, d in enumerate(self.main.docs):
            if d.raw is None:
                continue
            m.addSeparator()
            how = ""
            if base is not None and d is not base:
                _, how = quant.lane_map(base, d, self.q())
            note = {"self": _t("지금 보는 이미지"), "link": _t("🔗 연결됨"), "same": _t("레인 수 같음"),
                    "differ": _t("⚠ 레인 수가 달라요"), "manual": _t("직접 맞춤"), "": ""}[how or ("self" if d is base else "")]
            h = m.addAction(f"{self.main.doc_key(k)} · {d.name} — " + _t("레인 {0}").format(d.analysis.n_lanes) + (f" · {note}" if note else ""))
            h.setEnabled(False)
            for r in d.analysis.rows:
                if d.analysis.ladder_row and r.name == d.analysis.ladder_row:
                    continue
                m.addAction(f"   {r.name}", lambda d=d, n=r.name: self._insert([("t", d.uid, n)]))

    def _maybe_warn_lanes(self):
        """A term of another image whose lanes are not linked and differ in number: say so once."""
        q = self.q()
        warned = q.setdefault("_warned", set())
        det = self.main.__dict__.get("_quant_detail") or {}
        for buid, dd in det.items():
            for lab, kind, vec, how, other, m in dd["terms"]:
                if other and how == "differ" and (buid, other) not in warned:
                    warned.add((buid, other))
                    b = next(x for x in self.main.docs if x.uid == buid)
                    o = next(x for x in self.main.docs if x.uid == other)
                    LaneWarnDialog(self, b, o, m).exec()
                    return

    def back_to_ratio(self):
        q = self.q()
        q["tokens"] = None
        self.changed()

    def set_role(self, name, role):
        q = self.q()
        q["auto"] = False  # chosen here: no longer follows the roles of the main window
        if quant.is_formula(q) and role in ("T", "C"):
            q["tokens"] = None
        tg = [t for t in (q.get("targets") or []) if t != name]
        if role == "T":
            tg.append(name)
            if q.get("control") == name:
                q["control"] = ""
        elif role == "C":
            q["control"] = name
        elif q.get("control") == name:
            q["control"] = ""
        q["targets"] = tg
        self.changed()

    def _ctrl_picked(self, *_):
        v = self.ctrl_cb.currentData()
        if v is None:
            return
        self.set_role(v, "C") if v else (self.q().update(control="", auto=False), self.changed())

    def _pair_picked(self, *_):
        v = self.pair_cb.currentData()
        if v == "__edit__":
            self.main.edit_groupings()
            self.fill_calc()
            return
        for d in self.main.loaded_docs():
            d.basis = v if v and core.grouping(d.analysis, v) is not None else ""
        self.changed()

    def _ref_picked(self, *_):
        self.q().update(ref=self.ref_cb.currentData(), auto=False)
        self.changed()

    def toggle_box(self, uid, row, lane):
        quant.toggle_exclude(self.q(), uid, row, lane)
        self.changed()

    # ------------------------------------------------------------------ blot clicks
    def box_menu(self, d, b, gpos):
        q = self.q()
        a = d.analysis
        name = a.rows[b.row].name
        lab = a.lane_labels[b.lane] if b.lane < len(a.lane_labels) else f"L{b.lane + 1}"
        m = QtWidgets.QMenu(self)
        h = m.addAction(f"{self.key_of(d.uid)} · {lab} · {name}")
        h.setEnabled(False)
        role = self.strip.role_of(name)
        if role != "N":
            ex = quant.excluded(q, d.uid, name, b.lane)
            m.addAction(_t("이 박스 다시 넣기") if ex else _t("이 박스 빼기"), lambda: self.toggle_box(d.uid, name, b.lane))
            used = [r.name for r in a.rows if self.strip.role_of(r.name) != "N"]
            all_out = all(quant.excluded(q, d.uid, n, b.lane) for n in used)
            m.addAction(_t("이 레인 전체 다시 넣기") if all_out else _t("이 레인 전체 빼기"),
                        lambda: self._toggle_lane(d, b.lane, used, all_out))
        else:
            m.addAction(_t("Target으로 (그래프에 추가)"), lambda: self.set_role(name, "T"))
            m.addAction(_t("Control로 (나누는 값)"), lambda: self.set_role(name, "C"))
        m.addSeparator()
        m.addAction(_t("이 레인 이름을 1.0 기준으로"), lambda: self._set_ref(lab))
        m.addAction(_t("밴드 값·프로파일 보기"), lambda: self.show_box(d, name, b.lane))
        m.exec(gpos)

    def _toggle_lane(self, d, lane, names, back):
        q = self.q()
        for n in names:
            if quant.excluded(q, d.uid, n, lane) == back:
                quant.toggle_exclude(q, d.uid, n, lane)
        self.changed()

    def _set_ref(self, lab):
        self.q().update(ref=lab, auto=False)
        self.changed()

    def lane_menu(self, d, lane, gpos):
        a = d.analysis
        lab = a.lane_labels[lane] if lane < len(a.lane_labels) else f"L{lane + 1}"
        m = QtWidgets.QMenu(self)
        m.addAction(_t("'{0}'을 1.0 기준으로").format(lab), lambda: self._set_ref(lab))
        if self.q().get("ref"):
            m.addAction(_t("1.0 기준 없이 (나누지 않음)"), lambda: self._set_ref(None))
        m.exec(gpos)

    def protein_menu(self, d, name, gpos):
        m = QtWidgets.QMenu(self)
        h = m.addAction(name)
        h.setEnabled(False)
        m.addAction(_t("수식에 넣기 (이미지마다)"), lambda: self._insert([("t", "", name)]))
        m.addAction(_t("수식에 넣기 ({0}의 값만)").format(self.key_of(d.uid)), lambda: self._insert([("t", d.uid, name)]))
        m.addSeparator()
        m.addAction(_t("Target으로 (그래프에 추가)"), lambda: self.set_role(name, "T"))
        m.addAction(_t("Control로 (나누는 값)"), lambda: self.set_role(name, "C"))
        m.addAction(_t("안 씀"), lambda: self.set_role(name, "N"))
        m.exec(gpos)

    def move_cell(self, d, ti, i0, i1):
        """Value table: the cell of another image under lane i0 goes under lane i1 (swap)."""
        det = (self.main.__dict__.get("_quant_detail") or {}).get(d.uid)
        if not det:
            return
        lab, kind, vec, how, other, m = det["terms"][ti]
        m = list(m)
        if i1 is None:
            m[i0] = None
        else:
            m[i0], m[i1] = m[i1], m[i0]
        q = self.q()
        q.setdefault("lane_maps", {})[f"{d.uid}>{other}"] = m
        self.changed()

    def reset_map(self, d, ti):
        det = (self.main.__dict__.get("_quant_detail") or {}).get(d.uid)
        if not det:
            return
        other = det["terms"][ti][4]
        self.q().get("lane_maps", {}).pop(f"{d.uid}>{other}", None)
        self.changed()

    def show_box(self, d, name, lane):
        self.view_seg.set_value("table", emit=True)
        for r in range(self.table.rowCount()):
            pick = self._table_rows[r] if r < len(self._table_rows) else None
            if pick and pick[0] == d.uid and pick[2] == lane:
                self.table.selectRow(r)
                break

    # ------------------------------------------------------------------ table
    def fill_table(self):
        det = self.main.__dict__.get("_quant_detail") or {}
        q = self.q()
        term_labels = []
        for dd in det.values():
            for t in dd["terms"]:
                lab = t[0] + " Net"
                if lab not in term_labels:
                    term_labels.append(lab)
        ref = q.get("ref")
        header = [_t("이미지"), _t("레인"), _t("항목")] + term_labels + [_t("계산값"), "{0}=1".format(ref) if ref else _t("값"), _t("씀")]
        rows, picks = [], []
        for d in self.main.docs:
            dd = det.get(d.uid)
            if not dd:
                continue
            for s, vals in dd["rel"].items():
                raw = dd["raw"][s]
                for i, lab in enumerate(dd["labels"]):
                    tv = {t[0] + " Net": t[2] for t in dd["terms"]}
                    first = next((t[0] for t in dd["terms"] if not t[4]), None)
                    row = [self.key_of(d.uid), lab, s] + [fmt(tv[k][i]) if k in tv and i < len(tv[k]) else "" for k in term_labels]
                    row += [fmt(raw[i]) if i < len(raw) else "", f"{vals[i]:.3f}" if i < len(vals) and np.isfinite(vals[i]) else "—",
                            "✓" if i < len(vals) and np.isfinite(vals[i]) else "—"]
                    rows.append(row)
                    first_name = first.split(" ")[-1] if first else None
                    picks.append((d.uid, first_name, i))
        t = self.table
        t.blockSignals(True)
        t.clear()
        t.setColumnCount(len(header))
        t.setHorizontalHeaderLabels(header)
        t.setRowCount(len(rows))
        for r, row in enumerate(rows):
            for c, x in enumerate(row):
                it = QtWidgets.QTableWidgetItem(str(x))
                if c >= 3:
                    it.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
                t.setItem(r, c, it)
        t.blockSignals(False)
        t.resizeColumnsToContents()
        self._table_rows = picks

    def _table_pick(self):
        rows = sorted({i.row() for i in self.table.selectedIndexes()})
        if not rows or rows[0] >= len(getattr(self, "_table_rows", [])):
            return
        uid, name, lane = self._table_rows[rows[0]]
        d = next((x for x in self.main.docs if x.uid == uid), None)
        if d is None:
            return
        if self.strip.doc is not d:
            self._view_uid = uid
            self.fill_img_seg()
            self.strip.set_doc(d)
        self.strip.hl = (name, lane)
        self.strip.update()
        a = d.analysis
        ri = next((i for i, r in enumerate(a.rows) if r.name == name), None)
        b = next((b for b in a.bands if b.row == ri and b.lane == lane), None)
        fig = self.profile.fig
        fig.clear()
        corr = self.main.get_corrected(d)
        if b is not None and corr is not None:
            prof = core.lane_profile(corr, a, b)
            h = a.rows[b.row].height
            ax = fig.add_subplot(111)
            ax.plot(prof, color="k", lw=1)
            ax.axvspan(h, 2 * h, color=BLUE, alpha=0.15)
            ax.tick_params(labelsize=7)
            fig.tight_layout(pad=0.3)
            lab = a.lane_labels[lane] if lane < len(a.lane_labels) else ""
            self.profile_title.setText(_t("{0} · {1} · {2} 박스 세로 프로파일").format(self.key_of(uid), lab, name))
        self.profile.canvas.draw_idle()

    # ------------------------------------------------------------------ refresh
    def refresh(self):
        """After the results were calculated again (main.recompute_results)."""
        if not hasattr(self, "strip"):
            return
        q = self.q()
        self.fill_side()
        self.fill_img_seg()
        self.strip.set_doc(self.view_doc())
        self.fill_calc()
        n_img = len(self.main.quant_docs())
        self.sub.setText(f"{quant.name_of(q, self.key_of)} · " + _t("이미지 {0}개").format(n_img))
        self.refresh_captions()
        if self.views.currentIndex() == 1:
            self.fill_table()

    def refresh_captions(self):
        o = self.main.graph_opts
        w_mm, h_mm = o.get("size_mm") or [90, 60]
        self.cap_l.setText(_t("내보낼 때와 같은 비율 · {0} × {1} mm").format(int(w_mm), int(h_mm)))
        err = "SEM" if o.get("err") == "sem" else "SD"
        kind = o.get("kind", "bar_points")
        self.cap_r.setText((_t("선 = 평균 · 오차 = {0} · 점 = 레인 하나") if kind == "points_mean" else
                            _t("막대 = 평균 · 오차 = {0} · 점 = 레인 하나")).format(err))
        pooled = getattr(self.main, "_pooled", [])
        n_l = sum(len(lab) for _, res, lab in pooled if res)
        xl, data = self.main.graph_xy()
        reps = [len(v) for _, groups in data for v in groups if len(v)]
        self.graph_sub.setText(_t("{0} · 이미지 {1}개 · 레인 {2}개 → 조건 {3}개").format(
            quant.name_of(self.q(), self.key_of), len([1 for _, r, _ in pooled if r]), n_l, len(xl)))
        if reps:
            self.n_lab.setText(f"n = {min(reps)}" + (f"–{max(reps)}" if max(reps) != min(reps) else ""))
        else:
            self.n_lab.setText("")

    # ------------------------------------------------------------------ old API
    def page(self) -> str:
        return "quant"

    def show_page(self, key: Optional[str] = None):
        if key in ("bands",):
            self.view_seg.set_value("table", emit=True)
        self.main.recompute_results()
        self.sync_look()
        self.show()
        self.raise_()
        self.activateWindow()
        self.refresh()

    def remeasure(self):
        for d in self.main.loaded_docs():
            self.main.measure_doc(d)
        self.main.recompute_results()
        self.main.recompute_multi()
        self.main.statusBar().showMessage(_t("열린 모든 이미지를 다시 측정했습니다"))

    def zoom(self, k: float):  # (1.6: the graph always fits; kept for the [ ] keys)
        pass

    def resizeEvent(self, e):
        super().resizeEvent(e)
        if hasattr(self, "strip"):
            self.strip.relayout()

    # ------------------------------------------------------------------ graph: drag legend/text, click bars
    def _artist_at(self, ev):
        ax = getattr(self.main, "_graph_ax", None)
        if ax is None or ev.x is None:
            return None, None
        for t in ax.texts:
            gid = t.get_gid() or ""
            if gid.startswith("text:") and t.contains(ev)[0]:
                return "text", t
        leg = ax.get_legend()
        if leg is not None and leg.contains(ev)[0]:
            return "legend", leg
        if ax.title.get_text() and ax.title.contains(ev)[0]:
            return "title", ax.title
        if ax.yaxis.label.contains(ev)[0]:
            return "ylabel", ax.yaxis.label
        for pch in ax.patches:
            gid = pch.get_gid() or ""
            if gid.startswith("series:") and pch.contains(ev)[0]:
                return "series", gid.split(":", 1)[1]
        return None, None

    def _press(self, ev):
        kind, art = self._artist_at(ev)
        if kind is None:
            return
        main = self.main
        o = main.graph_opts
        if kind == "series":
            self._series_menu(art)
            return
        if ev.dblclick:
            if kind in ("title", "ylabel"):
                key = "title" if kind == "title" else "y_title"
                text, ok = QtWidgets.QInputDialog.getText(self, _t("글자 편집"), _t("글자:"), text=art.get_text())
                if ok:
                    main.set_graph_opt(key, text)
                    self.sync_look()
            elif kind == "text":
                i = int(art.get_gid().split(":")[1])
                text, ok = QtWidgets.QInputDialog.getText(self, _t("글자 상자"), _t("글자:"), text=art.get_text())
                if ok:
                    o["texts"][i]["text"] = text
                    main.fill_text_boxes()
                    main.replot()
            elif kind == "legend":
                self.insp_seg.set_value("look", emit=True)
            return
        if kind in ("legend", "text"):
            ax = main._graph_ax
            inv = ax.transAxes.inverted()
            p = inv.transform((ev.x, ev.y))
            if kind == "legend":
                bb = art.get_window_extent()
                x0, y1 = inv.transform((bb.x0, bb.y1))
                self._drag = ("legend", art, p, (x0, y1))
            else:
                self._drag = ("text", art, p, art.get_position())

    def _series_menu(self, name):
        main = self.main
        from . import graph

        m = QtWidgets.QMenu(self)
        h = m.addAction(main.graph_opts["labels"].get(name, name))
        h.setEnabled(False)
        m.addAction(_t("막대 색 바꾸기…"), lambda: main.pick_series_color(name))
        sm = m.addMenu(_t("점 모양"))
        for mk, t in (("o", "●"), ("s", "■"), ("^", "▲"), ("D", "◆"), ("v", "▼")):
            sm.addAction(t, lambda mk=mk: main._set_series_style(name, "marker", mk))

        def rename():
            text, ok = QtWidgets.QInputDialog.getText(self, _t("범례 이름"), _t("이름:"), text=main.graph_opts["labels"].get(name, name))
            if ok:
                main._set_series_label(name, text)
        m.addAction(_t("범례 이름 바꾸기…"), rename)
        if main.graph_opts["series"].get(name):
            m.addAction(_t("색·모양 처음대로"), lambda: (main.graph_opts["series"].pop(name, None), main.replot()))
        _ = graph
        m.exec(QtGui.QCursor.pos())

    def _motion(self, ev):
        if not self._drag or ev.x is None:
            return
        kind, art, p0, start = self._drag
        ax = self.main._graph_ax
        p = ax.transAxes.inverted().transform((ev.x, ev.y))
        dx, dy = p[0] - p0[0], p[1] - p0[1]
        if kind == "legend":
            art.set_bbox_to_anchor((start[0] + dx, start[1] + dy), transform=ax.transAxes)
            art._loc = 2
        else:
            art.set_position((start[0] + dx, start[1] + dy))
        self.main.plot.canvas.draw_idle()

    def _release(self, ev):
        if not self._drag:
            return
        kind, art, p0, start = self._drag
        self._drag = None
        ax = self.main._graph_ax
        if ev.x is None:
            return
        p = ax.transAxes.inverted().transform((ev.x, ev.y))
        dx, dy = p[0] - p0[0], p[1] - p0[1]
        o = self.main.graph_opts
        if kind == "legend":
            o["legend_pos"] = [float(start[0] + dx), float(start[1] + dy)]
        else:
            i = int(art.get_gid().split(":")[1])
            o["texts"][i]["x"], o["texts"][i]["y"] = float(start[0] + dx), float(start[1] + dy)
        self.main.replot()


# ----------------------------------------------------------------------------- dialogs
class NewQuantDialog(QtWidgets.QDialog):
    """+ 새 정량: Target (one or more), ÷ Control, 1.0 기준."""

    def __init__(self, win: QuantWindow):
        super().__init__(win, Qt.Popup)
        self.win = win
        self.setObjectName("newq")
        self.setAttribute(Qt.WA_StyledBackground, True)
        self.setStyleSheet(f"#newq {{ background: {_tok('region-box')}; border: 1px solid rgba(0,0,0,0.2); border-radius: 12px; }}")
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(14, 12, 14, 12)
        t = QtWidgets.QLabel(_t("새 정량"))
        t.setStyleSheet("font-weight: 800; font-size: 14px;")
        lay.addWidget(t)
        prots = win.all_proteins()
        cur = win.q()
        lay.addWidget(controls.hint("Target · " + _t("여러 개 고를 수 있어요")))
        self.tbtn = {}
        host = QtWidgets.QWidget()
        fl = FlowLayout(host)
        ctrl_default = cur.get("control") or ""
        for n in prots:
            b = self._toggle(n, BLUE)
            b.setChecked(False)
            self.tbtn[n] = b
            fl.addWidget(b)
        lay.addWidget(host)
        lay.addWidget(controls.hint("÷ Control"))
        self.cbtn = {}
        host = QtWidgets.QWidget()
        fl = FlowLayout(host)
        grp = QtWidgets.QButtonGroup(self)
        for n in prots + [""]:
            b = self._toggle(n or _t("나누지 않음 (Net)"), ORANGE)
            grp.addButton(b)
            b.setChecked(n == ctrl_default)
            self.cbtn[n] = b
            fl.addWidget(b)
        lay.addWidget(host)
        f = QtWidgets.QFormLayout()
        self.ref = QtWidgets.QComboBox()
        self.ref.addItem(_t("나누지 않음"), None)
        for n in win.all_lane_names():
            self.ref.addItem(n, n)
        self.ref.setCurrentIndex(max(0, self.ref.findData(cur.get("ref"))))
        f.addRow(_t("1.0 기준"), self.ref)
        lay.addLayout(f)
        hb = QtWidgets.QHBoxLayout()
        hb.addStretch(1)
        b = QtWidgets.QPushButton(_t("취소"))
        b.clicked.connect(self.reject)
        hb.addWidget(b)
        b = controls.prominent(QtWidgets.QPushButton(_t("만들기")))
        b.clicked.connect(self.accept)
        hb.addWidget(b)
        lay.addLayout(hb)
        self.setFixedWidth(320)

    def _toggle(self, text, color):
        b = QtWidgets.QToolButton()
        b.setText(text)
        b.setCheckable(True)
        b.setStyleSheet(f"QToolButton {{ background: rgba(118,118,128,0.14); border: none; border-radius: 10px; padding: 3px 10px;"
                        f" font-weight: 700; }} QToolButton:checked {{ background: {color}; color: white; }}")
        return b

    def targets(self):
        return [n for n, b in self.tbtn.items() if b.isChecked()]

    def control(self):
        return next((n for n, b in self.cbtn.items() if b.isChecked()), "")

    def ref(self):
        return self.ref.currentData()


class LaneNameDialog(QtWidgets.QDialog):
    """이름 맞추기: lane names of the other images that the first image does not have."""

    def __init__(self, win: QuantWindow, docs):
        super().__init__(win)
        self.setWindowTitle(_t("레인 이름 맞추기"))
        self.win = win
        main = win.main
        lay = QtWidgets.QVBoxLayout(self)
        base = docs[0]
        names = list(dict.fromkeys(main.basis_of(base)[0].lane_labels))
        lay.addWidget(controls.hint(_t("{0}의 레인 이름에 맞추면 같은 조건으로 평균합니다. 블롯 위 레인 이름도 함께 바뀝니다.").format(
            main.doc_key(main.docs.index(base)))))
        grid = QtWidgets.QGridLayout()
        self.rows = []
        r = 0
        for d in docs[1:]:
            for lab in dict.fromkeys(d.analysis.lane_labels):
                if lab in names:
                    continue
                grid.addWidget(QtWidgets.QLabel(f"{main.doc_key(main.docs.index(d))} · {lab}"), r, 0)
                grid.addWidget(QtWidgets.QLabel("→"), r, 1)
                cb = QtWidgets.QComboBox()
                cb.addItem(_t("그대로 두기"), None)
                for n in names:
                    cb.addItem(n, n)
                guess = next((n for n in names if n.replace(" ", "").lower() == lab.replace(" ", "").lower()), None)
                cb.setCurrentIndex(max(0, cb.findData(guess)))
                grid.addWidget(cb, r, 2)
                self.rows.append((d, lab, cb))
                r += 1
        lay.addLayout(grid)
        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
        bb.button(QtWidgets.QDialogButtonBox.Ok).setText(_t("맞추기"))
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        lay.addWidget(bb)

    def changes(self):
        return [(d, lab, cb.currentData()) for d, lab, cb in self.rows if cb.currentData()]


class LaneWarnDialog(QtWidgets.QDialog):
    """Lanes not linked and of different number: paired in order from the first lane for now."""

    def __init__(self, win: QuantWindow, base, other, m):
        super().__init__(win)
        self.setWindowTitle(_t("레인 수가 달라요"))
        self.win = win
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(20, 18, 20, 16)
        t = QtWidgets.QLabel("⚠️  " + _t("레인 수가 달라요"))
        t.setStyleSheet("font-weight: 800; font-size: 15px;")
        lay.addWidget(t)
        kb, ko = win.key_of(base.uid), win.key_of(other.uid)
        body = QtWidgets.QLabel(_t("{0} · {1}은 레인이 {2}개, {3}은 {4}개입니다. 두 이미지의 레인이 연결되어 있지 않아서, 우선 <b>첫째 레인부터 차례로</b> 맞춰 넣었어요.").format(
            ko, other.name, other.analysis.n_lanes, kb, base.analysis.n_lanes))
        body.setWordWrap(True)
        lay.addWidget(body)
        grid = QtWidgets.QGridLayout()
        grid.setHorizontalSpacing(4)
        labs = base.analysis.lane_labels
        for i, j in enumerate(m):
            a = QtWidgets.QLabel(labs[i] if i < len(labs) else f"L{i + 1}")
            a.setAlignment(Qt.AlignCenter)
            a.setStyleSheet("background: rgba(0,102,204,0.08); border-radius: 5px; padding: 3px; font-size: 11px;")
            b = QtWidgets.QLabel(f"{ko}·L{j + 1}" if j is not None else _t("빈칸"))
            b.setAlignment(Qt.AlignCenter)
            b.setStyleSheet("background: rgba(137,68,171,0.12); border-radius: 5px; padding: 3px; font-size: 11px;" if j is not None
                            else "border: 1px dashed #c7c7cc; border-radius: 5px; padding: 3px; font-size: 11px; color: #8e8e93;")
            grid.addWidget(a, 0, i)
            arrow = QtWidgets.QLabel("↕")
            arrow.setAlignment(Qt.AlignCenter)
            grid.addWidget(arrow, 1, i)
            grid.addWidget(b, 2, i)
        lay.addLayout(grid)
        empty = sum(1 for j in m if j is None)
        body2 = QtWidgets.QLabel(_t("짝이 없는 {0} 레인 {1}개는 계산에서 빠집니다. 블롯 아래 측정값 표에서 {2} 칸을 끌어 놓아 바꿀 수 있어요.").format(kb, empty, ko))
        body2.setWordWrap(True)
        lay.addWidget(body2)
        hb = QtWidgets.QHBoxLayout()
        hb.addStretch(1)
        b = QtWidgets.QPushButton(_t("측정값 표에서 맞추기"))
        b.clicked.connect(lambda: (self.accept(), win._pick_image(base.uid), win.fill_img_seg()))
        hb.addWidget(b)
        b = controls.prominent(QtWidgets.QPushButton(_t("확인")))
        b.clicked.connect(self.accept)
        hb.addWidget(b)
        lay.addLayout(hb)
        self.setMinimumWidth(460)
