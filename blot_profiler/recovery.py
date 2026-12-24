"""1.6.2: a running record of unsaved work, and recovery after an unexpected quit.

While the window has changes that are not saved, the state (the same ``project.json``
a save writes, images only referenced) is written to ``Recovery/<id>.json`` next to
prefs.json, a moment after each change. A lock file next to it says the window is
still running. The record is removed when the window is closed normally and whenever
the work equals what was last saved. A record whose lock is free at the next launch
was left by a quit that never happened properly: the recovery window offers it.

The save-location sheet (asked right after opening an image), the save box at the
bottom of the sidebar and the "recovered" banner live here too.
"""

from __future__ import annotations

import datetime
import json
import os
import time
import uuid
from typing import List, Optional

from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt

from . import i18n
from .i18n import _t
from .ui import controls, theme

SUFFIX = ".json"


def folder() -> str:
    return os.path.join(os.path.dirname(i18n.prefs_path()), "Recovery")


def _lock(path: str) -> QtCore.QLockFile:
    lf = QtCore.QLockFile(path)
    lf.setStaleLockTime(0)  # only a dead owner makes a lock stale, never its age
    return lf


class Recorder:
    """The record of one window. ``write`` it on each change, ``drop`` it when the work
    is saved, ``close`` it when the window closes normally."""

    def __init__(self, base: Optional[str] = None):
        self.base = base or folder()
        self.id = uuid.uuid4().hex[:12]
        self.path = os.path.join(self.base, self.id + SUFFIX)
        self.lock: Optional[QtCore.QLockFile] = None
        self.recorded_at: Optional[float] = None

    def _ensure_lock(self):
        if self.lock is None:
            os.makedirs(self.base, exist_ok=True)
            self.lock = _lock(os.path.join(self.base, self.id + ".lock"))
            self.lock.tryLock(0)

    def write(self, project: dict, meta: dict):
        self._ensure_lock()
        self.recorded_at = time.time()
        data = {"meta": dict(meta, recorded_at=self.recorded_at), "project": project}
        tmp = self.path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, default=str)
        os.replace(tmp, self.path)  # never a half-written record

    @property
    def exists(self) -> bool:
        return self.recorded_at is not None

    def drop(self):
        self.recorded_at = None
        for p in (self.path, self.path + ".tmp"):
            try:
                os.remove(p)
            except OSError:
                pass

    def close(self):
        self.drop()
        if self.lock is not None:
            self.lock.unlock()
            self.lock = None


class Left:
    """A record left by a window that did not close normally (its lock is now ours)."""

    def __init__(self, path: str, meta: dict, lock: QtCore.QLockFile):
        self.path, self.meta, self.lock = path, meta, lock

    def read(self) -> dict:
        with open(self.path, encoding="utf-8") as f:
            return json.load(f)["project"]

    def release(self):
        """Keep the record for the next launch."""
        self.lock.unlock()

    def remove(self):
        try:
            os.remove(self.path)
        except OSError:
            pass
        self.lock.unlock()


def left_records(base: Optional[str] = None) -> List[Left]:
    """Records whose window is no longer running, newest first."""
    base = base or folder()
    try:
        names = os.listdir(base)
    except OSError:
        return []
    out = []
    for n in names:
        if not n.endswith(SUFFIX):
            continue
        p = os.path.join(base, n)
        lf = _lock(os.path.join(base, n[: -len(SUFFIX)] + ".lock"))
        if not lf.tryLock(0):  # its window is still open (another running copy of the app)
            continue
        try:
            with open(p, encoding="utf-8") as f:
                meta = json.load(f).get("meta") or {}
        except (OSError, ValueError):
            lf.unlock()
            try:
                os.remove(p)  # unreadable: nothing to recover
            except OSError:
                pass
            continue
        out.append(Left(p, meta, lf))
    for n in names:  # tidy: unfinished writes
        if n.endswith(".tmp"):
            try:
                os.remove(os.path.join(base, n))
            except OSError:
                pass
    out.sort(key=lambda r: -float(r.meta.get("recorded_at") or 0))
    return out


def fmt_time(ts: Optional[float], seconds: bool = False) -> str:
    """오후 2:41 / 2:41 PM (with the date when it is not today)."""
    if not ts:
        return ""
    t = datetime.datetime.fromtimestamp(ts)
    h12 = t.hour % 12 or 12
    clock = f"{h12}:{t.minute:02d}" + (f":{t.second:02d}" if seconds else "")
    if i18n.LANG == "ko":
        s = ("오전 " if t.hour < 12 else "오후 ") + clock
        day = f"{t.month}월 {t.day}일 "
    else:
        s = clock + (" AM" if t.hour < 12 else " PM")
        day = t.strftime("%b ") + str(t.day) + " "
    return s if t.date() == datetime.date.today() else day + s


class _Elide(QtWidgets.QLabel):
    """One line, shortened in the middle when it does not fit (file names keep their end)."""

    def __init__(self):
        super().__init__()
        self.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Preferred)

    def minimumSizeHint(self):
        return QtCore.QSize(0, super().minimumSizeHint().height())

    def paintEvent(self, e):
        p = QtGui.QPainter(self)
        p.setPen(self.palette().color(QtGui.QPalette.WindowText))
        r = self.contentsRect()
        p.drawText(r, int(Qt.AlignVCenter | Qt.AlignLeft), self.fontMetrics().elidedText(self.text(), Qt.ElideMiddle, r.width()))


def _title(text: str) -> QtWidgets.QLabel:
    t = QtWidgets.QLabel(text)
    t.setStyleSheet("font-weight: 800; font-size: 15px;")
    t.setWordWrap(True)
    return t


def _body(text: str) -> QtWidgets.QLabel:
    b = QtWidgets.QLabel(text)
    b.setWordWrap(True)
    return b


class AskWhereDialog(QtWidgets.QDialog):
    """Right after opening an image: name and folder of the new project file."""

    def __init__(self, parent, name: str, where: str):
        super().__init__(parent)
        self.setWindowTitle(_t("프로젝트 저장 위치"))
        self.setFixedWidth(500)
        self.where = where
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(22, 20, 22, 16)
        lay.setSpacing(10)
        lay.addWidget(_title(_t("이 작업을 어디에 저장할까요?")))
        lay.addWidget(_body(_t("새 프로젝트 파일을 지금 만들어 둡니다. 저장하기 전에 바뀐 내용도 따로 계속 기록해서, 프로그램이 갑자기 꺼지면 다음에 열 때 되살릴 수 있어요.")))
        f = QtWidgets.QFormLayout()
        f.setHorizontalSpacing(12)
        f.setVerticalSpacing(8)
        nm = QtWidgets.QHBoxLayout()
        self.name = QtWidgets.QLineEdit(name)
        nm.addWidget(self.name, 1)
        ext = QtWidgets.QLabel(".blotproj")
        theme.secondary(ext)
        nm.addWidget(ext)
        f.addRow(_t("이름"), nm)
        loc = QtWidgets.QHBoxLayout()
        self.loc = _Elide()
        self.loc.setMinimumWidth(60)
        loc.addWidget(self.loc, 1)
        ch = QtWidgets.QPushButton(_t("바꾸기…"))
        ch.clicked.connect(self.change)
        loc.addWidget(ch)
        f.addRow("위치" if i18n.LANG == "ko" else "Folder", loc)
        lay.addLayout(f)
        lay.addWidget(controls.hint(_t("처음에는 이미지가 있는 폴더를 권합니다. 이미지는 프로젝트 파일 안에 함께 넣어 다른 컴퓨터에서도 열립니다.")))
        lay.addWidget(controls.hint(_t("나중에 정해도 바뀐 내용은 기록되고, 저장할 때 위치를 다시 묻습니다.")))
        bb = QtWidgets.QHBoxLayout()
        later = QtWidgets.QPushButton(_t("나중에 정하기"))
        later.clicked.connect(self.reject)
        bb.addWidget(later)
        bb.addStretch(1)
        self.ok = controls.prominent(QtWidgets.QPushButton(_t("여기에 저장")))
        self.ok.setDefault(True)
        self.ok.clicked.connect(self.accept)
        bb.addWidget(self.ok)
        lay.addLayout(bb)
        self.name.textChanged.connect(lambda s: self.ok.setEnabled(bool(s.strip())))
        self._show_where()

    def _show_where(self):
        home = os.path.expanduser("~")
        w = self.where
        shown = "~" + w[len(home):] if w.startswith(home) else w
        self.loc.setText("📁  " + shown)
        self.loc.setToolTip(w)

    def change(self):
        p = QtWidgets.QFileDialog.getExistingDirectory(self, _t("저장할 폴더"), self.where)
        if p:
            self.where = p
            self._show_where()

    def path(self) -> str:
        n = self.name.text().strip()
        if n.lower().endswith(".blotproj"):
            n = n[: -len(".blotproj")]
        return os.path.join(self.where, n + ".blotproj")


class RecoverDialog(QtWidgets.QDialog):
    """At launch: records left by an unexpected quit. ``choice`` = recover · later · discard."""

    def __init__(self, parent, records: List[Left]):
        super().__init__(parent)
        self.setWindowTitle(_t("작업 복구"))
        self.setFixedWidth(540)
        self.records, self.choice = records, "later"
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(22, 20, 22, 16)
        lay.setSpacing(10)
        lay.addWidget(_title("⚠️  " + _t("지난번에 Blot Profiler가 예기치 않게 종료됐어요")))
        lay.addWidget(_body(_t("저장하지 않은 작업 {0}개의 기록이 남아 있습니다. 되살릴 작업을 고르세요.").format(len(records))
                            if len(records) > 1 else _t("저장하지 않은 작업의 기록이 남아 있습니다.")))
        box = QtWidgets.QFrame()
        box.setObjectName("recover_list")
        box.setStyleSheet("QFrame#recover_list{border:1px solid rgba(128,128,128,0.25); border-radius:10px; background: palette(base);}")
        bl = QtWidgets.QVBoxLayout(box)
        bl.setContentsMargins(12, 10, 12, 10)
        bl.setSpacing(10)
        self.checks = []
        for i, r in enumerate(records):
            if i:
                sep = QtWidgets.QFrame()
                sep.setFrameShape(QtWidgets.QFrame.HLine)
                sep.setStyleSheet("color: rgba(128,128,128,0.2);")
                bl.addWidget(sep)
            row = QtWidgets.QHBoxLayout()
            c = QtWidgets.QCheckBox()
            c.setChecked(True)
            c.toggled.connect(self._count)
            self.checks.append(c)
            row.addWidget(c, 0, Qt.AlignTop)
            v = QtWidgets.QVBoxLayout()
            v.setSpacing(1)
            for text, style in self._lines(r.meta):
                lab = QtWidgets.QLabel(text)
                lab.setStyleSheet(style)
                v.addWidget(lab)
            row.addLayout(v, 1)
            bl.addLayout(row)
        sc = QtWidgets.QScrollArea()
        sc.setWidgetResizable(True)
        sc.setFrameShape(QtWidgets.QFrame.NoFrame)
        sc.setWidget(box)
        sc.setMaximumHeight(300)
        sc.setMinimumHeight(min(300, box.sizeHint().height() + 4))
        lay.addWidget(sc)
        lay.addWidget(controls.hint(_t("복구하면 기록된 마지막 모습으로 열립니다. 원래 프로젝트 파일은 저장하기 전까지 그대로 남아 있어요. ‘나중에’를 누르면 기록을 지우지 않고 다음 실행 때 다시 묻습니다.")))
        bb = QtWidgets.QHBoxLayout()
        self.discard_btn = QtWidgets.QPushButton(_t("기록 버리기…"))
        self.discard_btn.clicked.connect(self.discard)
        bb.addWidget(self.discard_btn)
        bb.addStretch(1)
        later = QtWidgets.QPushButton(_t("나중에"))
        later.clicked.connect(self.reject)
        bb.addWidget(later)
        self.ok = controls.prominent(QtWidgets.QPushButton())
        self.ok.setDefault(True)
        self.ok.clicked.connect(self.recover)
        bb.addWidget(self.ok)
        lay.addLayout(bb)
        self._count()

    @staticmethod
    def _lines(m: dict):
        pp = m.get("project_path")
        names = m.get("images") or []
        n = int(m.get("changes") or 0)
        if pp:
            first = os.path.basename(pp)
            home = os.path.expanduser("~")
            d = os.path.dirname(pp)
            second = "~" + d[len(home):] if d.startswith(home) else d
        else:
            first = _t("저장 위치 안 정한 작업")
            second = (_t("이미지 {0}개 · {1} 외").format(len(names), names[0]) if len(names) > 1
                      else (names[0] if names else ""))
        if pp and m.get("saved_at"):
            third = _t("마지막 저장 {0} · 마지막 기록 {1} · 저장 뒤 변경 {2}개").format(
                fmt_time(m.get("saved_at")), fmt_time(m.get("recorded_at")), n)
        else:
            third = _t("마지막 기록 {0} · 변경 {1}개").format(fmt_time(m.get("recorded_at")), n)
        return [(first, "font-weight: 700;"), (second, "font-size: 11px; color: #8e8e93;"),
                (third, "font-size: 11px; color: #c93400;")]

    def selected(self) -> List[Left]:
        return [r for r, c in zip(self.records, self.checks) if c.isChecked()]

    def _count(self):
        n = len(self.selected())
        self.ok.setText(_t("{0}개 복구").format(n) if len(self.records) > 1 else _t("복구"))
        self.ok.setEnabled(n > 0)
        self.discard_btn.setEnabled(n > 0)

    def recover(self):
        self.choice = "recover"
        self.accept()

    def discard(self):
        n = len(self.selected())
        r = QtWidgets.QMessageBox.question(self, _t("기록 버리기"), _t("선택한 기록 {0}개를 지울까요? 지우면 되살릴 수 없어요.").format(n))
        if r == QtWidgets.QMessageBox.Yes:
            self.choice = "discard"
            self.accept()


class Banner(QtWidgets.QFrame):
    """Over the canvas after recovering: save it into the project file."""

    def __init__(self, on_save):
        super().__init__()
        self.setObjectName("recover_banner")
        self.setStyleSheet("QFrame#recover_banner{background:#fff4e5; border:1px solid #f5c98a; border-radius:10px;}"
                           "QFrame#recover_banner QLabel{color:#1d1d1f;}")
        h = QtWidgets.QHBoxLayout(self)
        h.setContentsMargins(12, 6, 8, 6)
        h.setSpacing(8)
        self.text = QtWidgets.QLabel()
        self.text.setWordWrap(True)
        h.addWidget(self.text, 1)
        b = controls.prominent(QtWidgets.QPushButton(_t("저장")))
        b.clicked.connect(on_save)
        h.addWidget(b)
        x = QtWidgets.QToolButton()
        x.setText("✕")
        x.setAutoRaise(True)
        x.setToolTip(_t("안내 닫기"))
        x.clicked.connect(self.hide)
        h.addWidget(x)
        self.hide()

    def show_for(self, recorded_at):
        self.text.setText("↺  " + _t("복구한 작업입니다 ({0} 기록). 저장해야 프로젝트 파일에 반영돼요.").format(fmt_time(recorded_at)))
        self.show()


class SaveBox(QtWidgets.QFrame):
    """Bottom of the sidebar: the project file, unsaved changes, the last record."""

    def __init__(self):
        super().__init__()
        self.setObjectName("save_box")
        self.setStyleSheet("QFrame#save_box{background: rgba(128,128,128,0.10); border-radius: 10px;}")
        v = QtWidgets.QVBoxLayout(self)
        v.setContentsMargins(10, 8, 10, 8)
        v.setSpacing(2)
        self.file = _Elide()
        self.file.setStyleSheet("font-weight: 600; font-size: 12px;")
        self.file.setMinimumWidth(10)
        self.state = QtWidgets.QLabel()
        self.record = QtWidgets.QLabel()
        for lab in (self.state, self.record):
            lab.setWordWrap(True)
            lab.setMinimumWidth(10)
        for lab in (self.file, self.state, self.record):
            v.addWidget(lab)

    def set_state(self, path, dirty, changes, saved_at, recorded_at, recovered):
        name = os.path.basename(path) if path else _t("저장 위치 안 정함")
        self.file.setText("💾  " + name)
        self.file.setToolTip(path or "")
        if dirty:
            n = max(1, int(changes))
            if recovered:
                s = _t("저장 안 한 변경 {0}개 · 복구됨").format(n)
            elif path and saved_at:
                s = _t("저장 안 한 변경 {0}개 · {1} 저장").format(n, fmt_time(saved_at))
            else:
                s = _t("저장 안 한 변경 {0}개").format(n)
            self.state.setText(s)
            self.state.setStyleSheet("font-size: 11px; color: #c93400;")
            if recorded_at:
                self.record.setText("● " + _t("기록됨 {0} — 꺼져도 복구 가능").format(fmt_time(recorded_at, seconds=True)))
                self.record.setStyleSheet("font-size: 11px; color: #248a3d;")
            else:
                self.record.setText(_t("곧 기록합니다"))
                self.record.setStyleSheet("font-size: 11px; color: #8e8e93;")
        else:
            self.state.setText(_t("모두 저장됨 · {0}").format(fmt_time(saved_at)) if saved_at else _t("모두 저장됨"))
            self.state.setStyleSheet("font-size: 11px; color: #8e8e93;")
            self.record.setText(_t("기록 없음 (저장한 뒤 바뀐 것이 없어요)"))
            self.record.setStyleSheet("font-size: 11px; color: #8e8e93;")
