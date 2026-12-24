"""Window chrome on macOS (1.3): no line under the title bar, and the see-through
background of the design system's 'floating boxes · glass' region style.

Same approach as Cytosol Viewer (cytosol/glass.py):

* Title bar: the window's content goes up under the title bar (full-size content
  view), the title bar itself is transparent with no separator and no title, so the
  sidebar floor runs from the window's top edge down in one colour; the traffic
  lights sit at the top of the sidebar. The Qt content is pushed down by the title
  bar height so nothing is hidden under the lights. Done for every window that has
  the ``hig_titlebar`` property. 1.5.5: an empty unified toolbar makes the title bar
  the window's one top row of 52 (macOS Tahoe lights and corner radius 26); a window
  with a ``set_titlebar(height, lights_end)`` method puts its own top row (TopBar) there.
* Glass: an AppKit ``NSVisualEffectView`` (material *sidebar*, blending *behind
  window*) goes under the Qt view of a window with the ``hig_glass`` property; the
  floor (sidebar) paints nothing, the canvas box 55 % and the inspector box 80 %
  white (dark: 6 % / 12 %), see theme._REGIONS. Images, cards and tables stay
  opaque.

Both are skipped on other platforms, with the offscreen / minimal Qt plugins
(tests), when pyobjc is missing; the glass also when the user turned on Reduce
Transparency or switched it off in the View menu (opaque region tokens then).
"""

from __future__ import annotations

import sys

from PySide6.QtCore import QSettings, Qt

_active = False
TITLEBAR_H = 28  # macOS title bar without a toolbar (pre-1.5.5 lights row)
TOOLBAR_ROW_H = 52  # 1.5.5: the top row with the empty unified toolbar (lights centre y 26)
LIGHTS_END = 82  # fallback: Tahoe lights 14 / 23 from x 19 → end at 19 + 2 * 23 + 14 + 3


def _cocoa() -> bool:
    if sys.platform != "darwin":
        return False
    from PySide6.QtGui import QGuiApplication  # noqa: PLC0415

    if QGuiApplication.platformName() != "cocoa":
        return False
    try:
        import AppKit  # noqa: F401, PLC0415
        import objc  # noqa: F401, PLC0415
    except Exception:
        return False
    return True


def enabled_setting() -> bool:
    """View menu › 반투명 배경 (on by default)."""
    v = QSettings().value("view/glass", True)
    return v not in (False, "false", "0", 0)


def set_enabled_setting(on: bool):
    QSettings().setValue("view/glass", bool(on))


def reduce_transparency() -> bool:
    try:
        from AppKit import NSWorkspace  # noqa: PLC0415

        return bool(NSWorkspace.sharedWorkspace().accessibilityDisplayShouldReduceTransparency())
    except Exception:
        return False


def available() -> bool:
    return _cocoa() and enabled_setting() and not reduce_transparency()


def active() -> bool:
    return _active


def prepare(window) -> bool:
    """Before the window is first shown: let it be see-through."""
    if not available():
        return False
    window.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
    return True


def _ns_window(window):
    import objc  # noqa: PLC0415

    view = objc.objc_object(c_void_p=int(window.winId()))
    return view.window()


def _hide_toolbar_backgrounds(nsw):
    """The empty toolbar must not paint a band of its own over the window floor: hide
    the background / material views inside the title-bar container (not the buttons)."""
    try:
        frame = nsw.contentView().superview()
    except Exception:
        return

    def walk(v, inside):
        name = str(v.className())
        inside = inside or "TitlebarContainer" in name
        if inside and ("VisualEffect" in name or "Background" in name):
            v.setHidden_(True)
            return
        for sub in list(v.subviews() or []):
            walk(sub, inside)

    try:
        for v in list(frame.subviews() or []):
            if v is not nsw.contentView():
                walk(v, False)
    except Exception:
        pass


def lights_geometry(nsw):
    """(top row height, x where the traffic lights end) measured on the real buttons:
    the row is twice the lights' centre height, so the row's items share their centre."""
    btn = nsw.standardWindowButton_(2)  # NSWindowZoomButton, the last light
    if btn is None:
        return TOOLBAR_ROW_H, LIGHTS_END
    r = btn.convertRect_toView_(btn.bounds(), None)  # window coordinates, origin bottom left
    h = nsw.frame().size.height
    cy = h - (r.origin.y + r.size.height / 2)
    end = r.origin.x + r.size.width
    row = int(round(2 * cy)) if 10 < cy < 60 else TOOLBAR_ROW_H
    return max(TITLEBAR_H, row), int(round(end)) if 20 < end < 160 else LIGHTS_END


def _apply_row(window, nsw):
    from .theme import BOX_GAP  # noqa: PLC0415

    row, end = lights_geometry(nsw)
    window.setProperty("hig_titlebar_h", row)
    hook = getattr(window, "set_titlebar", None)
    if callable(hook):  # the window has its own top row (TopBar): it becomes the title bar
        hook(row, end)
    else:  # sidebar and boxes start under the row; the boxes keep their gap of 10 → y = row
        m = window.contentsMargins()
        window.setContentsMargins(m.left(), max(0, row - BOX_GAP), m.right(), m.bottom())


class _TopRowDrag:
    """1.5.8: the Qt view covers the title-bar row (full-size content), so macOS never sees a
    press on its empty part: move the window ourselves (startSystemMove) and zoom it on a
    double click (NSWindow performZoom:, like a title bar). Only presses that no control took
    reach here: the window itself (main window: the margin above the sidebar) or a TopBar."""

    def __init__(self, window, nsw):
        from PySide6.QtCore import QObject  # noqa: PLC0415

        class F(QObject):
            def eventFilter(_self, obj, ev):  # noqa: N805
                return self._filter(obj, ev)

        self.window, self.nsw, self.f = window, nsw, F(window)

    def install(self, *objs):
        for o in objs:
            o.installEventFilter(self.f)

    def _filter(self, obj, ev):
        from PySide6.QtCore import QEvent  # noqa: PLC0415

        t = ev.type()
        if t not in (QEvent.Type.MouseButtonPress, QEvent.Type.MouseButtonDblClick):
            return False
        if ev.button() != Qt.MouseButton.LeftButton:
            return False
        row = int(self.window.property("hig_titlebar_h") or TOOLBAR_ROW_H)
        y = obj.mapTo(self.window, ev.position().toPoint()).y() if obj is not self.window else ev.position().y()
        if y >= row:
            return False
        try:
            if t == QEvent.Type.MouseButtonDblClick:
                self.nsw.performZoom_(None)
            else:
                h = self.window.windowHandle()
                if h is not None:
                    h.startSystemMove()
        except Exception:
            return False
        return True


def unify_titlebar(window) -> bool:
    """1.5.5 (RegionLayout 「신호등 위치」): the title bar is the window's one top row of 52.
    Content runs under a transparent title bar with no line and no title; an empty unified
    NSToolbar makes macOS draw its own toolbar-window chrome (Tahoe: lights 14 / 23 centred
    at y 26, window corner 26; the launcher needs the macOS 26 SDK mark, build_mac.sh).
    The app never moves the lights or cuts the corners itself."""
    if not _cocoa():
        return False
    try:
        from PySide6.QtCore import QTimer  # noqa: PLC0415

        nsw = _ns_window(window)
        if nsw is None:
            return False
        full_size = 1 << 15  # NSWindowStyleMaskFullSizeContentView
        nsw.setStyleMask_(nsw.styleMask() | full_size)
        nsw.setTitlebarAppearsTransparent_(True)
        nsw.setTitleVisibility_(1)  # NSWindowTitleHidden
        if hasattr(nsw, "setTitlebarSeparatorStyle_"):
            nsw.setTitlebarSeparatorStyle_(1)  # NSTitlebarSeparatorStyleNone (macOS 11+)
        try:
            from AppKit import NSToolbar  # noqa: PLC0415

            tb = NSToolbar.alloc().initWithIdentifier_("BlotProfilerEmptyToolbar")
            tb.setAllowsUserCustomization_(False)
            if hasattr(tb, "setShowsBaselineSeparator_"):
                tb.setShowsBaselineSeparator_(False)
            nsw.setToolbar_(tb)
            if hasattr(nsw, "setToolbarStyle_"):
                nsw.setToolbarStyle_(3)  # NSWindowToolbarStyleUnified (macOS 11+)
            _hide_toolbar_backgrounds(nsw)
        except Exception:
            import traceback  # noqa: PLC0415

            traceback.print_exc()
        # Qt 6.9+ would push the content below the title-bar safe area itself
        attr = getattr(Qt.WidgetAttribute, "WA_ContentsMarginsRespectsSafeArea", None)
        if attr is not None:
            window.setAttribute(attr, False)
        _apply_row(window, nsw)
        drag = _TopRowDrag(window, nsw)
        drag.install(window, *([window.topbar] if getattr(window, "topbar", None) is not None else []))
        window._hig_top_drag = drag  # keep the filter alive
        # the lights settle after the toolbar is laid out: measure once more
        QTimer.singleShot(0, lambda: (_hide_toolbar_backgrounds(nsw), _apply_row(window, nsw)))
        return True
    except Exception:
        import traceback  # noqa: PLC0415

        traceback.print_exc()
        return False


def attach(window) -> bool:
    """After the window is shown: put the sidebar material under the Qt view."""
    global _active
    if not available():
        return False
    try:
        from AppKit import (  # noqa: PLC0415
            NSColor,
            NSViewHeightSizable,
            NSViewWidthSizable,
            NSVisualEffectBlendingModeBehindWindow,
            NSVisualEffectMaterialSidebar,
            NSVisualEffectStateFollowsWindowActiveState,
            NSVisualEffectView,
            NSWindowBelow,
        )

        nsw = _ns_window(window)
        if nsw is None:
            return False
        content = nsw.contentView()
        frame = content.superview() or content
        fx = NSVisualEffectView.alloc().initWithFrame_(frame.bounds())
        fx.setMaterial_(NSVisualEffectMaterialSidebar)
        fx.setBlendingMode_(NSVisualEffectBlendingModeBehindWindow)
        fx.setState_(NSVisualEffectStateFollowsWindowActiveState)
        fx.setAutoresizingMask_(NSViewWidthSizable | NSViewHeightSizable)
        if frame is content:
            content.addSubview_positioned_relativeTo_(fx, NSWindowBelow, None)
        else:
            frame.addSubview_positioned_relativeTo_(fx, NSWindowBelow, content)
        nsw.setOpaque_(False)
        nsw.setBackgroundColor_(NSColor.clearColor())
        _active = True
    except Exception:
        import traceback  # noqa: PLC0415

        traceback.print_exc()
        _active = False
    return _active
