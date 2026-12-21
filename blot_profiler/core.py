"""Image processing, band detection and quantification for western blots.

Everything here is GUI-independent so it can be tested and scripted.

Conventions
-----------
* The *signal* image is a float array where bands are bright (high values) and
  the membrane is dark. Typical chemiluminescence scans (dark bands on a light
  background) are inverted automatically.
* A band box is ``(x, y, w, h)`` in image pixel coordinates (top-left origin).
* Bands that sit on the same horizontal line form a *row* (one protein). All
  boxes in a row share the same width and height so every lane is measured
  with an identical area.
* Rows (protein groups) and lanes (lane groups) carry the user's names; a band's
  ID is built from them, e.g. ``Kras_IgG_12h``. Several physical lanes may share
  a lane name: they are replicates of that lane group.
"""

from __future__ import annotations

import ast
import math
import operator
from dataclasses import asdict, dataclass, field, replace
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import ndimage as ndi
from .i18n import _t  # noqa: E402


# --------------------------------------------------------------------------
# Image loading / preprocessing
# --------------------------------------------------------------------------

def load_image(path: str) -> np.ndarray:
    """Load a TIF (8/16/32 bit, grayscale or RGB) as a 2-D float64 array."""
    arr = None
    try:
        import tifffile

        arr = tifffile.imread(path)
    except Exception:
        arr = None
    if arr is None:
        from PIL import Image

        with Image.open(path) as im:
            arr = np.asarray(im)
    arr = np.asarray(arr)
    # Multi-page stacks: take the first plane.
    while arr.ndim > 3:
        arr = arr[0]
    if arr.ndim == 3:
        if arr.shape[-1] in (3, 4):  # RGB(A), channels last
            arr = arr[..., :3].astype(np.float64) @ np.array([0.299, 0.587, 0.114])
        elif arr.shape[0] in (3, 4):  # channels first
            arr = np.tensordot(np.array([0.299, 0.587, 0.114]), arr[:3].astype(np.float64), axes=1)
        else:  # stack of planes
            arr = arr[0]
    return arr.astype(np.float64)


def load_rgb(path: str) -> Optional[np.ndarray]:
    """The file's colours as uint8 RGB (H, W, 3) for display only, or None for a grey image.
    Quantification always uses :func:`load_image` (brightness)."""
    from PIL import Image

    try:
        with Image.open(path) as im:
            if im.mode not in ("RGB", "RGBA", "P", "CMYK", "YCbCr", "LAB", "HSV"):
                return None
            arr = np.asarray(im.convert("RGB"))
    except Exception:
        try:
            import tifffile

            arr = np.asarray(tifffile.imread(path))
        except Exception:
            return None
        while arr.ndim > 3:
            arr = arr[0]
        if arr.ndim != 3:
            return None
        if arr.shape[-1] not in (3, 4) and arr.shape[0] in (3, 4):
            arr = np.moveaxis(arr, 0, -1)
        if arr.shape[-1] not in (3, 4):
            return None
        arr = arr[..., :3].astype(np.float64)
        arr = np.clip(arr / max(float(arr.max()), 1e-12) * 255.0, 0, 255).astype(np.uint8)
    if arr.ndim != 3:
        return None
    if np.array_equal(arr[..., 0], arr[..., 1]) and np.array_equal(arr[..., 1], arr[..., 2]):
        return None  # grey picture saved as RGB
    return np.ascontiguousarray(arr)


def needs_inversion(img: np.ndarray) -> bool:
    """True when bands are dark on a light background (the usual film/ECL look).

    Bands are sparse local outliers: compare how far dark spots and bright spots
    stand out from their surroundings. Gel photos with uneven illumination fool a
    simple "is the median bright?" rule, which is only the fallback.
    """
    small = img[:: max(1, img.shape[0] // 256), :: max(1, img.shape[1] // 256)].astype(float)
    if min(small.shape) >= 16:
        r = small - ndi.median_filter(small, size=9)
        h, w = r.shape
        r = r[h // 20: h - h // 20, w // 20: w - w // 20]  # image borders (crop edges, frames) mislead
        neg, pos = -float(np.percentile(r, 0.2)), float(np.percentile(r, 99.8))
        if neg > 1.3 * pos:
            return True
        if pos > 1.3 * neg:
            return False
    return float(np.median(img)) > float(img.min() + img.max()) / 2.0


def to_signal(img: np.ndarray, invert: Optional[bool] = None) -> np.ndarray:
    """Return an image where bands are bright, keeping the original intensity scale."""
    if invert is None:
        invert = needs_inversion(img)
    if invert:
        top = _dtype_max(img)
        return top - img
    return img.copy()


def _dtype_max(img: np.ndarray) -> float:
    m = float(img.max())
    for top in (255.0, 65535.0):
        if m <= top:
            return top
    return m


def rolling_ball_background(signal: np.ndarray, radius: int) -> np.ndarray:
    """Estimate a smooth background with the rolling-ball algorithm."""
    from skimage.restoration import rolling_ball

    radius = max(1, int(radius))
    # Work on a lightly smoothed copy so the ball does not ride on noise minima
    # (which would leave a positive bias in empty areas).
    signal = ndi.gaussian_filter(signal, 2.0)
    # Rolling ball is slow on big images; work on a downscaled copy if needed.
    scale = 1
    while max(signal.shape) / scale > 1200 and radius / scale > 8:
        scale *= 2
    if scale > 1:
        small = signal[::scale, ::scale]
        bg_small = rolling_ball(small, radius=radius / scale)
        bg = ndi.zoom(bg_small, (signal.shape[0] / small.shape[0], signal.shape[1] / small.shape[1]), order=1)
        bg = bg[: signal.shape[0], : signal.shape[1]]
        bg = np.minimum(bg, signal)
    else:
        bg = rolling_ball(signal, radius=radius)
    return bg


BACKGROUND_METHODS = ("none", "rolling_ball", "local_border", "row_median")


@dataclass
class BackgroundSettings:
    method: str = "rolling_ball"  # one of BACKGROUND_METHODS
    radius: int = 50  # rolling-ball radius (px)
    border: int = 3  # thickness of the strips above/below each box for local_border (px)


def corrected_signal(signal: np.ndarray, bg: BackgroundSettings) -> np.ndarray:
    """Apply image-wide background removal (rolling ball). Others are per box."""
    if bg.method == "rolling_ball":
        return signal - rolling_ball_background(signal, bg.radius)
    return signal


# --------------------------------------------------------------------------
# Data model
# --------------------------------------------------------------------------

ROLE_TARGET = "target"
ROLE_CONTROL = "control"
ROLE_IGNORE = "ignore"
ROLES = (ROLE_TARGET, ROLE_CONTROL, ROLE_IGNORE)


@dataclass
class Row:
    """A horizontal band row = one protein. All its boxes share width/height."""

    name: str
    width: int
    height: int
    role: str = ROLE_TARGET


@dataclass
class Band:
    row: int  # index into rows
    lane: int  # 0-based physical lane index
    cx: float  # box centre x
    cy: float  # box centre y
    user: bool = False  # placed or moved by the user: kept when detecting again
    # measurement groups: {grouping set: group}. Lanes stay as detected; a grouping set pairs boxes
    # for control normalisation however far apart they are (one group per set, several sets per box)
    tags: Dict[str, str] = field(default_factory=dict)

    def box(self, rows: Sequence[Row]):
        r = rows[self.row]
        x = int(round(self.cx - r.width / 2))
        y = int(round(self.cy - r.height / 2))
        return x, y, int(r.width), int(r.height)


@dataclass
class Analysis:
    rows: List[Row] = field(default_factory=list)  # protein groups
    bands: List[Band] = field(default_factory=list)
    lane_labels: List[str] = field(default_factory=list)  # lane group name of each physical lane
    named_lanes: List[str] = field(default_factory=list)  # lane group names the user gave (kept by auto lanes)
    ladder_row: Optional[str] = None  # DNA gel: protein-group (row) name holding the ladder bands
    method: str = "legacy"  # detection method that made the boxes ("lane" = lane-first)
    lane_geom: List[dict] = field(default_factory=list)  # lane-first: {x0, slope, half} per lane (x at mid-height)
    candidates: List[dict] = field(default_factory=list)  # lane-first: suggested boxes {x, y, w, h, score}
    formulas: List[Dict[str, str]] = field(default_factory=list)  # {name, expr, normalize}
    groupings: List[Dict[str, object]] = field(default_factory=list)  # [{name, groups: [group names in order]}]
    lane_lines: List[List[List[float]]] = field(default_factory=list)  # blue lane lines: polylines [[x, y], …]
    protein_lines: List[Dict[str, object]] = field(default_factory=list)  # red lines {row, x0, y0, x1, y1}
    lane_roles: List[str] = field(default_factory=list)  # per lane: sample · marker · exclude
    # 1.5.0: lanes loaded from another blot and linked to it: {"doc": ImageDoc.uid, "start": k,
    # "name": its name when linked}: this blot's lane j is that blot's lane j + k (Figure lines them up)
    lane_link: Optional[Dict[str, object]] = None

    @property
    def n_lanes(self) -> int:
        n = max((b.lane for b in self.bands), default=-1) + 1
        return max(n, len(self.lane_labels))

    def ensure_lane_labels(self):
        n = self.n_lanes
        used = set(self.lane_labels)
        k = 1
        while len(self.lane_labels) < n:
            while f"L{k}" in used:
                k += 1
            self.lane_labels.append(f"L{k}")
            used.add(f"L{k}")

    def lane_groups(self) -> List[str]:
        """Lane group names in left-to-right order (each once)."""
        out = []
        for name in self.lane_labels:
            if name not in out:
                out.append(name)
        return out

    def band_ids(self) -> Dict[int, str]:
        """``id(band) -> ID`` built from the protein and lane group names.

        Bands sharing a protein and lane group (replicate lanes, or several
        bands of one protein in a lane) get ``_1``, ``_2`` … suffixes.
        """
        self.ensure_lane_labels()
        base = {}
        for b in self.bands:
            base[id(b)] = f"{_safe_name(self.rows[b.row].name)}_{_safe_name(self.lane_labels[b.lane])}"
        count: Dict[str, int] = {}
        for v in base.values():
            count[v] = count.get(v, 0) + 1
        # unique IDs first, then numbered duplicates (skipping numbers already taken)
        out = {k: v for k, v in base.items() if count[v] == 1}
        used = set(out.values())
        nxt: Dict[str, int] = {}
        for b in sorted(self.bands, key=lambda b: (b.row, b.lane, b.cy)):
            v = base[id(b)]
            if count[v] == 1:
                continue
            k = nxt.get(v, 1)
            while f"{v}_{k}" in used:
                k += 1
            out[id(b)] = f"{v}_{k}"
            used.add(out[id(b)])
            nxt[v] = k + 1
        return out

    def band_id(self, band: Band) -> str:
        return self.band_ids()[id(band)]

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Analysis":
        a = cls()
        a.rows = [Row(**r) for r in d.get("rows", [])]
        a.bands = [Band(**{k: b[k] for k in ("row", "lane", "cx", "cy", "user") if k in b}, tags=dict(b.get("tags") or {}))
                   for b in d.get("bands", [])]
        a.groupings = [{"name": g["name"], "groups": list(g.get("groups", []))} for g in d.get("groupings", [])]
        pins = [(bd, b.get("pin")) for bd, b in zip(a.bands, d.get("bands", [])) if b.get("pin")]
        if pins:  # 0.9.4 moved hand-made lanes; now they are a grouping set and the lanes stay
            for bd, pin in pins:
                set_group(a, [bd], OLD_PIN_SET, pin)
        a.lane_labels = list(d.get("lane_labels", []))
        a.named_lanes = list(d.get("named_lanes", []))
        a.ladder_row = d.get("ladder_row")
        a.method = d.get("method", "legacy")
        a.lane_geom = [dict(x) for x in d.get("lane_geom", [])]
        a.candidates = [dict(x) for x in d.get("candidates", [])]
        a.formulas = [dict(f) for f in d.get("formulas", [])]
        a.lane_lines = [[[float(x), float(y)] for x, y in ln] for ln in d.get("lane_lines", [])]
        a.protein_lines = [dict(p) for p in d.get("protein_lines", [])]
        a.lane_roles = list(d.get("lane_roles", []))
        ln = d.get("lane_link")
        a.lane_link = dict(ln) if isinstance(ln, dict) and ln.get("doc") else None
        sync_groupings(a)
        return a

    def remove_row(self, idx: int):
        self.bands = [b for b in self.bands if b.row != idx]
        for b in self.bands:
            if b.row > idx:
                b.row -= 1
        del self.rows[idx]

    def sort(self):
        """Sort rows top->bottom and renumber lanes left->right."""
        order = sorted(range(len(self.rows)), key=lambda i: self._row_y(i))
        remap = {old: new for new, old in enumerate(order)}
        self.rows = [self.rows[i] for i in order]
        for b in self.bands:
            b.row = remap[b.row]
        self.bands.sort(key=lambda b: (b.row, b.lane, b.cx))

    def _row_y(self, idx):
        ys = [b.cy for b in self.bands if b.row == idx]
        return float(np.mean(ys)) if ys else 1e9


# --------------------------------------------------------------------------
# Detection
# --------------------------------------------------------------------------

@dataclass
class DetectSettings:
    invert: Optional[bool] = None  # None = auto
    smooth_sigma: float = 1.5
    sensitivity: float = 1.0  # >1 finds fainter bands, <1 only strong ones
    min_area: int = 30
    pad: int = 3  # padding added around detected bands (px)
    exclude_edge: int = 0  # ignore objects within this many px of left/right edge (ladder)
    fill_missing_lanes: bool = True  # add boxes in rows where a lane has no detected band
    snap_to_lanes: bool = True  # centre every box horizontally on its lane
    refine_vertical: bool = False  # slide each box up/down onto its band
    # Detection works on a contrast-adjusted copy (percentile stretch + gamma) so
    # faint bands are found and boxed; measurement never uses this copy.
    lut_gamma: float = 0.6  # 1.0 = linear (no LUT)
    lut_low: float = 0.5  # percentile mapped to 0
    lut_high: float = 99.8  # percentile mapped to 1
    # rows present in fewer than this fraction of lanes are dropped as smears/specks
    # (0 keeps every row, e.g. the many ladder bands of a DNA gel)
    min_row_fraction: float = 0.3
    # DNA gel: objects wider than this fraction of the image are gel/tray edges, not bands
    max_width_fraction: Optional[float] = None
    drop_wells: bool = False  # DNA gel: drop the row of wells at the top
    min_peak_fraction: float = 0.0  # DNA gel: drop objects weaker than this fraction of the strong bands
    split_rows: bool = False  # DNA gel: split objects at horizontal valleys (closely spaced ladder bands)


def detection_image(signal: np.ndarray, settings: "DetectSettings") -> np.ndarray:
    """Contrast-stretched working copy used only to find bands (gamma < 1 lifts faint bands)."""
    lo, hi = np.percentile(signal, [settings.lut_low, settings.lut_high])
    x = np.clip((signal - lo) / max(hi - lo, 1e-12), 0.0, 1.0)
    g = float(settings.lut_gamma)
    return x if abs(g - 1.0) < 1e-9 else x ** g


def _threshold(img: np.ndarray, sensitivity: float) -> float:
    """Noise-based threshold: membrane median + k * robust noise, k shrinks with sensitivity."""
    from skimage.filters import threshold_otsu

    vals = img[np.isfinite(img)]
    if vals.size == 0 or vals.max() <= vals.min():
        return float("inf")
    t_otsu = threshold_otsu(vals)
    low = vals[vals < t_otsu]
    if low.size < 10:
        return float(t_otsu)
    med = float(np.median(low))
    mad = float(np.median(np.abs(low - med))) * 1.4826
    span = float(np.percentile(vals, 99.9)) - med
    noise = max(mad, 0.01 * span, 1e-9)
    return med + 8.0 * noise / max(sensitivity, 1e-3)


def _remove_lines(mask: np.ndarray) -> np.ndarray:
    """Remove straight lines that cross (almost) the whole image, e.g. panel borders."""
    H, W = mask.shape
    mask = mask.copy()
    # include the blurred edges of each line (+-2 px)
    rows = ndi.binary_dilation(mask.mean(axis=1) > 0.92, iterations=2)
    cols = ndi.binary_dilation(mask.mean(axis=0) > 0.92, iterations=2)
    mask[rows, :] = False
    mask[:, cols] = False
    return mask


def detect_bands(signal: np.ndarray, settings: DetectSettings, row_names: Optional[List[str]] = None) -> Analysis:
    """Find bands, group them into rows and lanes and give each row a common box size."""
    from skimage.measure import label, regionprops
    from skimage.morphology import opening

    work = detection_image(signal, settings)
    img = ndi.gaussian_filter(work, settings.smooth_sigma) if settings.smooth_sigma > 0 else work
    t = _threshold(img, settings.sensitivity)
    mask = _remove_lines(img > t)
    # Remove thin specks and scratches.
    mask = opening(mask, np.ones((3, 3), bool))
    lab = label(mask)
    H, W = signal.shape
    regs = []
    props = [rp for rp in regionprops(lab, intensity_image=img) if rp.area >= max(1, settings.min_area)]
    # gels: lanes are separate, so an object spanning a large part of the width is an edge
    max_w = settings.max_width_fraction * W if settings.max_width_fraction else None
    for rp in props:
        y0, x0, y1, x1 = rp.bbox
        w, h = x1 - x0, y1 - y0
        if max_w is not None and w > max_w:
            continue
        if h <= max(6, 0.02 * H) and w > 0.6 * W:  # thin line across the membrane: panel border
            continue
        if h > 0.5 * H:
            continue
        # Bands of neighbouring lanes often touch and form one long object: split it
        # at the valleys of its column intensity profile.
        sub = np.where(lab[y0:y1, x0:x1] == rp.label, img[y0:y1, x0:x1], 0.0)
        if settings.split_rows:
            for sy0, sy1 in _split_rows(sub):
                if sy1 - sy0 < 2:
                    continue
                piece = sub[sy0:sy1]
                npx = int((piece > 0).sum())
                if npx < max(1, settings.min_area) // 2:
                    continue
                cols = np.nonzero(piece.sum(axis=0) > 0)[0]
                wy = piece.sum(axis=1)
                cy = y0 + sy0 + float((np.arange(sy1 - sy0) * wy).sum() / max(wy.sum(), 1e-12))
                ax0, ax1 = x0 + int(cols.min()), x0 + int(cols.max()) + 1
                if settings.exclude_edge and (ax0 < settings.exclude_edge or ax1 > W - settings.exclude_edge):
                    continue
                regs.append(dict(x0=ax0, x1=ax1, y0=y0 + sy0, y1=y0 + sy1, cx=(ax0 + ax1) / 2, cy=cy, area=npx))
            continue
        for sx0, sx1 in _split_columns(sub, h):
            ssub = sub[:, sx0:sx1]
            npx = int((ssub > 0).sum())
            if npx < max(1, settings.min_area) // 2:
                continue
            ys = np.nonzero(ssub.sum(axis=1) > 0)[0]
            wy = ssub.sum(axis=1)
            cy = y0 + float((np.arange(h) * wy).sum() / max(wy.sum(), 1e-12))
            ax0, ax1 = x0 + sx0, x0 + sx1
            if settings.exclude_edge and (ax0 < settings.exclude_edge or ax1 > W - settings.exclude_edge):
                continue
            regs.append(dict(x0=ax0, x1=ax1, y0=y0 + int(ys.min()), y1=y0 + int(ys.max()) + 1, cx=(ax0 + ax1) / 2, cy=cy, area=npx))
    regs = regs if settings.max_width_fraction else _split_by_pitch(regs)
    return _build_analysis(regs, settings, row_names, signal)


def _estimate_pitch(regs) -> float:
    """Typical lane spacing: median gap between horizontally adjacent bands of one row."""
    if len(regs) < 2:
        return 0.0
    heights = np.array([r["y1"] - r["y0"] for r in regs], float)
    rows = _cluster_1d([r["cy"] for r in regs], max(2.0, 0.6 * float(np.median(heights))))
    gaps = []
    for c in rows:
        xs = sorted(regs[i]["cx"] for i in c)
        gaps += list(np.diff(xs))
    return float(np.median(gaps)) if gaps else 0.0


def _split_by_pitch(regs):
    """Split objects spanning several lanes into equal lane-sized pieces."""
    pitch = _estimate_pitch(regs)
    if pitch <= 0:
        return regs
    out = []
    for r in regs:
        w = r["x1"] - r["x0"]
        n = int(round(w / pitch))
        if n >= 2 and w > 1.5 * pitch:
            step = w / n
            for k in range(n):
                x0 = r["x0"] + k * step
                out.append(dict(r, x0=x0, x1=x0 + step, cx=x0 + step / 2, area=r["area"] / n))
        else:
            out.append(r)
    return out


def _split_columns(sub: np.ndarray, h: int):
    """Split a region horizontally at intensity valleys; returns [(x0, x1), ...]."""
    from scipy.signal import find_peaks

    w = sub.shape[1]
    prof = ndi.gaussian_filter1d(sub.sum(axis=0), max(1.0, h / 4))
    if w < 2.5 * max(h, 4) or prof.max() <= 0:
        return [(0, w)]
    peaks, _ = find_peaks(prof, distance=max(3, int(1.2 * h)), prominence=0.05 * prof.max())
    if len(peaks) < 2:
        return [(0, w)]
    cuts = [0]
    for p0, p1 in zip(peaks[:-1], peaks[1:]):
        cuts.append(int(p0 + np.argmin(prof[p0:p1])))
    cuts.append(w)
    return [(a, b) for a, b in zip(cuts[:-1], cuts[1:]) if b > a]


def _split_rows(sub: np.ndarray):
    """Split a region vertically at intensity valleys (bands of a ladder lying close together)."""
    from scipy.signal import find_peaks

    h = sub.shape[0]
    prof = ndi.gaussian_filter1d(sub.sum(axis=1), 1.0)
    if h < 8 or prof.max() <= 0:
        return [(0, h)]
    peaks, _ = find_peaks(prof, distance=4, prominence=0.15 * prof.max())
    if len(peaks) < 2:
        return [(0, h)]
    cuts = [0]
    for p0, p1 in zip(peaks[:-1], peaks[1:]):
        cuts.append(int(p0 + np.argmin(prof[p0:p1])))
    cuts.append(h)
    return [(a, b) for a, b in zip(cuts[:-1], cuts[1:]) if b > a]


def merge_bands(a: Analysis, bands: Sequence[Band]) -> int:
    """Merge the selected boxes. Several boxes in one lane (e.g. one band split in two rows,
    selected across lanes) merge lane by lane; one box per lane merges into a single box.
    The merged box covers all of them; its row grows to that size (rows keep one box size).
    Returns the number of boxes made."""
    bands = list(bands)
    if len(bands) < 2:
        return 0
    by_lane: Dict[int, List[Band]] = {}
    for b in bands:
        by_lane.setdefault(b.lane, []).append(b)
    groups = [g for g in by_lane.values() if len(g) > 1] or [bands]
    rows_used = [b.row for g in groups for b in g]
    target = max(set(rows_used), key=lambda r: (rows_used.count(r), -r))
    made = []
    need_w, need_h = a.rows[target].width, a.rows[target].height
    for g in groups:
        boxes = [b.box(a.rows) for b in g]
        x0 = min(x for x, _, _, _ in boxes)
        y0 = min(y for _, y, _, _ in boxes)
        x1 = max(x + w for x, _, w, _ in boxes)
        y1 = max(y + h for _, y, _, h in boxes)
        need_w, need_h = max(need_w, x1 - x0), max(need_h, y1 - y0)
        lanes = [b.lane for b in g]
        tags: Dict[str, str] = {}
        for b in g:  # the merged box keeps the measurement groups of the boxes it is made of
            for k, v in b.tags.items():
                tags.setdefault(k, v)
        made.append(Band(row=target, lane=min(set(lanes), key=lambda l: (-lanes.count(l), l)),
                         cx=(x0 + x1) / 2.0, cy=(y0 + y1) / 2.0, user=True, tags=tags))
    gone = {id(b) for g in groups for b in g}
    a.bands = [b for b in a.bands if id(b) not in gone] + made
    a.rows[target].width, a.rows[target].height = int(need_w), int(need_h)
    a.bands.sort(key=lambda b: (b.row, b.lane))
    remove_empty(a)
    return len(made)


def _cluster_1d(values: Sequence[float], gap: float) -> List[List[int]]:
    order = np.argsort(values)
    clusters: List[List[int]] = []
    last = None
    for i in order:
        v = values[i]
        if last is None or v - last > gap:
            clusters.append([int(i)])
        else:
            clusters[-1].append(int(i))
        last = v
    return clusters


def _linear_extent(signal: np.ndarray, m, frac: float = 0.1) -> int:
    """Vertical extent of one band on the linear signal: first to last row whose
    lane-mean rises above ``frac`` of the band's peak (over the local baseline)."""
    H, W = signal.shape
    x0, x1 = int(max(0, m["x0"])), int(min(W, m["x1"]))
    hh = m["y1"] - m["y0"]
    y0, y1 = int(max(0, m["y0"] - hh // 2)), int(min(H, m["y1"] + hh // 2))
    if x1 - x0 < 2 or y1 - y0 < 3:
        return 0
    # middle half of the band's width avoids the rounded band ends
    q = (x1 - x0) // 4
    prof = signal[y0:y1, x0 + q:x1 - q if x1 - q > x0 + q else x1].mean(axis=1)
    base = float(np.percentile(prof, 10))
    peak_i = int(np.argmax(prof))
    peak = float(prof[peak_i]) - base
    if peak <= 0:
        return 0
    # first to last row above the level: keeps both bands of a doublet together
    idx = np.nonzero(prof - base > frac * peak)[0]
    return int(idx.max() - idx.min() + 1)


def _build_analysis(regs, settings: DetectSettings, row_names, signal: np.ndarray, _refiltered: bool = False) -> Analysis:
    a = Analysis()
    if not regs:
        return a
    # ---- rows: cluster by vertical centre
    heights = np.array([r["y1"] - r["y0"] for r in regs], float)
    row_gap = max(2.0, 0.6 * float(np.median(heights)))
    row_clusters = _cluster_1d([r["cy"] for r in regs], row_gap)
    row_clusters.sort(key=lambda c: np.mean([regs[i]["cy"] for i in c]))

    # ---- lanes: cluster by horizontal centre across all rows
    widths = np.array([r["x1"] - r["x0"] for r in regs], float)
    lane_gap = max(2.0, 0.5 * float(np.median(widths)))
    lane_clusters = _cluster_1d([r["cx"] for r in regs], lane_gap)
    lane_clusters.sort(key=lambda c: np.mean([regs[i]["cx"] for i in c]))
    lane_of = {}
    lane_x = []
    for li, c in enumerate(lane_clusters):
        lane_x.append(float(np.median([regs[i]["cx"] for i in c])))
        for i in c:
            lane_of[i] = li
    # rows present in only a few lanes (specks, smears) while others span many lanes
    # are noise: drop them and cluster the lanes again without them
    nl = [len({lane_of[i] for i in c}) for c in row_clusters]
    if not _refiltered and max(nl) >= 4 and settings.min_row_fraction > 0:
        keep = [c for c, n in zip(row_clusters, nl) if n >= max(2, settings.min_row_fraction * max(nl))]
        if len(keep) < len(row_clusters):
            return _build_analysis([regs[i] for c in keep for i in c], settings, row_names, signal, _refiltered=True)

    for ri, c in enumerate(row_clusters):
        members = [regs[i] for i in c]
        w = int(np.ceil(np.median([m["x1"] - m["x0"] for m in members]))) + 2 * settings.pad
        # height from the *linear* signal (the detection LUT exaggerates the faint tails)
        hs = [_linear_extent(signal, m) for m in members]
        hs = [x for x in hs if x] or [m["y1"] - m["y0"] for m in members]
        h = int(np.ceil(np.median(hs))) + 2 * settings.pad
        # Boxes cover most of a lane but never overlap the neighbouring lane.
        if len(lane_x) > 1:
            pitch = float(np.median(np.diff(lane_x)))
            w = int(min(max(w, 0.7 * pitch), 0.95 * pitch))
        name = row_names[ri] if row_names and ri < len(row_names) else f"P{ri + 1}"
        a.rows.append(Row(name=name, width=max(w, 4), height=max(h, 4)))
        seen = {}
        for i in c:
            r = regs[i]
            lane = lane_of[i]
            # If two objects of the same row fall in one lane (rare), keep the larger one.
            if lane in seen and seen[lane]["area"] >= r["area"]:
                continue
            seen[lane] = r
        for lane, r in seen.items():
            a.bands.append(Band(row=ri, lane=lane, cx=float(r["cx"]), cy=float(r["cy"])))
    if settings.snap_to_lanes:
        for b in a.bands:
            b.cx = lane_x[b.lane]
    a.ensure_lane_labels()
    if settings.fill_missing_lanes:
        fill_missing_lanes(a)
    if settings.refine_vertical:
        refine_vertical(signal, a)
    a.bands.sort(key=lambda b: (b.row, b.lane))
    return a


def fill_missing_lanes(a: Analysis) -> int:
    """Add a box to every row for each lane it lacks (so empty lanes are measured as ~0).

    The new box's centre follows the row's tilt by interpolating neighbouring bands.
    Returns the number of boxes added.
    """
    lane_x = {}
    for lane in range(a.n_lanes):
        xs = [b.cx for b in a.bands if b.lane == lane]
        if xs:
            lane_x[lane] = float(np.median(xs))
    added = 0
    for ri in range(len(a.rows)):
        members = sorted((b for b in a.bands if b.row == ri), key=lambda b: b.cx)
        if not members:
            continue
        have = {b.lane for b in members}
        mx = [b.cx for b in members]
        my = [b.cy for b in members]
        for lane, x in lane_x.items():
            if lane in have:
                continue
            cy = float(np.interp(x, mx, my))
            a.bands.append(Band(row=ri, lane=lane, cx=x, cy=cy))
            added += 1
    a.bands.sort(key=lambda b: (b.row, b.lane))
    return added


def add_band(a: Analysis, x: float, y: float) -> Band:
    """Add a band at (x, y): it joins the nearest row (by y) and nearest lane (by x)."""
    if not a.rows:
        a.rows.append(Row(name="P1", width=40, height=16))
        row = 0
    else:
        dists = []
        for i, r in enumerate(a.rows):
            ys = [b.cy for b in a.bands if b.row == i]
            cy = float(np.mean(ys)) if ys else 1e9
            dists.append((abs(cy - y), i))
        d, row = min(dists)
        if d > a.rows[row].height * 1.5:
            ref = a.rows[row]
            a.rows.append(Row(name=unique_name(f"P{len(a.rows) + 1}", [r.name for r in a.rows]), width=ref.width, height=ref.height))
            row = len(a.rows) - 1
    lane_x = lane_centers(a)
    if lane_x:
        dist, lane = min((abs(x - lx), i) for i, lx in enumerate(lane_x))
        if dist > a.rows[row].width * 0.75:
            lane = len(lane_x) if x > max(lane_x) else -1
    else:
        lane = 0
    if lane == -1:  # new leftmost lane: shift everything right
        for b in a.bands:
            b.lane += 1
        a.lane_labels.insert(0, unique_name("L0", a.lane_labels))
        lane = 0
    # replace an existing band in the same row/lane
    a.bands = [b for b in a.bands if not (b.row == row and b.lane == lane)]
    band = Band(row=row, lane=lane, cx=float(x), cy=float(y))
    a.bands.append(band)
    a.ensure_lane_labels()
    return band


def refine_vertical(img: np.ndarray, a: Analysis, search: float = 0.75) -> int:
    """Move each box up/down (within +-search*height) to where it captures the most signal.

    Boxes in lanes without a clear band keep their position. Returns the number moved.
    """
    H, W = img.shape
    moved = 0
    for b in a.bands:
        r = a.rows[b.row]
        x, y, w, h = b.box(a.rows)
        x0, x1 = max(0, x), min(W, x + w)
        rng = int(max(1, search * h))
        y0, y1 = max(0, y - rng), min(H, y + h + rng)
        if x1 <= x0 or y1 - y0 <= h:
            continue
        prof = img[y0:y1, x0:x1].mean(axis=1)
        sums = np.convolve(prof, np.ones(h), mode="valid")  # box sum at each top offset
        if sums.size < 2:
            continue
        best = int(np.argmax(sums))
        noise = float(np.median(np.abs(prof - np.median(prof)))) * 1.4826 + 1e-9
        if (prof.max() - np.median(prof)) < 4 * noise:
            continue
        new_cy = y0 + best + h / 2.0
        if abs(new_cy - b.cy) >= 0.5:
            b.cy = float(new_cy)
            moved += 1
    return moved


def unique_name(name: str, existing: Sequence[str]) -> str:
    """``name``, or ``name_2``, ``name_3`` … if it is already taken."""
    name = name.strip()
    taken = set(existing)
    if name not in taken:
        return name
    k = 2
    while f"{name}_{k}" in taken:
        k += 1
    return f"{name}_{k}"


def remove_empty(a: Analysis):
    """Drop rows without bands and empty lanes; renumber lanes left to right."""
    for ri in reversed(range(len(a.rows))):
        if not any(b.row == ri for b in a.bands):
            a.remove_row(ri)
    a.ensure_lane_labels()
    used = sorted({b.lane for b in a.bands})
    xs = {l: float(np.median([b.cx for b in a.bands if b.lane == l])) for l in used}
    order = sorted(used, key=lambda l: xs[l])
    remap = {old: new for new, old in enumerate(order)}
    a.lane_labels = [a.lane_labels[old] for old in order]
    for b in a.bands:
        b.lane = remap[b.lane]
    a.bands.sort(key=lambda b: (b.row, b.lane))


def make_row_group(a: Analysis, bands: Sequence[Band], name: str) -> str:
    """Move ``bands`` into a new protein group (row) called ``name``.

    The row's box size is the largest of the rows the bands came from. If the
    name is taken by another row it gets a numeric suffix. Returns the name used.
    """
    bands = list(bands)
    if not bands:
        return ""
    ids = {id(b) for b in bands}
    src = {b.row for b in bands}
    # a row that is entirely replaced may keep (or give up) its name
    others = [r.name for i, r in enumerate(a.rows) if any(b.row == i and id(b) not in ids for b in a.bands)]
    final = unique_name(name or "Protein", others)
    w = max(a.rows[i].width for i in src)
    h = max(a.rows[i].height for i in src)
    role = a.rows[min(src)].role
    a.rows.append(Row(name=final, width=w, height=h, role=role))
    new = len(a.rows) - 1
    for b in bands:
        b.row = new
    remove_empty(a)
    a.sort()
    return final


def make_lane_group(a: Analysis, bands: Sequence[Band], name: str) -> str:
    """Name the lane(s) of ``bands`` as one lane group.

    * One band per protein (a single column): the bands become one lane.
    * Several bands of the same protein (several columns): every lane they are
      in gets the name; those lanes are replicates of the group.
    If another lane group already uses the name it gets a numeric suffix.
    Returns the name used.
    """
    bands = list(bands)
    if not bands:
        return ""
    a.ensure_lane_labels()
    ids = {id(b) for b in bands}
    rows = [b.row for b in bands]
    multi = len(rows) != len(set(rows))
    if multi:
        lanes = {b.lane for b in bands}
    else:
        lanes = {min(b.lane for b in bands)}
        # move the selected bands into one lane; bands of the same protein that
        # were there already (not selected) move to a new lane of their own
        target = next(iter(lanes))
        spare = a.n_lanes
        for b in a.bands:
            if b.lane == target and id(b) not in ids and b.row in set(rows):
                b.lane = spare
        if any(b.lane == spare for b in a.bands):
            k = 1
            while f"L{k}" in a.lane_labels:
                k += 1
            a.lane_labels.append(f"L{k}")
        for b in bands:
            b.lane = target
    others = [lab for i, lab in enumerate(a.lane_labels) if i not in lanes]
    final = unique_name(name or "Lane", others)
    for l in lanes:
        a.lane_labels[l] = final
    if final not in a.named_lanes:
        a.named_lanes.append(final)
    remove_empty(a)
    a.named_lanes = [n for n in a.named_lanes if n in a.lane_labels]
    return final


def auto_assign_lanes(a: Analysis) -> bool:
    """Re-derive lanes from box positions: bands are clustered left to right by
    their centre x (a new lane starts where the gap exceeds half a box width).

    A lane keeps a lane group name the user gave (most common one among its
    bands); other lanes are numbered L1, L2 … by position. Returns True if the
    lanes or their names changed.
    """
    if not a.bands:
        return False
    a.ensure_lane_labels()
    if a.method == "lane" and a.lane_geom:
        return _assign_to_lane_lines(a)
    named = set(a.named_lanes)
    gap = 0.5 * float(np.median([a.rows[b.row].width for b in a.bands]))
    order = sorted(a.bands, key=lambda b: b.cx)
    clusters: List[List[Band]] = [[order[0]]]
    for b in order[1:]:
        if b.cx - clusters[-1][-1].cx > gap:
            clusters.append([b])
        else:
            clusters[-1].append(b)
    labels = []
    for k, c in enumerate(clusters):
        names = [a.lane_labels[b.lane] for b in c if a.lane_labels[b.lane] in named]
        labels.append(max(set(names), key=names.count) if names else None)
    used = {l for l in labels if l}
    for k, l in enumerate(labels):
        if l is None:
            labels[k] = unique_name(f"L{k + 1}", used)
            used.add(labels[k])
    new_lane = {id(b): k for k, c in enumerate(clusters) for b in c}
    changed = labels != a.lane_labels or any(b.lane != new_lane[id(b)] for b in a.bands)
    if changed:
        for b in a.bands:
            b.lane = new_lane[id(b)]
        a.lane_labels = labels
        a.bands.sort(key=lambda b: (b.row, b.lane))
    return changed


def _assign_to_lane_lines(a: Analysis) -> bool:
    """Lane-first results: each box belongs to the nearest lane line at its height
    (lanes may be slanted, so x alone would split them)."""
    geom = a.lane_geom
    changed = False
    for b in a.bands:
        xs = [g["x0"] + g["slope"] * (b.cy - g.get("ymid", 0.0)) for g in geom]
        lane = int(np.argmin([abs(x - b.cx) for x in xs]))
        if lane != b.lane:
            b.lane = lane
            changed = True
    while len(a.lane_labels) < len(geom):
        a.lane_labels.append(unique_name(f"L{len(a.lane_labels) + 1}", a.lane_labels))
    if changed:
        a.bands.sort(key=lambda b: (b.row, b.lane))
    return changed


# --------------------------------------------------------------------------
# Measurement groups (grouping sets): which control box goes with which target box
# --------------------------------------------------------------------------

OLD_PIN_SET = "직접 묶음"
GROUP_LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def grouping(a: Analysis, name: str) -> Optional[dict]:
    return next((g for g in a.groupings if g["name"] == name), None)


def sync_groupings(a: Analysis) -> None:
    """Every set/group used by a box is listed (in order of first appearance); empty groups go."""
    for b in a.bands:
        for sname, gname in b.tags.items():
            g = grouping(a, sname)
            if g is None:
                g = {"name": sname, "groups": []}
                a.groupings.append(g)
            if gname not in g["groups"]:
                g["groups"].append(gname)
    for g in a.groupings:
        used = {b.tags.get(g["name"]) for b in a.bands}
        g["groups"] = [x for x in g["groups"] if x in used]


def add_grouping(a: Analysis, name: str) -> str:
    final = unique_name(name or _t("묶음"), [g["name"] for g in a.groupings])
    a.groupings.append({"name": final, "groups": []})
    return final


def next_group_name(a: Analysis, sname: str) -> str:
    g = grouping(a, sname)
    used = set(g["groups"]) if g else set()
    for ch in GROUP_LETTERS:
        if ch not in used:
            return ch
    return unique_name("G", used)


def set_group(a: Analysis, bands: Sequence[Band], sname: str, gname: str) -> None:
    """Put ``bands`` in group ``gname`` of set ``sname`` (a box is in one group per set)."""
    g = grouping(a, sname)
    if g is None:
        g = {"name": sname, "groups": []}
        a.groupings.append(g)
    if gname not in g["groups"]:
        g["groups"].append(gname)
    for b in bands:
        b.tags[sname] = gname
    sync_groupings(a)


def clear_group(a: Analysis, bands: Sequence[Band], sname: str) -> None:
    for b in bands:
        b.tags.pop(sname, None)
    sync_groupings(a)


def rename_grouping(a: Analysis, old: str, new: str) -> str:
    g = grouping(a, old)
    if g is None or not new or new == old:
        return old
    new = unique_name(new, [x["name"] for x in a.groupings if x is not g])
    g["name"] = new
    for b in a.bands:
        if old in b.tags:
            b.tags[new] = b.tags.pop(old)
    return new


def rename_group(a: Analysis, sname: str, old: str, new: str) -> str:
    g = grouping(a, sname)
    if g is None or not new or new == old:
        return old
    new = unique_name(new, [x for x in g["groups"] if x != old])
    g["groups"] = [new if x == old else x for x in g["groups"]]
    for b in a.bands:
        if b.tags.get(sname) == old:
            b.tags[sname] = new
    return new


def delete_grouping(a: Analysis, sname: str) -> None:
    a.groupings = [g for g in a.groupings if g["name"] != sname]
    for b in a.bands:
        b.tags.pop(sname, None)


def group_members(a: Analysis, sname: str, gname: str) -> List[Band]:
    return [b for b in a.bands if b.tags.get(sname) == gname]


def group_status(a: Analysis, sname: str) -> List[dict]:
    """Per group of a set: its boxes, how many control/target boxes, and what is missing."""
    g = grouping(a, sname)
    out = []
    for gname in (g["groups"] if g else []):
        mem = group_members(a, sname, gname)
        roles = [a.rows[b.row].role for b in mem]
        n_c, n_t = roles.count(ROLE_CONTROL), roles.count(ROLE_TARGET)
        dup = len({b.row for b in mem}) < len(mem)
        problems = []
        if not n_c:
            problems.append(_t("Control 박스 없음"))
        if not n_t:
            problems.append(_t("Target 박스 없음"))
        if dup:
            problems.append(_t("같은 단백질 박스가 여럿 (합해서 계산)"))
        out.append({"group": gname, "bands": mem, "control": n_c, "target": n_t, "problems": problems})
    return out


def basis_view(a: Analysis, meas: List[Measurement], sname: Optional[str]):
    """Analysis and measurements seen through a grouping set: each group acts as one lane
    (boxes outside the set are left out). With no set (or an unknown one) the lanes as they are."""
    g = grouping(a, sname) if sname else None
    if g is None:
        out = [i for i, r in enumerate(a.lane_roles[: a.n_lanes]) if r != LANE_SAMPLE]
        if not out or a.ladder_row:  # gel: ladder lanes are kept apart by the Ladder row already
            return a, meas
        keep = [i for i in range(a.n_lanes) if i not in out]  # marker / excluded lanes leave the results
        new = {old: k for k, old in enumerate(keep)}
        v = Analysis(rows=a.rows, lane_labels=[a.lane_labels[i] for i in keep], named_lanes=list(a.named_lanes),
                     ladder_row=a.ladder_row, formulas=a.formulas, groupings=a.groupings)
        v.bands = [Band(row=b.row, lane=new[b.lane], cx=b.cx, cy=b.cy) for b in a.bands if b.lane in new]
        return v, [replace(m, lane=new[m.lane]) for m in meas if m.lane in new]
    order = list(g["groups"])
    ids = a.band_ids()
    lane_of = {ids[id(b)]: order.index(b.tags[sname]) for b in a.bands if b.tags.get(sname) in order}
    v = Analysis(rows=a.rows, lane_labels=order, named_lanes=list(order), ladder_row=a.ladder_row,
                 formulas=a.formulas, groupings=a.groupings)
    v.bands = [Band(row=b.row, lane=lane_of[ids[id(b)]], cx=b.cx, cy=b.cy) for b in a.bands if ids[id(b)] in lane_of]
    vm = [replace(m, lane=lane_of[m.band_id]) for m in meas if m.band_id in lane_of]
    return v, vm


def kept_lanes(a: Analysis) -> Optional[List[int]]:
    """Physical lanes kept in the results when marker / excluded lanes leave them (in order),
    or None when every lane is kept."""
    out = [i for i, r in enumerate(a.lane_roles[: a.n_lanes]) if r != LANE_SAMPLE]
    if not out or a.ladder_row:
        return None
    return [i for i in range(a.n_lanes) if i not in out]


def lanes_from_results(a: Analysis, values) -> np.ndarray:
    """Values per result lane back on the physical lanes (blank where a lane left the results)."""
    values = np.atleast_1d(np.asarray(values, float))
    keep = kept_lanes(a)
    if keep is None:
        return values
    out = np.full(a.n_lanes, np.nan)
    for j, lane in enumerate(keep):
        if j < values.size:
            out[lane] = values[j]
    return out


def group_values_on_lanes(a: Analysis, sname: str, values) -> np.ndarray:
    """Group values of a set placed under the physical lanes of each group's target boxes
    (for numbers under the lanes in the figure)."""
    g = grouping(a, sname)
    out = np.full(a.n_lanes, np.nan)
    if g is None:
        return out
    values = np.atleast_1d(np.asarray(values, float))
    for gi, gname in enumerate(g["groups"]):
        if gi >= values.size:
            break
        mem = group_members(a, sname, gname)
        lanes = {b.lane for b in mem if a.rows[b.row].role == ROLE_TARGET} or {b.lane for b in mem}
        for l in lanes:
            out[l] = values[gi]
    return out


def restore_tags(a: Analysis, tagged) -> int:
    """After detecting again: tagged = [(cx, cy, tags)] of the old boxes. The new box at that
    place (or a new box there) gets the tags back. Returns the number of boxes."""
    n = 0
    for cx, cy, tags in tagged:
        hit = next((b for b in a.bands
                    if abs(b.cx - cx) <= a.rows[b.row].width / 2 and abs(b.cy - cy) <= a.rows[b.row].height / 2), None)
        if hit is None:
            if not a.rows:
                continue
            hit = add_band(a, cx, cy)
            hit.user = True
        hit.tags.update(tags)
        n += 1
    sync_groupings(a)
    return n


# --------------------------------------------------------------------------
# Lane lines (blue, editable polylines), protein lines (red), lane roles
# --------------------------------------------------------------------------

LANE_SAMPLE, LANE_MARKER, LANE_EXCLUDE = "sample", "marker", "exclude"
LANE_ROLES = (LANE_SAMPLE, LANE_MARKER, LANE_EXCLUDE)
LANE_ROLE_LABELS = {LANE_SAMPLE: _t("시료"), LANE_MARKER: _t("마커"), LANE_EXCLUDE: _t("제외")}


def poly_x(points, y):
    """x of a polyline [[x, y], …] at height y (linear between points, straight beyond the ends)."""
    pts = sorted(points, key=lambda p: p[1])
    ys = np.array([p[1] for p in pts], float)
    xs = np.array([p[0] for p in pts], float)
    y = np.asarray(y, float)
    if len(pts) == 1:
        return np.full_like(y, xs[0])
    out = np.interp(y, ys, xs)
    lo, hi = y < ys[0], y > ys[-1]
    if np.any(lo):
        s0 = (xs[1] - xs[0]) / max(ys[1] - ys[0], 1e-9)
        out = np.where(lo, xs[0] + s0 * (y - ys[0]), out)
    if np.any(hi):
        s1 = (xs[-1] - xs[-2]) / max(ys[-1] - ys[-2], 1e-9)
        out = np.where(hi, xs[-1] + s1 * (y - ys[-1]), out)
    return out


def protein_line_y(p: dict, x) -> float:
    """y of a red protein line at x (straight through its two ends)."""
    x0, y0, x1, y1 = float(p["x0"]), float(p["y0"]), float(p["x1"]), float(p["y1"])
    if abs(x1 - x0) < 1e-9:
        return (y0 + y1) / 2.0
    return float(y0 + (y1 - y0) * (float(x) - x0) / (x1 - x0))


def lines_from_analysis(a: Analysis, shape) -> None:
    """Blue lane lines and red protein lines that match the current boxes (after detecting)."""
    H, W = shape
    lines = []
    if a.lane_geom and len(a.lane_geom) == a.n_lanes:
        from . import lanes as _lanes  # noqa: PLC0415

        for g in a.lane_geom:
            if g.get("points"):
                lines.append([[float(x), float(y)] for x, y in g["points"]])
            else:
                lines.append([[float(_lanes.lane_line_x(g, 0.0)), 0.0], [float(_lanes.lane_line_x(g, H - 1.0)), float(H - 1)]])
    else:
        for lane in range(a.n_lanes):
            pts = [(b.cx, b.cy) for b in a.bands if b.lane == lane]
            if not pts:
                continue
            x = float(np.median([p[0] for p in pts]))
            lines.append([[x, 0.0], [x, float(H - 1)]])
    a.lane_lines = lines
    a.protein_lines = []
    for ri, r in enumerate(a.rows):
        pts = [(b.cx, b.cy) for b in a.bands if b.row == ri]
        if not pts:
            continue
        xs = np.array([p[0] for p in pts], float)
        ys = np.array([p[1] for p in pts], float)
        s_, c_ = (np.polyfit(xs, ys, 1) if len(pts) >= 2 and np.ptp(xs) > 0 else (0.0, float(np.mean(ys))))
        x0 = float(max(0.0, xs.min() - r.width))
        x1 = float(min(W - 1.0, xs.max() + r.width))
        a.protein_lines.append({"row": r.name, "x0": x0, "y0": float(s_ * x0 + c_), "x1": x1, "y1": float(s_ * x1 + c_)})
    sync_lane_roles(a)


def sync_lane_roles(a: Analysis) -> None:
    n = a.n_lanes
    roles = list(a.lane_roles[:n]) + [LANE_SAMPLE] * max(0, n - len(a.lane_roles))
    for lane in ladder_lanes(a) if a.ladder_row else []:
        if lane < n:
            roles[lane] = LANE_MARKER
    a.lane_roles = roles


def lane_x_at(a: Analysis, lane: int, y: float) -> float:
    """Centre x of a lane at height y: its blue lane line, else the median of its boxes."""
    if 0 <= lane < len(a.lane_lines):
        return float(poly_x(a.lane_lines[lane], y))
    xs = [b.cx for b in a.bands if b.lane == lane]
    return float(np.median(xs)) if xs else float("nan")


def fill_row(a: Analysis, row: int) -> int:
    """ROI 박스 채우기: boxes of protein ``row`` (same size) in every lane that has none, at the
    same height as its box(es), following the red line of that protein or the lanes' slant."""
    have = [b for b in a.bands if b.row == row]
    if not have:
        return 0
    name = a.rows[row].name
    pline = next((p for p in a.protein_lines if p.get("row") == name), None)
    lanes_with = {b.lane for b in have}
    ref = have[0]
    n = 0
    for lane in range(a.n_lanes):
        if lane in lanes_with or (a.lane_roles and lane < len(a.lane_roles) and a.lane_roles[lane] == LANE_MARKER):
            continue
        y = ref.cy
        x = lane_x_at(a, lane, y)
        if not np.isfinite(x):
            continue
        if pline is not None:
            y = protein_line_y(pline, x)
            x = lane_x_at(a, lane, y)
        elif len(have) >= 2:  # follow the slant of the boxes already there
            xs = np.array([b.cx for b in have], float)
            ys = np.array([b.cy for b in have], float)
            if np.ptp(xs) > 0:
                k, c = np.polyfit(xs, ys, 1)
                y = float(k * x + c)
        a.bands.append(Band(row=row, lane=lane, cx=float(x), cy=float(y), user=True))
        n += 1
    a.bands.sort(key=lambda b: (b.row, b.lane))
    return n


DEFAULT_LADDER = [180, 130, 100, 70, 55, 40, 35, 25, 15, 10]  # kDa, top to bottom (spec 1.0)
LADDER_PRESETS_KDA = {
    "내 래더 (180–10 kDa)": DEFAULT_LADDER,
    "PageRuler Plus (250–10 kDa)": [250, 130, 100, 70, 55, 35, 25, 15, 10],
    "PageRuler (180–10 kDa)": [180, 130, 100, 70, 55, 40, 35, 25, 15, 10],
    "Precision Plus (250–10 kDa)": [250, 150, 100, 75, 50, 37, 25, 20, 15, 10],
}


def fill_ladder(n_marks: int, anchor: int, anchor_size: float, ladder: Sequence[float]) -> List[Optional[float]]:
    """Sizes of ``n_marks`` marker bands (top to bottom) when band ``anchor`` is ``anchor_size``:
    the others follow the ladder's order. Bands beyond the ladder's ends get None."""
    lad = sorted((float(v) for v in ladder), reverse=True)
    if not lad:
        return [None] * n_marks
    pos = int(np.argmin([abs(v - float(anchor_size)) for v in lad]))
    out: List[Optional[float]] = []
    for i in range(n_marks):
        j = pos + (i - anchor)
        out.append(float(lad[j]) if 0 <= j < len(lad) else None)
    out[anchor] = float(anchor_size)
    return out


def lane_centers(a: Analysis) -> List[float]:
    out = []
    for lane in range(a.n_lanes):
        xs = [b.cx for b in a.bands if b.lane == lane]
        out.append(float(np.median(xs)) if xs else float("nan"))
    return [x for x in out if not math.isnan(x)]


# --------------------------------------------------------------------------
# Measurement
# --------------------------------------------------------------------------

@dataclass
class Measurement:
    band_id: str
    row: int
    lane: int
    raw: float  # integrated intensity in the box before per-box background
    background: float  # integrated background removed from the box
    net: float  # raw - background (can be slightly negative for empty lanes)
    mean: float
    area: int


def measure(signal: np.ndarray, a: Analysis, bg: BackgroundSettings, corrected: Optional[np.ndarray] = None) -> List[Measurement]:
    """Integrated density of every band box with the chosen background removal."""
    img = corrected if corrected is not None else corrected_signal(signal, bg)
    H, W = img.shape
    out = []
    row_bg = {}
    if bg.method == "row_median":
        # Background per row = median of the strip spanning the row, excluding the
        # band boxes themselves (i.e. the membrane between lanes).
        for ri, r in enumerate(a.rows):
            members = [b for b in a.bands if b.row == ri]
            if not members:
                continue
            cy = float(np.mean([b.cy for b in members]))
            y0 = max(0, int(cy - r.height / 2))
            y1 = min(H, int(cy + r.height / 2) + 1)
            if y1 <= y0:
                continue
            strip = img[y0:y1, :]
            keep = np.ones(W, bool)
            for b in members:
                bx, _, bw, _ = b.box(a.rows)
                keep[max(0, bx):max(0, min(W, bx + bw))] = False
            vals = strip[:, keep]
            row_bg[ri] = float(np.median(vals)) if vals.size else float(np.percentile(strip, 10))
    for b in a.bands:
        x, y, w, h = b.box(a.rows)
        x0, y0 = max(0, x), max(0, y)
        x1, y1 = min(W, x + w), min(H, y + h)
        if x1 <= x0 or y1 <= y0:
            out.append(Measurement(a.band_id(b), b.row, b.lane, 0.0, 0.0, 0.0, 0.0, 0))
            continue
        patch = img[y0:y1, x0:x1]
        area = patch.size
        raw = float(patch.sum())
        if bg.method == "local_border":
            # Strips just above and below the box (the sides would sit on the
            # neighbouring part of the same band when bands are wider than the box).
            k = max(1, int(bg.border))
            above = img[max(0, y0 - k):y0, x0:x1]
            below = img[y1:min(H, y1 + k), x0:x1]
            vals = np.concatenate([above.ravel(), below.ravel()])
            per_px = float(np.median(vals)) if vals.size else 0.0
        elif bg.method == "row_median":
            per_px = row_bg.get(b.row, 0.0)
        else:
            per_px = 0.0
        bgsum = per_px * area
        net = raw - bgsum
        out.append(Measurement(a.band_id(b), b.row, b.lane, raw, bgsum, net, net / area, area))
    return out


def lane_profile(img: np.ndarray, a: Analysis, band: Band) -> np.ndarray:
    """Vertical intensity profile through a band box (mean over box width)."""
    x, y, w, h = band.box(a.rows)
    H, W = img.shape
    pad = h
    y0, y1 = max(0, y - pad), min(H, y + h + pad)
    x0, x1 = max(0, x), min(W, x + w)
    if x1 <= x0 or y1 <= y0:
        return np.zeros(0)
    return img[y0:y1, x0:x1].mean(axis=1)


# --------------------------------------------------------------------------
# Formula evaluation
# --------------------------------------------------------------------------

_BINOPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv, ast.Pow: operator.pow}
_UNOPS = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_FUNCS = {
    "sum": lambda x: np.nansum(x),
    "mean": lambda x: np.nanmean(x),
    "max": lambda x: np.nanmax(x),
    "min": lambda x: np.nanmin(x),
    "log2": np.log2,
    "log10": np.log10,
    "sqrt": np.sqrt,
}


class FormulaError(ValueError):
    pass


def _safe_name(name: str) -> str:
    """Make a group name usable in a formula: spaces and symbols -> underscore."""
    out = "".join(ch if ch.isalnum() else "_" for ch in name.strip())
    while "__" in out:
        out = out.replace("__", "_")
    out = out.strip("_")
    if not out or out[0].isdigit():
        out = "_" + out
    return out


def evaluate(expr: str, variables: Dict[str, object]):
    """Evaluate an arithmetic expression (+ - * / ** and parentheses) over named values.

    Values can be scalars or numpy arrays (per-lane vectors); numpy broadcasting applies.
    Division by zero gives NaN instead of an error.
    """
    try:
        tree = ast.parse(expr.strip(), mode="eval")
    except SyntaxError as e:
        raise FormulaError(_t("수식 문법 오류: {0}").format(e.msg)) from e

    def value(v, name):
        if isinstance(v, dict):
            raise FormulaError(_t("'{0}'은 이미지 이름입니다. {1}.변수 형태로 쓰세요 (예: {2}.Vinculin)").format(name, name, name))
        return np.asarray(v, float) if not np.isscalar(v) else float(v)

    def ev(node):
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        if isinstance(node, ast.Name):
            if node.id in variables:
                return value(variables[node.id], node.id)
            raise FormulaError(_t("알 수 없는 이름: {0}").format(node.id))
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
            # <image>.<name>: a variable of another image, e.g. I2.Vinculin
            ns = variables.get(node.value.id)
            if not isinstance(ns, dict):
                raise FormulaError(_t("알 수 없는 이미지: {0} (I1, I2 … 또는 이미지 별칭)").format(node.value.id))
            if node.attr not in ns:
                raise FormulaError(_t("알 수 없는 이름: {0}.{1}").format(node.value.id, node.attr))
            return value(ns[node.attr], f"{node.value.id}.{node.attr}")
        if isinstance(node, ast.BinOp) and type(node.op) in _BINOPS:
            with np.errstate(divide="ignore", invalid="ignore"):
                left, right = ev(node.left), ev(node.right)
                if np.ndim(left) and np.ndim(right) and np.size(left) != np.size(right):
                    raise FormulaError(_t("레인 수가 다른 값끼리 계산할 수 없습니다 ({0}개 vs {1}개 레인)").format(np.size(left), np.size(right)))
                if isinstance(node.op, ast.Div):
                    res = np.divide(left, right)
                    return np.where(np.asarray(right) == 0, np.nan, res) if np.ndim(res) else (float("nan") if right == 0 else float(res))
                return _BINOPS[type(node.op)](left, right)
        if isinstance(node, ast.UnaryOp) and type(node.op) in _UNOPS:
            return _UNOPS[type(node.op)](ev(node.operand))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _FUNCS and len(node.args) == 1:
            return _FUNCS[node.func.id](ev(node.args[0]))
        raise FormulaError(_t("허용되지 않는 수식입니다 (+ - * / ** ( ) 와 sum, mean, max, min, log2, log10, sqrt만 사용 가능)"))

    return ev(tree)


def row_vector(a: Analysis, meas: List[Measurement], row: int) -> np.ndarray:
    """Net intensity of one protein group per physical lane (bands in one lane are summed)."""
    vec = np.zeros(a.n_lanes)
    has = np.zeros(a.n_lanes, bool)
    for m in meas:
        if m.row == row:
            vec[m.lane] += m.net
            has[m.lane] = True
    vec[~has] = np.nan
    return vec


def formula_variables(a: Analysis, meas: List[Measurement]) -> Dict[str, object]:
    """Names usable in formulas.

    * Protein group (row) name, e.g. ``Vinculin`` -> per-lane vector of net intensities.
    * Band ID, e.g. ``Kras_IgG_12h`` -> one band's net intensity.
    """
    v: Dict[str, object] = {}
    for ri, r in enumerate(a.rows):
        v[_safe_name(r.name)] = row_vector(a, meas, ri)
    for m in meas:
        v.setdefault(m.band_id, m.net)
    return v


def project_variables(image_vars: Sequence[Dict[str, object]], aliases: Sequence[str] = (), base: int = 0) -> Dict[str, object]:
    """Variables for a formula spanning several images.

    Names of the *base* image are available directly (``Vinculin``); every image
    is also reachable as a namespace: ``I1.Vinculin``, ``I2.G_IgG`` or, when the
    image has an alias, ``<alias>.Vinculin``.
    """
    v: Dict[str, object] = dict(image_vars[base]) if 0 <= base < len(image_vars) else {}
    for k, iv in enumerate(image_vars):
        v[f"I{k + 1}"] = iv
    for k, iv in enumerate(image_vars):
        alias = aliases[k].strip() if k < len(aliases) and aliases[k] else ""
        if alias:
            v.setdefault(_safe_name(alias), iv)
    return v


def normalize_to_control(a: Analysis, meas: List[Measurement], target_row: int, control_row: int, reference_lane: Optional[int] = 0) -> np.ndarray:
    """target / control lane by lane, then scaled so the reference lane is 1."""
    t = row_vector(a, meas, target_row)
    c = row_vector(a, meas, control_row)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(c > 0, t / c, np.nan)
    return scale_to_reference(ratio, reference_lane)


def scale_to_reference(values, reference_lane: Optional[int]):
    values = np.asarray(values, float)
    if reference_lane is None or values.ndim == 0 or reference_lane >= values.size:
        return values
    ref = values[reference_lane]
    if not np.isfinite(ref) or ref == 0:
        return values
    return values / ref


def condition_stats(values: np.ndarray, conditions: Sequence[str], labels: Sequence[str]):
    """Average lanes that share a condition name (replicates). Returns (names, mean, sd, n)."""
    names, means, sds, ns = [], [], [], []
    order = []
    for i, c in enumerate(conditions[: len(values)]):
        key = c.strip() or labels[i]
        if key not in order:
            order.append(key)
    for key in order:
        idx = [i for i in range(len(values)) if ((conditions[i].strip() if i < len(conditions) else "") or labels[i]) == key]
        vals = np.array([values[i] for i in idx], float)
        vals = vals[np.isfinite(vals)]
        names.append(key)
        means.append(float(vals.mean()) if vals.size else float("nan"))
        sds.append(float(vals.std(ddof=1)) if vals.size > 1 else 0.0)
        ns.append(int(vals.size))
    return names, np.array(means), np.array(sds), ns


# --------------------------------------------------------------------------
# Several images: lanes aligned by lane group name
# --------------------------------------------------------------------------

def common_lane_keys(lane_keys: Sequence[Sequence[str]]) -> List[str]:
    """Ordered union of the lane keys of several images."""
    out: List[str] = []
    for keys in lane_keys:
        for k in keys:
            if k not in out:
                out.append(k)
    return out


def to_common(values, keys: Sequence[str], common: Sequence[str]) -> np.ndarray:
    """Map a per-physical-lane vector onto ``common`` keys (replicate lanes are averaged)."""
    values = np.asarray(values, float)
    out = np.full(len(common), np.nan)
    for ci, key in enumerate(common):
        vals = [values[i] for i, k in enumerate(keys) if k == key and i < values.size and np.isfinite(values[i])]
        if vals:
            out[ci] = float(np.mean(vals))
    return out


def combine_members(members: Sequence[np.ndarray], ref: Optional[int] = None):
    """Mean, SD and n over member vectors (one per image), optionally each scaled so
    element ``ref`` is 1 first. Returns (mean, sd, n, scaled_members)."""
    if not members:
        return np.zeros(0), np.zeros(0), np.zeros(0, int), []
    scaled = [scale_to_reference(m, ref) for m in members]
    M = np.vstack(scaled)
    n = np.isfinite(M).sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.where(n > 0, np.nansum(M, axis=0) / np.maximum(n, 1), np.nan)
        dev = np.where(np.isfinite(M), (M - mean) ** 2, 0.0).sum(axis=0)
        sd = np.where(n > 1, np.sqrt(dev / np.maximum(n - 1, 1)), 0.0)
    return mean, sd, n, scaled


# --------------------------------------------------------------------------
# Image orientation / crop (applied before detection and measurement)
# --------------------------------------------------------------------------

def default_transform() -> dict:
    return {"rot90": 0, "angle": 0.0, "crop": None, "region": None, "region_tag": ""}


def place_marker_region(marker: np.ndarray, m_reg, b_reg, shape) -> np.ndarray:
    """A marker photo whose blot sits elsewhere than on the blot photo: its region ``m_reg``
    (marker pixels) is scaled onto the blot region ``b_reg`` of a canvas the blot photo's
    ``shape`` (filled with the marker's median), so the blot's region crop shows it."""
    from scipy import ndimage as _ndi

    H, W = shape
    out = np.full((H, W), float(np.median(marker)), dtype=float)
    mx0, my0, mx1, my1 = (int(round(v)) for v in m_reg)
    bx0, by0, bx1, by1 = (int(round(v)) for v in b_reg)
    mx0, mx1 = sorted((max(0, mx0), min(marker.shape[1], mx1)))
    my0, my1 = sorted((max(0, my0), min(marker.shape[0], my1)))
    bx0, bx1 = sorted((max(0, bx0), min(W, bx1)))
    by0, by1 = sorted((max(0, by0), min(H, by1)))
    if mx1 - mx0 < 2 or my1 - my0 < 2 or bx1 - bx0 < 2 or by1 - by0 < 2:
        return out
    part = marker[my0:my1, mx0:mx1].astype(float)
    z = _ndi.zoom(part, ((by1 - by0) / part.shape[0], (bx1 - bx0) / part.shape[1]), order=1)
    h, w = min(z.shape[0], by1 - by0), min(z.shape[1], bx1 - bx0)
    out[by0:by0 + h, bx0:bx0 + w] = z[:h, :w]
    return out


def apply_transform(img: np.ndarray, tf: Optional[dict]) -> np.ndarray:
    """Rotate by quarter turns, then by a fine angle (degrees, counter-clockwise),
    then crop ``[x0, y0, x1, y1]`` (in the rotated image).

    Quarter turns are exact; a fine angle interpolates linearly (sums of
    intensity are preserved up to interpolation). Areas rotated in from
    outside get the image median.
    """
    if not tf:
        return img
    reg = tf.get("region")  # 1.2: one blot of several on the photo, [x0, y0, x1, y1] in the file's pixels
    if reg:
        H0, W0 = img.shape[:2]
        x0, y0, x1, y1 = (int(round(v)) for v in reg)
        x0, x1 = sorted((max(0, min(W0, x0)), max(0, min(W0, x1))))
        y0, y1 = sorted((max(0, min(H0, y0)), max(0, min(H0, y1))))
        if x1 - x0 >= 8 and y1 - y0 >= 8:
            img = img[y0:y1, x0:x1]
    out = np.rot90(img, k=int(tf.get("rot90", 0)) % 4)
    ang = float(tf.get("angle", 0.0) or 0.0)
    if abs(ang) > 1e-6:
        out = ndi.rotate(out, ang, axes=(1, 0), reshape=True, order=1, mode="constant", cval=float(np.median(out)))
    crop = tf.get("crop")
    if crop:
        H, W = out.shape[:2]
        x0, y0, x1, y1 = (int(round(v)) for v in crop)
        x0, x1 = sorted((max(0, min(W, x0)), max(0, min(W, x1))))
        y0, y1 = sorted((max(0, min(H, y0)), max(0, min(H, y1))))
        if x1 - x0 >= 8 and y1 - y0 >= 8:
            out = out[y0:y1, x0:x1]
    return np.ascontiguousarray(out)


def line_angle(x0, y0, x1, y1) -> float:
    """Fine rotation (degrees) that makes the line (x0,y0)-(x1,y1) horizontal."""
    import math

    ang = math.degrees(math.atan2(y1 - y0, x1 - x0))
    # a line drawn right-to-left means the same direction
    if ang > 90:
        ang -= 180
    elif ang < -90:
        ang += 180
    return ang


def _rotation(shape, ang):
    """What ndimage.rotate(img, ang, reshape=True) does to coordinates: (R, offset, output shape),
    input (row, col) = R @ output (row, col) + offset."""
    a = np.deg2rad(float(ang))
    c, s = np.cos(a), np.sin(a)
    R = np.array([[c, s], [-s, c]])
    iy, ix = shape[:2]
    ob = R @ np.array([[0, 0, iy, iy], [0, ix, 0, ix]])
    osh = (np.ptp(ob, axis=1) + 0.5).astype(int)
    off = (np.array([iy, ix], float) - 1) / 2 - R @ ((osh - 1) / 2)
    return R, off, (int(osh[0]), int(osh[1]))


def rotated_shape(shape, ang) -> Tuple[int, int]:
    if abs(float(ang)) <= 1e-6:
        return int(shape[0]), int(shape[1])
    return _rotation(shape, ang)[2]


def map_points(points, base_shape, tf_old: dict, tf_new: dict):
    """Image positions [(x, y), …] shown under ``tf_old`` → the same spots of the blot under ``tf_new``.

    ``base_shape`` is the picture before the fine angle (region and quarter turns applied);
    the two transforms may differ in fine angle and crop only (1.4.2: level by a protein line)."""
    out = []
    a0, a1 = float(tf_old.get("angle", 0.0) or 0.0), float(tf_new.get("angle", 0.0) or 0.0)
    c0, c1 = tf_old.get("crop"), tf_new.get("crop")
    r0 = _rotation(base_shape, a0) if abs(a0) > 1e-6 else None
    r1 = _rotation(base_shape, a1) if abs(a1) > 1e-6 else None
    for x, y in points:
        x, y = float(x) + (c0[0] if c0 else 0), float(y) + (c0[1] if c0 else 0)
        if r0 is not None:  # back to the picture before the fine angle
            iy, ix = r0[0] @ np.array([y, x]) + r0[1]
            y, x = float(iy), float(ix)
        if r1 is not None:
            oy, ox = np.linalg.solve(r1[0], np.array([y, x]) - r1[1])
            y, x = float(oy), float(ox)
        out.append((x - (c1[0] if c1 else 0), y - (c1[1] if c1 else 0)))
    return out


# --------------------------------------------------------------------------
# DNA gel mode
# --------------------------------------------------------------------------

MODE_WESTERN = "western"
MODE_GEL = "gel"
LADDER_MIN_BANDS = 5

LADDER_PRESETS = {  # top (largest) to bottom, bp
    "1 kb DNA ladder": [10000, 8000, 6000, 5000, 4000, 3000, 2000, 1500, 1000, 500],
    "1 kb Plus DNA ladder": [15000, 10000, 8000, 7000, 6000, 5000, 4000, 3000, 2000, 1500, 1000, 700, 500, 400, 300, 200, 75],
    "100 bp DNA ladder": [1517, 1200, 1000, 900, 800, 700, 600, 500, 400, 300, 200, 100],
    "50 bp DNA ladder": [1350, 916, 766, 700, 650, 600, 550, 500, 450, 400, 350, 300, 250, 200, 150, 100, 50],
}


def gel_settings(base: Optional[DetectSettings] = None) -> DetectSettings:
    """Detection settings for a gel: keep every band row, no filled-in empty boxes."""
    import dataclasses

    s = dataclasses.replace(base) if base is not None else DetectSettings()
    s.min_row_fraction = 0.0
    s.fill_missing_lanes = False
    s.max_width_fraction = 0.25
    s.drop_wells = True
    s.min_peak_fraction = 0.08
    s.split_rows = True
    return s


def _drop_faint(a: Analysis, work: np.ndarray, frac: float) -> int:
    """Remove boxes whose peak (on the detection image) is below ``frac`` of the strong bands
    (tray edges, specks); faint real bands are usually well above that."""
    if frac <= 0 or not a.bands:
        return 0
    H, W = work.shape
    peaks = {}
    for b in a.bands:
        x, y, w, h = b.box(a.rows)
        patch = work[max(0, y):min(H, y + h), max(0, x):min(W, x + w)]
        peaks[id(b)] = float(patch.max()) if patch.size else 0.0
    high = float(np.percentile(list(peaks.values()), 90))
    keep = [b for b in a.bands if peaks[id(b)] >= frac * high]
    n = len(a.bands) - len(keep)
    if n:
        a.bands = keep
        remove_empty(a)
    return n


def _drop_well_row(a: Analysis) -> bool:
    """Remove the wells: the topmost row, present in (almost) every lane, above all other bands."""
    if len(a.rows) < 2:
        return False
    ys = {i: a._row_y(i) for i in range(len(a.rows))}
    top = min(ys, key=ys.get)
    lanes_top = {b.lane for b in a.bands if b.row == top}
    if len(lanes_top) < max(3, 0.8 * a.n_lanes):
        return False
    a.bands = [b for b in a.bands if b.row != top]
    remove_empty(a)
    return True


def ladder_lanes(a: Analysis) -> List[int]:
    if not a.ladder_row:
        return []
    ri = next((i for i, r in enumerate(a.rows) if r.name == a.ladder_row), None)
    return sorted({b.lane for b in a.bands if b.row == ri}) if ri is not None else []


def lane_band_counts(a: Analysis) -> Dict[int, int]:
    out: Dict[int, int] = {}
    for b in a.bands:
        out[b.lane] = out.get(b.lane, 0) + 1
    return out


def guess_ladder_lanes(a: Analysis) -> List[int]:
    """Lanes that look like a DNA ladder: many separate bands, clearly more than the others."""
    counts = lane_band_counts(a)
    if not counts:
        return []
    med = float(np.median(list(counts.values())))
    return sorted(l for l, n in counts.items() if n >= LADDER_MIN_BANDS and n >= 2 * max(med, 1))


def set_ladder_lanes(a: Analysis, lanes: Sequence[int], name: str = "Ladder") -> None:
    """Put every band of ``lanes`` into the ladder group (ignored in quantification),
    and give those lanes ladder names (M, M2 …) unless the user named them."""
    lanes = set(lanes)
    cur = set(ladder_lanes(a))
    # lanes no longer ladders: their bands go back to ordinary groups
    if a.ladder_row and cur - lanes:
        ri = next(i for i, r in enumerate(a.rows) if r.name == a.ladder_row)
        back = [b for b in a.bands if b.row == ri and b.lane not in lanes]
        if back:
            make_row_group(a, back, unique_name("B", [r.name for r in a.rows]))
    bands = [b for b in a.bands if b.lane in lanes]
    if not bands:
        a.ladder_row = None if not lanes else a.ladder_row
        remove_empty(a)
        return
    a.ladder_row = make_row_group(a, bands, a.ladder_row or name)
    ri = next(i for i, r in enumerate(a.rows) if r.name == a.ladder_row)
    a.rows[ri].role = ROLE_IGNORE
    remove_empty(a)
    a.ensure_lane_labels()
    k = 1
    for l in ladder_lanes(a):
        if a.lane_labels[l] not in a.named_lanes:
            a.lane_labels[l] = unique_name("M" if k == 1 else f"M{k}", [x for i, x in enumerate(a.lane_labels) if i != l])
        k += 1


def ladder_band_ys(a: Analysis) -> List[float]:
    """Band heights of the ladder (median over ladder lanes, top to bottom)."""
    lanes = ladder_lanes(a)
    if not lanes:
        return []
    ri = next(i for i, r in enumerate(a.rows) if r.name == a.ladder_row)
    per_lane = [sorted(b.cy for b in a.bands if b.row == ri and b.lane == l) for l in lanes]
    ref = max(per_lane, key=len)
    return [float(y) for y in ref]


def gel_detection_image(signal: np.ndarray) -> np.ndarray:
    """Thin horizontal bands only: signal minus its vertical grey opening (white top-hat).

    Removes the gel/tray plateau, its edges and vertical smears, which a rolling
    ball leaves behind in gel photos. Used to *find* bands, never to measure.
    """
    L = max(15, int(signal.shape[0] / 25))
    return signal - ndi.grey_opening(signal, size=(L, 1))


def blank_wells(work: np.ndarray, sensitivity: float = 1.0) -> list:
    """Blank the strips of wells (and the gel's top edge) on the detection image, in place.

    Wells show up in every lane, also the empty ones, as rings or slots: thin
    horizontal strips in the top 30% of the image where the bright structure
    covers much of the width. Returns the blanked row ranges.
    """
    H, W = work.shape
    t = _threshold(ndi.gaussian_filter(work, 1.0), sensitivity)
    cov = ndi.uniform_filter1d((work > t).mean(axis=1), 5)
    top = int(0.3 * H)
    base = float(np.median(cov))
    hi, lo = max(0.2, 3 * base), max(0.06, 1.5 * base)
    out = []
    # straight lines across (almost) the whole width anywhere (gel/tray edges): never a row of bands,
    # which always leaves gaps between the lanes
    line = cov > 0.85
    if line.any():
        lab_, n = ndi.label(line)
        for k in range(1, n + 1):
            ys = np.nonzero(lab_ == k)[0]
            a_, b_ = max(0, ys.min() - 4), min(H, ys.max() + 5)
            work[a_:b_, :] = 0.0
            out.append((a_, b_))
        cov = ndi.uniform_filter1d((work > t).mean(axis=1), 5)
    y = 0
    while y < top:
        if cov[y] <= lo:
            y += 1
            continue
        y0 = y
        while y < H and cov[y] > lo:
            y += 1
        y1 = y
        if cov[y0:y1].max() > hi and (y1 - y0) <= 0.15 * H:
            a_, b_ = max(0, y0 - 3), min(H, y1 + 3)
            work[a_:b_, :] = 0.0
            out.append((a_, b_))
    return out


def _lane_peak_regions(work: np.ndarray, lanes, sensitivity: float = 1.0) -> list:
    """Bands of each lane from its vertical profile: peaks relative to the lane's own strongest band
    (ladders have bands much weaker than the sample bands next to them)."""
    from scipy.signal import find_peaks, peak_widths

    Ts = ndi.gaussian_filter(work, 1.0)
    vals = Ts[Ts > 0]
    noise = float(np.median(np.abs(vals - np.median(vals)))) * 1.4826 if vals.size else 0.0
    profs = []
    for x0, x1 in lanes:
        q = max(0, (x1 - x0) // 5)
        profs.append(Ts[:, x0 + q:max(x0 + q + 1, x1 - q)].mean(axis=1))
    high = float(np.percentile([p.max() for p in profs], 90)) if profs else 0.0
    # columns between the lanes: a horizontal line (gel or tray edge) shows there too, a band does not
    H, W = Ts.shape
    in_lane = np.zeros(W, bool)
    for x0, x1 in lanes:
        in_lane[x0:x1] = True
    span = np.zeros(W, bool)
    if lanes:
        span[min(x0 for x0, _ in lanes):max(x1 for _, x1 in lanes)] = True
    gap_cols = np.nonzero(span & ~in_lane)[0]
    gap_prof = Ts[:, gap_cols].mean(axis=1) if gap_cols.size else np.zeros(H)
    regs = []
    for (x0, x1), prof in zip(lanes, profs):
        lane_max = float(prof.max())
        if lane_max <= 0:
            continue
        prom = max(0.12 * lane_max, 3.0 * noise) / max(sensitivity, 1e-3)
        floor = max(4.0 * noise, 0.04 * high) / max(sensitivity, 1e-3)
        peaks, _ = find_peaks(prof, distance=4, prominence=prom, height=floor)
        if not len(peaks):
            continue
        _, _, left, right = peak_widths(prof, peaks, rel_height=0.5)
        for pk, a_, b_ in zip(peaks, left, right):
            if gap_prof[pk] > 0.5 * prof[pk]:
                continue  # a line across the gel, not a band
            row = Ts[pk, x0:x1]
            if row.size and (row > 0.5 * row.max()).mean() < 0.4:
                continue  # a speck: a band fills most of the lane width
            half = max(2.0, (b_ - a_) / 2.0)
            y0, y1 = int(np.floor(pk - half)), int(np.ceil(pk + half)) + 1
            regs.append(dict(x0=x0, x1=x1, y0=y0, y1=y1, cx=(x0 + x1) / 2, cy=float(pk), area=(x1 - x0) * (y1 - y0)))
    return regs


def detect_gel(signal: np.ndarray, settings: Optional[DetectSettings] = None) -> Analysis:
    """Lane-centric detection for DNA gels: every band row is kept, ladder lanes are found
    and grouped as 'Ladder' (role: ignore), sample band rows are named B1, B2 … top to bottom."""
    st = gel_settings(settings)
    work = gel_detection_image(signal)
    if st.drop_wells:
        blank_wells(work, st.sensitivity)
    first = detect_bands(work, st)  # finds the lanes
    _drop_faint(first, work, st.min_peak_fraction)
    if st.drop_wells:
        _drop_well_row(first)
    lanes = []
    for lane in range(first.n_lanes):
        boxes = [b.box(first.rows) for b in first.bands if b.lane == lane]
        if boxes:
            x0 = int(np.median([x for x, _, _, _ in boxes]))
            x1 = int(np.median([x + w for x, _, w, _ in boxes]))
            lanes.append((max(0, x0), min(signal.shape[1], max(x1, x0 + 3))))
    regs = _lane_peak_regions(work, lanes, st.sensitivity)
    a = _build_analysis(regs, st, None, signal) if regs else first
    for i, r in enumerate(a.rows):
        r.name = f"B{i + 1}"
    lad = guess_ladder_lanes(a)
    if lad:
        set_ladder_lanes(a, lad)
    others = [r for r in a.rows if r.name != a.ladder_row]
    for i, r in enumerate(sorted(others, key=lambda r: a._row_y(a.rows.index(r)))):
        r.name = f"B{i + 1}"
    lad = set(ladder_lanes(a))
    for i in range(a.n_lanes):  # lanes numbered by position: M, L2, L3, …, M2, L6 …
        if i not in lad:
            a.lane_labels[i] = f"L{i + 1}"
    if not any(r.role == ROLE_CONTROL for r in a.rows):
        pass  # gels usually have no loading control: plain band intensities are shown
    return a


def looks_like_gel(signal: np.ndarray, settings: Optional[DetectSettings] = None) -> bool:
    """True when the image itself contains ladder-like lanes (a DNA gel with its marker)."""
    try:
        st = gel_settings(settings)
        work = gel_detection_image(signal)
        if st.drop_wells:
            blank_wells(work, st.sensitivity)
        a = detect_bands(work, st)
        _drop_faint(a, work, st.min_peak_fraction)
        if st.drop_wells:
            _drop_well_row(a)
    except Exception:
        return False
    return bool(guess_ladder_lanes(a))


def suggest_gel_crop(raw: np.ndarray, inset: float = 0.015) -> Optional[List[int]]:
    """The gel's rectangle in a photo (gel in a tray on a light background): the largest
    area clearly darker than the background, slightly inset. None if nothing plausible."""
    from skimage.measure import label, regionprops

    img = raw if needs_inversion(raw) else _dtype_max(raw) - raw  # light background, darker gel
    sm = ndi.gaussian_filter(img, 3)
    bg, lo = np.percentile(sm, 95), np.percentile(sm, 5)
    if bg - lo <= 0:
        return None
    mask = ndi.binary_fill_holes(ndi.binary_opening(sm < bg - 0.25 * (bg - lo), iterations=5))
    rps = sorted(regionprops(label(mask)), key=lambda r: r.area, reverse=True)
    if not rps:
        return None
    frac = rps[0].area / raw.size
    if not 0.08 <= frac <= 0.85:
        return None
    y0, x0, y1, x1 = rps[0].bbox
    dx, dy = int(inset * (x1 - x0)), int(inset * (y1 - y0))
    return [x0 + dx, y0 + dy, x1 - dx, y1 - dy]


# --------------------------------------------------------------------------
# Marker orientation (white-light photo exported turned relative to the blot)
# --------------------------------------------------------------------------

MARKER_ORIENTATIONS = [  # (rot90, flip, label)
    (0, False, _t("원래대로")),
    (1, False, _t("90° 반시계")),
    (3, False, _t("90° 시계")),
    (2, False, "180°"),
    (0, True, _t("좌우 반전")),
    (1, True, _t("90° 반시계 + 좌우 반전")),
    (3, True, _t("90° 시계 + 좌우 반전")),
    (2, True, _t("180° + 좌우 반전")),
]


def orient(img: np.ndarray, tf: Optional[dict]) -> np.ndarray:
    """Quarter turns (counter-clockwise), then a left-right mirror."""
    if not tf:
        return img
    out = np.rot90(img, k=int(tf.get("rot90", 0)) % 4)
    if tf.get("flip"):
        out = out[:, ::-1]
    return np.ascontiguousarray(out)


MARKER_ASPECT_TOL = 0.05  # marker photos may be cropped a little differently from the blot


def _aspect_ok(shape, target, tol=MARKER_ASPECT_TOL) -> bool:
    a, b = shape[1] / shape[0], target[1] / target[0]
    return abs(a - b) <= tol * b


def marker_orientations(marker_shape, blot_shape) -> list:
    """Orientations whose width/height fit the blot, most likely first.

    When the marker is "portrait" and the blot "landscape" (or the other way
    round) only the quarter turns fit; which of the two is right cannot be told
    reliably from a white-light photo and a chemiluminescence image, so the user
    confirms it.
    """
    out = []
    for k, flip, label in MARKER_ORIENTATIONS:
        shape = marker_shape if k % 2 == 0 else marker_shape[::-1]
        if _aspect_ok(shape, blot_shape):
            out.append({"rot90": k, "flip": flip, "label": label})
    return out


def aspect_error(shape, target) -> float:
    """Relative difference of the width/height ratios."""
    a, b = shape[1] / shape[0], target[1] / target[0]
    return abs(a - b) / b


def orientation_label(tf: Optional[dict]) -> str:
    tf = tf or {}
    for k, flip, label in MARKER_ORIENTATIONS:
        if k == int(tf.get("rot90", 0)) % 4 and flip == bool(tf.get("flip", False)):
            return label
    return _t("원래대로")


# ---------------------------------------------------------------- 1.5.2 마커 정의
def find_marker_bands(img: np.ndarray, x0: int, x1: int, min_gap: float = 8.0) -> List[float]:
    """Heights (top to bottom) of the ladder bands inside the marker strip ``img[:, x0:x1]``.

    Works for a white-light marker photo (dark bands on a light membrane) and for a marker lane
    of the blot itself (bright or dark bands): the sign with the clearer peaks wins."""
    from scipy import ndimage as ndi
    from scipy.signal import find_peaks

    img = np.asarray(img, float)
    if img.ndim == 3:
        img = img.mean(axis=2)
    H, W = img.shape
    x0, x1 = max(0, int(x0)), min(W, int(x1))
    if x1 - x0 < 2 or H < 10:
        return []
    prof = ndi.gaussian_filter1d(img[:, x0:x1].mean(axis=1), 1.5)
    base = ndi.median_filter(prof, size=max(15, int(H // 12) | 1), mode="nearest")
    best: List[float] = []
    best_score = 0.0
    for sign in (1.0, -1.0):
        d = sign * (prof - base)
        spread = float(np.percentile(np.abs(d), 90)) or 1.0
        pk, info = find_peaks(d, prominence=max(0.25 * float(d.max()), 2.0 * float(np.median(np.abs(d))) + 1e-9),
                              distance=max(3, int(min_gap)))
        if not len(pk):
            continue
        score = float(np.sum(info["prominences"])) / spread
        if score > best_score:
            best_score, best = score, [float(y) for y in pk]
    return best


def copy_marker_sizes(src: dict, dst: dict) -> None:
    """Ladder, unit and the sizes of ``src`` (figure settings) into ``dst``, band by band from the
    top; ``dst`` keeps its own band positions (with none, only the ladder is copied)."""
    dst["ladder"] = src.get("ladder")
    dst["unit"] = src.get("unit", "kDa")
    sizes = [m.get("kda") for m in src.get("kda", [])]
    marks = dst.setdefault("kda", [])
    for i, m in enumerate(marks):
        m["kda"] = sizes[i] if i < len(sizes) else None
    if marks:
        dst["show_kda"] = True


def marker_strip_lanes(a: "Analysis", x0: float, x1: float) -> List[int]:
    """Lanes whose centre lies inside the marker strip drawn on the blot (x0 … x1)."""
    if x1 <= x0:
        return []
    out = []
    for lane in range(a.n_lanes):
        xs = [b.cx for b in a.bands if b.lane == lane]
        if xs:
            cx = float(np.median(xs))
        elif lane < len(a.lane_lines) and a.lane_lines[lane]:
            cx = float(np.mean([p[0] for p in a.lane_lines[lane]]))
        else:
            continue
        if x0 <= cx <= x1:
            out.append(lane)
    return out


# --------------------------------------------------------------------------
# 1.5.7: a figure from the drawn lines alone (no band detection)
# --------------------------------------------------------------------------

def figure_analysis(a: Analysis, shape) -> Analysis:
    """What the Figure draws for ``a``: ``a`` itself once bands are found; before that, when blue
    lane lines and red protein lines are drawn, a copy with one row per protein line and one box
    where each lane line crosses it. These boxes only place the figure's crops and labels; nothing
    is measured from them."""
    if a.bands or not a.lane_lines or not a.protein_lines:
        return a
    import copy as _copy

    H, W = int(shape[0]), int(shape[1])
    b = _copy.copy(a)
    b.lane_labels = list(a.lane_labels)
    b.lane_roles = list(a.lane_roles)
    pl = sorted(a.protein_lines, key=lambda p: (float(p["y0"]) + float(p["y1"])) / 2.0)
    ys = [(float(p["y0"]) + float(p["y1"])) / 2.0 for p in pl]
    lanes_ = sorted(a.lane_lines, key=lambda ln: float(np.mean([q[0] for q in ln])))
    xs = [float(np.mean([q[0] for q in ln])) for ln in lanes_]
    pitch = float(np.median(np.diff(xs))) if len(xs) > 1 else 0.06 * W
    gaps = np.diff(ys) if len(ys) > 1 else [0.12 * H]
    h = int(np.clip(0.5 * float(np.median(gaps)), 8, max(8.0, 0.08 * H)))
    w = int(max(6, 0.7 * pitch))
    used: List[str] = []
    b.rows = []
    for i, p in enumerate(pl):
        name = unique_name(str(p.get("row") or f"P{i + 1}"), used)
        used.append(name)
        b.rows.append(Row(name=name, width=w, height=h, role=p.get("role", ROLE_TARGET)))
    if b.rows and not any(r.role == ROLE_CONTROL for r in b.rows):
        b.rows[-1].role = ROLE_CONTROL
    b.bands = []
    for ri, p in enumerate(pl):
        x0, y0, x1, y1 = (float(p[k]) for k in ("x0", "y0", "x1", "y1"))
        for li, ln in enumerate(lanes_):
            x = float(poly_x(ln, ys[ri]))
            y = y0 + (y1 - y0) * (x - x0) / (x1 - x0) if abs(x1 - x0) > 1e-6 else ys[ri]
            b.bands.append(Band(row=ri, lane=li, cx=x, cy=float(y)))
    b.lane_geom = []
    b.ensure_lane_labels()
    return b
