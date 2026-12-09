"""1.6.0 정량 (quantifications): what is quantified, kept as a list next to the images.

A quantification (``dict``) is either *Target ÷ Control* (``targets`` + ``control``) or a
*formula* (``tokens``). Formula terms are proteins of any open image:

* a term without an image (``img`` = "") is the protein of the image being calculated, so the
  formula runs once per checked image and the results are pooled by lane name;
* a term with an image (``img`` = ImageDoc.uid) is that image's protein, lined up under the
  lanes of the image being calculated (see :func:`lane_map`). A formula whose terms all name an
  image runs once, on the first image it names.

Pure model and arithmetic (no Qt): the quantification window (quant_window.py) draws it.
"""

from __future__ import annotations

import copy
import uuid
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import core
from .i18n import _t  # noqa: E402

# token kinds: ("t", img uid or "", protein name) · ("o", op) · ("(",) · (")",) · ("n", "2.5") · ("f", "log2")
OPS = {"+": "+", "−": "-", "×": "*", "÷": "/", "^": "**"}
FUNCS = ("log2", "log10", "sqrt", "mean", "sum", "max", "min")
PAIR_LANES = ""  # pairing: same lane (otherwise the name of a grouping set)


def new_quant(targets: Sequence[str] = (), control: str = "", ref: Optional[str] = None, tokens=None,
              auto: bool = False) -> dict:
    return {"id": uuid.uuid4().hex[:10], "targets": list(targets), "control": control or "", "tokens": tokens,
            "ref": ref, "pooled": True, "exclude": [], "lane_maps": {}, "graph": None, "auto": auto}


def is_formula(q: dict) -> bool:
    return bool(q.get("tokens"))


def default_tokens(q: dict) -> list:
    """The formula Target ÷ Control writes (shown in the 수식 box)."""
    targets = q.get("targets") or []
    if not targets:
        return []
    out = [("t", "", targets[0])]  # one series per target: the box shows the first one
    if q.get("control"):
        out += [("o", "÷"), ("t", "", q["control"])]
    return out


def tokens_text(tokens, key_of=lambda uid: uid) -> str:
    """Formula as people read it: (p-ERK ÷ Vinculin) ÷ (ERK ÷ Vinculin), I1.p-ERK ÷ I3.GAPDH."""
    parts = []
    for t in tokens or []:
        k = t[0]
        if k == "t":
            parts.append((f"{key_of(t[1])}." if t[1] else "") + t[2])
        elif k == "o":
            parts.append(f" {t[1]} " if t[1] != "^" else "^")
        elif k == "f":
            parts.append(t[1])
        elif k == "n":
            parts.append(str(t[1]))
        else:
            parts.append(k)
    return "".join(parts).replace("( ", "(").strip()


def name_of(q: dict, key_of=lambda uid: uid) -> str:
    if is_formula(q):
        return tokens_text(q["tokens"], key_of)
    t = ", ".join(q.get("targets") or []) or _t("(Target 없음)")
    return f"{t} ÷ {q['control']}" if q.get("control") else f"{t} (Net)"


def series_name(q: dict, target: str, key_of=lambda uid: uid) -> str:
    if is_formula(q):
        return tokens_text(q["tokens"], key_of)
    return f"{target} ÷ {q['control']}" if q.get("control") else f"{target} (Net)"


def bracket_problem(tokens) -> Optional[Tuple[int, str]]:
    """(token index, message) of the first unmatched bracket, or None."""
    stack = []
    for i, t in enumerate(tokens or []):
        if t[0] == "(":
            stack.append(i)
        elif t[0] == ")":
            if not stack:
                return i, _t("여는 괄호 ( 없이 닫는 괄호 ) 가 있어요")
            stack.pop()
    if stack:
        n = len(stack)
        return stack[-1], (_t("닫는 괄호 ) 가 하나 빠졌어요") if n == 1 else _t("닫는 괄호 ) 가 {0}개 빠졌어요").format(n))
    return None


def bracket_pairs(tokens) -> Dict[int, int]:
    """{index of ( : index of ), and back} of the matched brackets."""
    out, stack = {}, []
    for i, t in enumerate(tokens or []):
        if t[0] == "(":
            stack.append(i)
        elif t[0] == ")" and stack:
            j = stack.pop()
            out[i], out[j] = j, i
    return out


def expression(tokens) -> Tuple[str, List[Tuple[str, str]]]:
    """Python expression for core.evaluate with v0, v1 … for the terms; also [(img, protein)]."""
    expr, terms = [], []
    for t in tokens or []:
        k = t[0]
        if k == "t":
            expr.append(f"v{len(terms)}")
            terms.append((t[1], t[2]))
        elif k == "o":
            expr.append(OPS.get(t[1], t[1]))
        elif k == "n":
            expr.append(str(t[1]))
        elif k == "f":
            expr.append(t[1])
        else:
            expr.append(k)
    return " ".join(expr), terms


def parse_expr(expr: str, row_names: Dict[str, str], uid_of_key: Dict[str, str]) -> list:
    """Tokens of an old formula text (1.5: 'pErk / Erk', 'I2.Kras / I1.Kras', 'log2(x)').
    ``row_names`` = {safe name: protein name}; ``uid_of_key`` = {'I1': uid}."""
    import re

    out = []
    pos = 0
    pat = re.compile(r"\s*(?:(\d+\.?\d*(?:[eE][-+]?\d+)?)|([A-Za-z_][\w]*)(?:\.([A-Za-z_][\w]*))?|(\*\*|[-+*/()]))")
    while pos < len(expr):
        m = pat.match(expr, pos)
        if not m or m.end() == pos:
            break
        pos = m.end()
        num, a, b, op = m.groups()
        if num:
            out.append(("n", num))
        elif op:
            if op in "()":
                out.append((op,))
            else:
                out.append(("o", {"-": "−", "*": "×", "/": "÷", "**": "^", "+": "+"}[op]))
        elif a and b:
            out.append(("t", uid_of_key.get(a, a), row_names.get(b, b)))
        elif a in FUNCS:
            out.append(("f", a))
        elif a:
            out.append(("t", "", row_names.get(a, a)))
    return out


# ------------------------------------------------------------------ lanes of other images
def lane_map(base, other, q: Optional[dict] = None) -> Tuple[List[Optional[int]], str]:
    """Which lane of ``other`` sits under each lane of ``base`` (ImageDocs): (map, how).

    how = manual (dragged in the value table) · link (1.5.0 linked lanes) · same (same number of
    lanes: in order) · differ (different number: in order from the first lane, the rest empty)."""
    from . import figure

    nb, no = base.analysis.n_lanes, other.analysis.n_lanes
    if base is other:
        return list(range(nb)), "self"
    key = f"{base.uid}>{other.uid}"
    man = (q or {}).get("lane_maps", {}).get(key)
    if man is not None:
        m = [(int(x) if x is not None and 0 <= int(x) < no else None) for x in man][:nb]
        return m + [None] * (nb - len(m)), "manual"
    pairs = figure.lane_pairs(base.analysis, base.uid, other.analysis, other.uid)
    if pairs:
        m: List[Optional[int]] = [None] * nb
        for i, j in pairs:
            if 0 <= i < nb:
                m[i] = j
        return m, "link"
    m = [i if i < no else None for i in range(nb)]
    return m, ("same" if nb == no else "differ")


def mapped(vec, m: List[Optional[int]]) -> np.ndarray:
    vec = np.asarray(vec, float)
    return np.array([vec[j] if j is not None and j < vec.size else np.nan for j in m], float)


# ------------------------------------------------------------------ calculation
def excluded(q: dict, uid: str, row: str, lane: int) -> bool:
    return [uid, row, int(lane)] in [list(x) for x in q.get("exclude", [])]


def toggle_exclude(q: dict, uid: str, row: str, lane: int):
    key = [uid, row, int(lane)]
    ex = [list(x) for x in q.get("exclude", [])]
    q["exclude"] = [x for x in ex if x != key] if key in ex else ex + [key]


def protein_vector(d, a, meas, name: str, q: dict) -> Optional[np.ndarray]:
    """Net per lane of protein ``name`` in image d (view a/meas), left-out boxes = NaN."""
    ri = next((i for i, r in enumerate(a.rows) if r.name == name), None)
    if ri is None:
        return None
    v = core.row_vector(a, meas, ri)
    if not (getattr(d, "basis", "") or ""):
        for k in range(v.size):
            if excluded(q, d.uid, name, k):
                v[k] = np.nan
    return v


def scale_ref(v, labels, ref):
    v = np.asarray(v, float)
    if not ref or v.ndim != 1:
        return v
    idx = [i for i, lab in enumerate(labels) if lab == ref and i < v.size]
    with np.errstate(all="ignore"):
        r = np.nanmean(v[idx]) if idx and np.isfinite(v[idx]).any() else np.nan
    return v / r if np.isfinite(r) and r != 0 else v


def compute(q: dict, docs: Sequence, view_of, key_of=lambda uid: uid, open_docs: Sequence = ()) -> dict:
    """Calculate quantification ``q`` over the checked images ``docs``.

    ``view_of(d)`` -> (analysis, measurements) as results see them (lanes or groups).
    Returns {"pooled": [(image key, {series: values}, lane names)], "msgs": [...],
    "detail": {uid: {"labels", "terms": [(label, colour kind, values, how, other uid, map)],
    "raw": {series: values before 1.0}, "rel": {series: values}}}}."""
    out = {"pooled": [], "msgs": [], "detail": {}}
    by_uid = {d.uid: d for d in list(open_docs) + list(docs)}
    all_docs = list(docs)
    ref = q.get("ref")
    if is_formula(q):
        tokens = q["tokens"]
        prob = bracket_problem(tokens)
        if prob:
            out["msgs"].append(prob[1])
            return out
        expr, terms = expression(tokens)
        if not terms and not any(t[0] == "n" for t in tokens):
            return out
        name = series_name(q, "", key_of)
        own = any(not img for img, _ in terms)
        if own:
            bases = all_docs
        else:
            first = next((img for img, _ in terms if img), None)
            bases = [by_uid[first]] if first in by_uid else []
        for b in bases:
            a, meas = view_of(b)
            labels = list(a.lane_labels)
            variables, tinfo = {}, []
            ok = True
            for i, (img, prot) in enumerate(terms):
                src = b if not img else by_uid.get(img)
                if src is None:
                    out["msgs"].append(_t("{0}: 이미지가 닫혀 있어요").format(key_of(img)))
                    ok = False
                    break
                sa, sm = (a, meas) if src is b else view_of(src)
                vec = protein_vector(src, sa, sm, prot, q)
                if vec is None:
                    if not img:
                        ok = False  # this image has no such protein: skip it quietly
                        break
                    out["msgs"].append(_t("{0}에 '{1}'이 없어요").format(key_of(img), prot))
                    ok = False
                    break
                m, how = lane_map(b, src, q) if src is not b else (list(range(a.n_lanes)), "self")
                v = mapped(vec, m) if src is not b else vec
                variables[f"v{i}"] = v
                lab = (f"{key_of(img)} " if img else "") + prot
                tinfo.append((lab, "F", v, how, src.uid if src is not b else "", m))
            if not ok:
                continue
            try:
                val = np.atleast_1d(np.asarray(core.evaluate(expr, variables), float))
            except Exception as e:  # noqa: BLE001
                out["msgs"].append(str(e))
                continue
            if val.size == 1 and a.n_lanes > 1:
                val = np.full(a.n_lanes, float(val[0]))
            rel = scale_ref(val, labels, ref)
            out["pooled"].append((key_of(b.uid), {name: rel}, labels))
            out["detail"][b.uid] = {"labels": labels, "terms": tinfo, "raw": {name: val}, "rel": {name: rel}}
        return out
    targets = [t for t in (q.get("targets") or [])]
    ctrl = q.get("control") or ""
    for d in all_docs:
        a, meas = view_of(d)
        labels = list(a.lane_labels)
        res, raw, tinfo = {}, {}, []
        cv = protein_vector(d, a, meas, ctrl, q) if ctrl else None
        for t in targets:
            tv = protein_vector(d, a, meas, t, q)
            if tv is None:
                continue
            tinfo.append((t, "T", tv, "self", "", None))
            if ctrl:
                if cv is None:
                    continue
                with np.errstate(divide="ignore", invalid="ignore"):
                    val = np.where(cv > 0, tv / cv, np.nan)
            else:
                val = tv
            s = series_name(q, t, key_of)
            raw[s] = val
            res[s] = scale_ref(val, labels, ref)
        if cv is not None:
            tinfo.append((ctrl, "C", cv, "self", "", None))
        if res:
            out["pooled"].append((key_of(d.uid), res, labels))
            out["detail"][d.uid] = {"labels": labels, "terms": tinfo, "raw": raw, "rel": res}
    return out


def migrate(main) -> List[dict]:
    """Quantifications of a 1.5 session: Target ÷ Control as chosen, and one per old formula."""
    docs = main.loaded_docs()
    rows, ctrl_default = [], None
    for d in docs:
        for r in d.analysis.rows:
            if r.role == core.ROLE_TARGET and r.name not in rows and not (d.analysis.ladder_row and r.name == d.analysis.ladder_row):
                rows.append(r.name)
            if r.role == core.ROLE_CONTROL and ctrl_default is None:
                ctrl_default = r.name
    ctrl = main.ctrl_name if main.ctrl_name is not None else (ctrl_default or "")
    qs = [new_quant([r for r in rows if r != ctrl], ctrl, main.ref_name, auto=True)]
    names = {}
    for d in docs:
        for r in d.analysis.rows:
            names[core._safe_name(r.name)] = r.name
    keys = {main.doc_key(k): d.uid for k, d in enumerate(main.docs)}
    for f in list(main.formulas_all) + list(getattr(main, "multi_formulas", [])):
        toks = parse_expr(str(f.get("expr", "")), names, keys)
        if toks:
            qs.append(new_quant(tokens=toks, ref=main.ref_name if f.get("normalize", "1") == "1" else None))
    return qs


def clone(q: dict) -> dict:
    c = copy.deepcopy({k: v for k, v in q.items() if not k.startswith("_")})
    c["id"] = uuid.uuid4().hex[:10]
    c["auto"] = False
    return c


def to_json(q: dict) -> dict:
    d = {k: v for k, v in q.items() if not k.startswith("_")}
    if d.get("tokens"):
        d["tokens"] = [list(t) for t in d["tokens"]]
    return d


def from_json(d: dict) -> dict:
    q = new_quant()
    q.update(d or {})
    if q.get("tokens"):
        q["tokens"] = [tuple(t) for t in q["tokens"]]
    q["exclude"] = [list(x) for x in q.get("exclude", [])]
    q["lane_maps"] = dict(q.get("lane_maps") or {})
    return q
