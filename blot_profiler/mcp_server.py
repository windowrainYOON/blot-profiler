"""MCP server: lets Claude detect and quantify western blot bands with Blot Profiler's core.

Run: uv run --no-project --with mcp --with numpy --with scipy --with scikit-image --with tifffile --with pillow \
         python -m blot_profiler.mcp_server
"""

from __future__ import annotations

from typing import Optional

from mcp.server.mcpserver import MCPServer

from . import core

mcp = MCPServer("blot-profiler")


@mcp.tool()
def quantify_blot(
    image_path: str,
    protein_names: Optional[list[str]] = None,
    control: Optional[str] = None,
    background: str = "rolling_ball",
    sensitivity: float = 1.0,
    invert: Optional[bool] = None,
) -> dict:
    """Auto-detect bands in a blot image (TIF/PNG/JPG) and return net intensity per protein row and lane.

    protein_names: names for the detected rows, top to bottom (default P1, P2, ...).
    control: name of the loading-control row; adds each lane's value divided by the control in that lane.
    background: rolling_ball, local_border, row_median or none.
    sensitivity: >1 finds fainter bands, <1 only strong ones.
    invert: True if bands are dark on light background; None = auto.
    """
    img = core.load_image(image_path)
    sig = core.to_signal(img, invert)
    bg = core.BackgroundSettings(method=background)
    corr = core.corrected_signal(sig, bg)
    a = core.detect_bands(corr, core.DetectSettings(invert=invert, sensitivity=sensitivity), protein_names)
    m = core.measure(sig, a, bg, corr)

    rows = {r.name: {} for r in a.rows}
    for x in m:
        lane = f"L{x.lane + 1}"
        rows[a.rows[x.row].name][lane] = rows[a.rows[x.row].name].get(lane, 0.0) + x.net
    out = {"image_shape": list(img.shape), "n_lanes": a.n_lanes, "net_intensity": rows}
    if control:
        if control not in rows:
            raise ValueError(f"control {control!r} not in rows {list(rows)}")
        c = rows[control]
        out["normalized_to_control"] = {
            name: {lane: (v / c[lane] if c.get(lane) else None) for lane, v in vals.items()}
            for name, vals in rows.items() if name != control
        }
    return out


if __name__ == "__main__":
    mcp.run()
