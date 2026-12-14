"""Render Markdown and HTML reports with embedded figures from processed analysis artifacts."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from jinja2 import Environment, FileSystemLoader, select_autoescape

from stateval.reports.plots import generate_all_plots

_TEMPLATES_DIR = Path(__file__).parent / "templates"


def render_report(
    processed_dir: str | Path,
    out_md: str | Path,
    *,
    figures_dir: str | Path | None = None,
) -> tuple[Path, Path]:
    """Generate plots and render Markdown + HTML reports from processed analysis outputs."""
    proc = Path(processed_dir)
    analysis_file = proc / "analysis.json"
    if not analysis_file.exists():
        raise FileNotFoundError(f"analysis.json not found in {proc}. Run `stateval analyze` first.")

    meta: dict[str, Any] = json.loads(analysis_file.read_text(encoding="utf-8"))
    out_md_path = Path(out_md)
    out_md_path.parent.mkdir(parents=True, exist_ok=True)
    out_html_path = out_md_path.with_suffix(".html")

    exp_id = str(meta.get("experiment_id", out_md_path.stem))
    fig_dir = Path(figures_dir) if figures_dir else (out_md_path.parent / "figures" / exp_id)
    generate_all_plots(proc, fig_dir, meta)

    rel_fig_dir = Path(os.path.relpath(fig_dir, start=out_md_path.parent)).as_posix()

    env = Environment(
        loader=FileSystemLoader(str(_TEMPLATES_DIR)),
        autoescape=select_autoescape(["html"]),
    )

    def _fmt_pct(val: Any) -> str:
        import math

        if val is None or (isinstance(val, float) and math.isnan(val)):
            return "N/A"
        return f"{float(val) * 100:.1f}%"

    env.filters["pct"] = _fmt_pct
    context = {
        "meta": meta,
        "summary": meta["summary"],
        "pairwise": meta["pairwise"],
        "variance": meta["variance"],
        "rel_fig_dir": rel_fig_dir,
    }

    md_text = env.get_template("report.md.j2").render(**context)
    out_md_path.write_text(md_text, encoding="utf-8")

    html_text = env.get_template("report.html.j2").render(**context)
    out_html_path.write_text(html_text, encoding="utf-8")

    return out_md_path, out_html_path
