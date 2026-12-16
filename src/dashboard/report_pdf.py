"""Top-10 Priority Sites stakeholder PDF report generator (Phase 6)."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

from fpdf import FPDF


def _fmt_num(value: Any, decimals: int = 2) -> str:
    """Format a nullable float cleanly for PDF text output."""
    if value is None:
        return "N/A"
    return f"{float(value):.{decimals}f}"


def _ascii_safe(text: str) -> str:
    """Sanitize strings to Latin-1 safe characters for built-in FPDF core fonts."""
    return text.encode("latin-1", errors="replace").decode("latin-1")


def build_top10_pdf(
    dashboard_data: dict[str, Any],
    output_pdf: Path,
    overview_map_png: Path | None = None,
) -> Path:
    """Generate a stakeholder PDF report listing the top 10 priority sites with map and photos."""
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()

    pdf.set_font("Helvetica", "B", 16)
    pdf.cell(0, 10, "Watershed Inspection Priority Report (Top 10 Sites)", new_x="LMARGIN", new_y="NEXT")

    pdf.set_font("Helvetica", size=9)
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M")
    pdf.cell(0, 6, f"Generated: {timestamp}", new_x="LMARGIN", new_y="NEXT")

    if dashboard_data.get("is_dummy"):
        pdf.set_fill_color(254, 226, 226)
        pdf.set_text_color(153, 27, 27)
        pdf.set_font("Helvetica", "B", 10)
        pdf.multi_cell(
            0,
            6,
            "DUMMY TEST REPORT ONLY: Built from tests/dummy/ fixtures. Do not cite as real field results.",
            fill=True,
        )
        pdf.set_text_color(0, 0, 0)
        pdf.ln(3)

    summary = dashboard_data.get("summary", {})
    pdf.set_font("Helvetica", size=10)
    pdf.multi_cell(
        0,
        6,
        _ascii_safe(
            f"Status: {dashboard_data.get('status_message', '')}\n"
            f"Total photos: {summary.get('total_photos', 0)} | "
            f"Flagged photos: {summary.get('flagged_photos', 0)} | "
            f"Total flags: {summary.get('total_flags', 0)}"
        ),
    )

    scoring = dashboard_data.get("scoring_rule", {})
    pdf.set_font("Helvetica", "B", 10)
    pdf.ln(2)
    pdf.cell(0, 6, "Priority Scoring Rule (from config.yaml):", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", size=9)
    pdf.multi_cell(
        0,
        5,
        _ascii_safe(
            f"Flagged: +{scoring.get('flag_weight', 3.0)} | "
            f"Damaged: +{scoring.get('damaged_weight', 2.5)} | "
            f"Silted: +{scoring.get('silted_weight', 2.0)} | "
            f"Low confidence (<{scoring.get('low_confidence_threshold', 0.6)}): +{scoring.get('low_confidence_weight', 1.5)} | "
            f"Large satellite change (>={scoring.get('large_change_threshold', 0.15)}): +{scoring.get('large_change_weight', 1.5)}"
        ),
    )
    pdf.ln(3)

    if overview_map_png is not None and overview_map_png.is_file():
        pdf.image(str(overview_map_png), w=175)
        pdf.ln(4)

    top_sites = dashboard_data.get("ranked_sites", [])[:10]
    if not top_sites:
        pdf.set_font("Helvetica", "I", 11)
        pdf.multi_cell(0, 7, "No photos are available yet. Waiting for Member 1's photos.geojson.")
    else:
        for site in top_sites:
            if pdf.get_y() > 225:
                pdf.add_page()

            pdf.set_fill_color(241, 245, 249)
            pdf.set_font("Helvetica", "B", 11)
            header = (
                f"Rank #{site['rank']} - Site: {site['site_id']} | "
                f"Photo: {site['photo_id']} | Score: {site['priority_score']:.1f}"
            )
            pdf.cell(0, 7, _ascii_safe(header), fill=True, new_x="LMARGIN", new_y="NEXT")

            y_start = pdf.get_y() + 2
            photo_path = site.get("photo_path", "")
            has_img = bool(photo_path and Path(photo_path).is_file())
            if has_img:
                pdf.image(photo_path, x=12, y=y_start, w=36, h=28)
                pdf.set_left_margin(52)

            pdf.set_xy(52 if has_img else 10, y_start)
            pdf.set_font("Helvetica", size=9)
            struct_label = site.get("pred_structure") or site.get("hand_structure") or "N/A"
            cond_label = site.get("pred_condition") or site.get("hand_condition") or "N/A"
            flags_text = "; ".join(site.get("flags") or []) or "None"
            reasons_text = ", ".join(site.get("score_reasons") or []) or "Baseline (0 pts)"

            details = (
                f"Location: ({site['lat']:.5f}, {site['lon']:.5f}) | Date: {site.get('date', 'N/A')}\n"
                f"Structure: {struct_label} (conf: {_fmt_num(site.get('confidence'))}) | "
                f"Condition: {cond_label} (conf: {_fmt_num(site.get('condition_confidence'))})\n"
                f"Satellite: NDVI={_fmt_num(site.get('ndvi'))}, NDWI={_fmt_num(site.get('ndwi'))}, "
                f"MNDWI={_fmt_num(site.get('mndwi'))}, dNDVI={_fmt_num(site.get('ndvi_change'))}, "
                f"dNDWI={_fmt_num(site.get('ndwi_change'))}, Landuse={site.get('landuse') or 'N/A'}\n"
                f"Score breakdown: {reasons_text}\n"
                f"Flags: {flags_text}"
            )
            pdf.multi_cell(0, 4.8, _ascii_safe(details))
            pdf.set_left_margin(10)
            if has_img and pdf.get_y() < y_start + 30:
                pdf.set_y(y_start + 30)
            pdf.ln(3)

    output_pdf.parent.mkdir(parents=True, exist_ok=True)
    pdf.output(str(output_pdf))
    return output_pdf
