"""Flask web application for the Phase 6 Watershed Monitoring Dashboard."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Sequence

from flask import Flask, abort, jsonify, render_template, send_file, send_from_directory

from src.config_utils import DEFAULT_PROJECT_ROOT, load_config, resolve_project_path
from src.dashboard.data_loader import load_dashboard_data
from src.dashboard.maps import build_all_overlays, export_all_thematic_maps
from src.dashboard.report_pdf import build_top10_pdf


def create_app(
    config_path: str | Path = "config.yaml",
    project_root: str | Path | None = None,
) -> Flask:
    """Create and configure the Flask dashboard application."""
    root = Path(project_root) if project_root is not None else DEFAULT_PROJECT_ROOT
    resolved_cfg_path = resolve_project_path(config_path, root)

    app = Flask(__name__, template_folder="templates", static_folder="static")
    app.config["WATERSHED_CONFIG_PATH"] = str(resolved_cfg_path)
    app.config["PROJECT_ROOT"] = str(root)

    def _load_state() -> tuple[dict[str, Any], dict[str, Any]]:
        cfg = load_config(app.config["WATERSHED_CONFIG_PATH"])
        data = load_dashboard_data(cfg, project_root=app.config["PROJECT_ROOT"])
        return cfg, data

    @app.get("/")
    def index() -> str:
        """Serve the interactive Leaflet dashboard page."""
        return render_template("index.html")

    @app.get("/health")
    def health() -> Any:
        """Return service readiness JSON."""
        return jsonify({"status": "ok"})

    @app.get("/api/data")
    def api_data() -> Any:
        """Return merged geojson, predictions, satellite samples, flags, overlays, and ranked sites."""
        cfg, data = _load_state()
        overlays = build_all_overlays(cfg, project_root=app.config["PROJECT_ROOT"])

        public_records = [
            {k: v for k, v in rec.items() if k != "photo_path"}
            for rec in data["ranked_sites"]
        ]
        return jsonify(
            {
                "is_dummy": data["is_dummy"],
                "has_photos": data["has_photos"],
                "available_files": data["available_files"],
                "missing_files": data["missing_files"],
                "status_message": data["status_message"],
                "summary": data["summary"],
                "scoring_rule": data["scoring_rule"],
                "labels": data["labels"],
                "watershed": data["watershed"],
                "drainage": data["drainage"],
                "overlays": overlays,
                "records": public_records,
            }
        )

    @app.get("/api/photos/<photo_id>")
    def serve_photo(photo_id: str) -> Any:
        """Serve the original field photograph associated with photo_id."""
        _cfg, data = _load_state()
        for rec in data["records"]:
            if rec["photo_id"] == photo_id and rec.get("photo_exists"):
                return send_file(rec["photo_path"])
        abort(404, description=f"Photo not found for photo_id={photo_id}")

    @app.get("/overlays/<path:filename>")
    def serve_overlay(filename: str) -> Any:
        """Serve generated raster PNG overlays from the configured overlays_dir."""
        cfg = load_config(app.config["WATERSHED_CONFIG_PATH"])
        overlays_dir = resolve_project_path(
            cfg["paths"]["overlays_dir"],
            app.config["PROJECT_ROOT"],
        )
        return send_from_directory(overlays_dir, filename)

    @app.route("/api/export-maps", methods=["GET", "POST"])
    def export_maps_route() -> Any:
        """Export thematic PNG maps with legends and scale bars into reports/maps/."""
        cfg, data = _load_state()
        exported = export_all_thematic_maps(
            cfg,
            dashboard_data=data,
            project_root=app.config["PROJECT_ROOT"],
        )
        return jsonify(
            {
                "is_dummy": data["is_dummy"],
                "exported_count": len(exported),
                "maps": {name: str(path) for name, path in exported.items()},
            }
        )

    @app.get("/report/top10.pdf")
    def top10_pdf_route() -> Any:
        """Generate and serve a stakeholder PDF report of the top 10 priority sites."""
        cfg, data = _load_state()
        reports_dir = resolve_project_path(cfg["paths"]["reports_dir"], app.config["PROJECT_ROOT"])
        exported = export_all_thematic_maps(
            cfg,
            dashboard_data=data,
            project_root=app.config["PROJECT_ROOT"],
        )
        overview_map = exported.get("top10_overview")
        pdf_path = build_top10_pdf(
            dashboard_data=data,
            output_pdf=reports_dir / "top10_priority_report.pdf",
            overview_map_png=overview_map,
        )
        return send_file(pdf_path, mimetype="application/pdf", as_attachment=False)

    return app


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point to run the dashboard server or export thematic maps and PDF report."""
    parser = argparse.ArgumentParser(
        description="Run the Phase 6 Watershed Flask + Leaflet dashboard."
    )
    parser.add_argument(
        "--config",
        default="config.yaml",
        help="Path to YAML configuration (default: config.yaml).",
    )
    parser.add_argument("--host", default=None, help="Override server host.")
    parser.add_argument("--port", type=int, default=None, help="Override server port.")
    parser.add_argument(
        "--export-only",
        action="store_true",
        help="Export thematic map PNGs and Top-10 PDF without starting the web server.",
    )
    args = parser.parse_args(argv)

    cfg = load_config(resolve_project_path(args.config, DEFAULT_PROJECT_ROOT))
    if args.export_only:
        data = load_dashboard_data(cfg, project_root=DEFAULT_PROJECT_ROOT)
        exported = export_all_thematic_maps(
            cfg, dashboard_data=data, project_root=DEFAULT_PROJECT_ROOT
        )
        reports_dir = resolve_project_path(cfg["paths"]["reports_dir"], DEFAULT_PROJECT_ROOT)
        pdf_path = build_top10_pdf(
            dashboard_data=data,
            output_pdf=reports_dir / "top10_priority_report.pdf",
            overview_map_png=exported.get("top10_overview"),
        )
        print(f"Exported {len(exported)} thematic maps and PDF report: {pdf_path}")
        return 0

    host = args.host or cfg["dashboard"].get("host", "127.0.0.1")
    port = args.port or int(cfg["dashboard"].get("port", 5000))
    app = create_app(config_path=args.config)
    app.run(host=host, port=port, debug=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
