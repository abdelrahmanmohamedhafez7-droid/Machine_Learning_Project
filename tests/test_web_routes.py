"""Route, asset, offline-safety, and honest-baseline tests for ML Studio (Track A4)."""

from __future__ import annotations

import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app import create_app


@pytest.fixture()
def client():
    app = create_app({"TESTING": True})
    with app.test_client() as c:
        yield c


PAGE_ROUTES = [
    ("/", "Fuel Economy", "Palmer Penguins", "Oxford-IIIT Pet"),
    ("/regression", "Regression Lab", "POST /api/predict/regression"),
    ("/classification", "Classification Lab", "POST /api/predict/classification"),
    ("/images", "Image Lab", "POST /api/predict/images", "External Demo Sample Gallery"),
    ("/comparison", "Model Comparison", "Measured Performance Leaderboard"),
    ("/explorer", "Dataset Explorer", "Correlation Heatmap"),
    ("/about", "About", "Project Team Roster"),
]


@pytest.mark.parametrize("path,markers", [(r[0], r[1:]) for r in PAGE_ROUTES])
def test_page_routes_render_ok_without_external_cdns(client, path, markers):
    resp = client.get(path)
    assert resp.status_code == 200
    assert resp.headers.get("X-Content-Type-Options") == "nosniff"
    # Preview iframe compatibility: must not set X-Frame-Options: DENY/SAMEORIGIN
    assert "X-Frame-Options" not in resp.headers

    html = resp.get_data(as_text=True)
    for marker in markers:
        assert marker in html

    # Offline-first assertion: zero external CDN stylesheet/script dependencies
    assert not re.search(r'https?://(fonts\.googleapis\.com|cdn\.jsdelivr\.net|unpkg\.com|cdnjs\.cloudflare\.com)', html)
    assert "mlstudio-theme" in html


def test_comparison_and_explorer_task_query_param(client):
    for task in ("regression", "classification", "images", "unknown"):
        assert client.get(f"/comparison?task={task}").status_code == 200
        assert client.get(f"/explorer?task={task}").status_code == 200


def test_not_ready_baseline_shows_no_fake_metrics(tmp_path):
    """A5-R2/D03: the not-ready baseline is asserted against an isolated empty root.

    The real checkout legitimately stops being "0/3 Not ready" once the owner installs
    the verified image handoff, so this negative test must not depend on the actual
    repository state. The real-repository variant is covered by
    test_home_page_reflects_real_artifact_state below.
    """
    app = create_app({"TESTING": True, "ML_STUDIO_ROOT": tmp_path})
    with app.test_client() as isolated:
        html = isolated.get("/").get_data(as_text=True)

    assert "0/3" in html
    assert "Not ready" in html
    assert "TRACK A1" in html
    assert "TRACK A2" in html
    assert "TRACK A3" in html
    # Never display fabricated accuracy claims like "98.5%"
    assert not re.search(r"\b9[0-9]\.[0-9]+%\s*(accuracy|f1)", html, re.I)


def test_home_page_reflects_real_artifact_state(client):
    """Rendered readiness must match the API for this checkout, in every install state."""
    status = client.get("/api/status").get_json()["tasks"]

    home = client.get("/").get_data(as_text=True)
    for task in ("regression", "classification", "images"):
        assert status[task]["readiness_label"] in home, task
    assert not re.search(r"\b9[0-9]\.[0-9]+%\s*(accuracy|f1)", home, re.I)

    for path, task in (
        ("/regression", "regression"),
        ("/classification", "classification"),
        ("/images", "images"),
    ):
        info = status[task]
        page = client.get(path).get_data(as_text=True)
        assert info["readiness_label"] in page, task
        assert f'{info["artifact_ready_count"]}/{info["model_count"]}' in page, task
        assert not re.search(r"\b9[0-9]\.[0-9]+%\s*(accuracy|f1)", page, re.I)


def test_about_page_has_no_invented_team_names(client):
    html = client.get("/about").get_data(as_text=True)
    assert '"name": ""' in html
    assert "No names are pre-populated or invented" in html


def test_error_pages_html_and_api_json(client):
    html_404 = client.get("/does-not-exist")
    assert html_404.status_code == 404
    assert "text/html" in html_404.content_type

    api_404 = client.get("/api/does-not-exist")
    assert api_404.status_code == 404
    assert api_404.is_json
    assert api_404.get_json()["status"] == "error"

    api_405 = client.get("/api/predict/regression")
    assert api_405.status_code == 405
    assert api_405.is_json


def test_favicon_and_vendor_assets_served(client):
    assets = [
        "/favicon.ico",
        "/static/assets/favicon.svg",
        "/static/css/tokens.css",
        "/static/css/base.css",
        "/static/css/components.css",
        "/static/css/pages.css",
        "/static/js/core.js",
        "/static/js/charts.js",
        "/static/js/pages/home.js",
        "/static/js/pages/regression.js",
        "/static/js/pages/classification.js",
        "/static/js/pages/images.js",
        "/static/js/pages/comparison.js",
        "/static/js/pages/explorer.js",
        "/static/js/pages/about.js",
        "/static/vendor/chart.umd.js",
        "/static/vendor/hammer.min.js",
        "/static/vendor/chartjs-plugin-zoom.min.js",
        "/static/vendor/chartjs-chart-boxplot.umd.min.js",
        "/static/vendor/chartjs-chart-matrix.min.js",
        "/static/vendor/fonts/inter-latin-400-normal.woff2",
        "/static/vendor/fonts/space-grotesk-latin-700-normal.woff2",
        "/static/vendor/fonts/jetbrains-mono-latin-400-normal.woff2",
        "/static/assets/samples/demo-cat-1.jpg",
        "/static/assets/samples/demo-dog-1.jpg",
        "/static/assets/samples/demo-cat-2.jpg",
        "/static/assets/samples/demo-dog-2.jpg",
    ]
    for url in assets:
        resp = client.get(url)
        assert resp.status_code == 200, f"Asset failed: {url}"
        assert len(resp.data) > 0
