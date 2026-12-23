# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Offline regression checks for benchmark parsing, aggregation, and Sphinx output."""

import csv
import io
import json
import re
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from unittest.mock import Mock, patch

import pytest
from docs.source._ext.benchmark_report import data
from sphinx.application import Sphinx
from sphinx.util.docutils import docutils_namespace


def csv_text(rows: list[dict]) -> str:
    """Produce pipeline-shaped CSV, including optional flattened configuration."""
    stream = io.StringIO()
    columns = list(dict.fromkeys([*data.REQUIRED_COLUMNS, *[column for _, _, column in data.METRICS]]))
    writer = csv.DictWriter(stream, fieldnames=[*columns, "run_timestamp", "model.layers"])
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue()


def row(category: str = "bottle", version: str = "2.7.0", score: float = 0.9, timestamp: str = "") -> dict:
    """Build one pipeline-shaped category measurement."""
    return {
        "data.class_path": "MVTecAD",
        "data.init_args.category": category,
        "model.class_path": "Padim",
        "anomalib_version": version,
        "run_timestamp": timestamp,
        "model.layers": '["layer2", "layer3"]\nquoted config',
        **{column: score for _, _, column in data.METRICS},
    }


def test_csv_quoting() -> None:
    """BOM, CRLF, escaped quotes, embedded newlines, and unused config columns work."""
    runs = data.parse_benchmark_csv("\ufeff" + csv_text([row()]))
    assert len(runs) == 1
    assert runs[0].image_auroc == 0.9
    assert runs[0].category == "bottle"


@pytest.mark.parametrize("score", ["NaN", "inf", "", "bad", "-0.1", "1.1"])
def test_invalid_metrics(score: str) -> None:
    """Invalid measurements fail explicitly instead of becoming misleading chart values."""
    record = row()
    record["image_AUROC"] = score
    with pytest.raises(ValueError, match="Benchmark CSV record"):
        data.parse_benchmark_csv(csv_text([record]))


def test_missing_headers() -> None:
    """Renamed or missing headers fail before aggregation."""
    with pytest.raises(ValueError, match="missing required columns"):
        data.parse_benchmark_csv("data.class_path\nMVTecAD\n")


def test_absent_pixel_columns() -> None:
    """Legacy image-only CSVs need not include pixel columns at all."""
    record = {key: value for key, value in row().items() if not key.startswith("pixel_")}
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=list(record))
    writer.writeheader()
    writer.writerow(record)
    runs = data.parse_benchmark_csv(stream.getvalue())
    assert runs[0].pixel_f1 is None
    assert data.leaderboard_for_dataset(runs, "MVTecAD", "2.7.0")[0].pixel_auroc is None
    assert data.category_history(runs, "MVTecAD", "Padim")["series"][0]["values"]["pixel_f1"] == [None]


def test_missing_pixel_values_do_not_dilute_average() -> None:
    """Only available pixel scores contribute to the pixel average."""
    first, second = row(), row(category="grid")
    second["pixel_AUROC"] = "NaN"
    second["pixel_F1Score"] = ""
    runs = data.parse_benchmark_csv(csv_text([first, second]))
    assert data.leaderboard_for_dataset(runs, "MVTecAD", "2.7.0")[0].pixel_auroc == pytest.approx(0.9)
    assert runs[1].pixel_auroc is runs[1].pixel_f1 is None


def test_equal_category_weight_and_latest_measurements() -> None:
    """Repeated runs neither overweight categories nor replace newer measurements."""
    runs = data.parse_benchmark_csv(
        csv_text([
            row(score=0.1, timestamp="2026-10-20-01_00_00"),
            row(score=0.8, timestamp="2026-10-21-01_00_00"),
            row(score=1.0, timestamp="2026-10-21-01_00_00"),
            row(category="grid", score=0.5),
        ]),
    )
    entry = data.leaderboard_for_dataset(runs, "MVTecAD", "2.7.0")[0]
    assert entry.image_auroc == pytest.approx(0.7)
    assert entry.category_count == 2


def test_timestamped_history_and_gaps() -> None:
    """Nightly runs sharing one version remain separate; absent categories are null."""
    runs = data.parse_benchmark_csv(
        csv_text([
            row(score=0.9, timestamp="2026-10-20-01_00_00"),
            row(category="grid", score=0.6, timestamp="2026-10-20-01_00_00"),
            row(score=0.8, timestamp="2026-10-21-01_00_00"),
        ]),
    )
    history = data.category_history(runs, "MVTecAD", "Padim")
    assert len(history["versions"]) == 2
    assert history["category_counts"] == [2, 1]
    grid = next(series for series in history["series"] if series["label"] == "grid")
    assert grid["values"]["image_auroc"] == [0.6, None]
    assert history["series"][0]["values"]["image_auroc"] == [0.75, 0.8]


def test_legacy_versions() -> None:
    """Historical CSVs without timestamps retain semantic version order."""
    runs = data.parse_benchmark_csv(csv_text([row(version="2.10.0"), row(version="2.9.0")]))
    history = data.category_history(runs, "MVTecAD", "Padim")
    assert history["versions"] == ["2.9.0", "2.10.0"]


def test_hundreds_of_runs() -> None:
    """A long history retains every nightly point instead of collapsing by version."""
    runs = data.parse_benchmark_csv(
        csv_text([row(timestamp=f"2026-10-22-01_{index // 60:02d}_{index % 60:02d}") for index in range(300)]),
    )
    history = data.category_history(runs, "MVTecAD", "Padim")
    assert len(history["versions"]) == 300
    assert len(history["series"][0]["values"]["image_auroc"]) == 300


def test_unavailable() -> None:
    """Network errors report unavailable data instead of failing the build."""
    with patch.object(data.requests, "get", side_effect=data.requests.ConnectionError("offline")):
        assert data.load_csv("https://example.test/results.csv") is None


def test_truncated_response() -> None:
    """A body shorter than its Content-Length reports unavailable data instead of failing the build."""

    class Truncated(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            self.send_response(200)
            self.send_header("Content-Length", "1000")
            self.end_headers()
            self.wfile.write(b"model.class_path\n")
            self.close_connection = True

        def log_message(self, *_args: object) -> None:
            pass

    server = HTTPServer(("127.0.0.1", 0), Truncated)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        assert data.load_csv(f"http://127.0.0.1:{server.server_port}/results.csv") is None
    finally:
        server.shutdown()
        server.server_close()


def test_no_local_file_urls() -> None:
    """Configured remote input accepts only HTTP(S)."""
    with pytest.raises(ValueError, match="HTTP"):
        data.load_csv("file:///etc/passwd")


def build_docs(tmp_path: Path, response: Mock | Exception, builder: str = "html") -> Path:
    """Run a strict isolated Sphinx build with the CSV fetch mocked."""
    source = tmp_path / "source"
    source.mkdir(exist_ok=True)
    extension = Path(__file__).resolve().parents[3] / "docs/source/_ext"
    (source / "conf.py").write_text(
        f"import sys\nsys.path.insert(0, {str(extension)!r})\n"
        "extensions = ['benchmark_report']\n"
        "benchmark_csv_source = 'https://example.test/results.csv'\n",
    )
    (source / "index.rst").write_text("Report\n======\n\n.. toctree::\n\n   markdown/benchmarks\n")
    (source / "markdown").mkdir(exist_ok=True)
    (source / "markdown/benchmarks.rst").write_text(
        "Benchmarks\n==========\n\n.. benchmark-leaderboard::\n\n.. benchmark-history::\n",
    )
    output = tmp_path / builder
    warnings = io.StringIO()
    with docutils_namespace(), patch.object(data.requests, "get", side_effect=[response]):
        app = Sphinx(
            str(source),
            str(source),
            str(output),
            str(tmp_path / "doctrees"),
            builder,
            status=io.StringIO(),
            warning=warnings,
            warningiserror=True,
        )
        app.build()
    assert app.statuscode == 0, warnings.getvalue()
    return output


def test_sphinx_build(tmp_path: Path) -> None:
    """A strict isolated Sphinx build emits links, chart payloads, and matching downloads."""
    text = csv_text([row(), row(version="2.8.0")])
    output = build_docs(tmp_path, Mock(content=text.encode()))
    html = (output / "markdown/benchmarks.html").read_text()
    assert 'href="#benchmark-mvtecad-padim"' in html
    payload = json.loads(re.search(r'class="benchmark-chart-data">(.*?)</script>', html)[1])
    assert payload["versions"] == ["2.7.0", "2.8.0"]
    assert 'href="../_static/benchmark-data/results.csv"' in html
    assert "plotly-basic-3.1.0.min.js" in html
    assert "plotly-basic-3.1.0.min.js" not in (output / "index.html").read_text()
    assert data.parse_benchmark_csv(
        (output / "_static/benchmark-data/results.csv").read_text(),
    ) == data.parse_benchmark_csv(text)


def test_sphinx_build_unavailable(tmp_path: Path) -> None:
    """An unreachable source still builds, with a notice and no stale download."""
    output = build_docs(tmp_path, data.requests.ConnectionError("offline"))
    html = (output / "markdown/benchmarks.html").read_text()
    assert "Benchmark results are currently unavailable" in html
    assert "results.csv" not in html
    assert not (output / "_static/benchmark-data/results.csv").exists()


def test_sphinx_build_latex(tmp_path: Path) -> None:
    """PDF/LaTeX output renders tables with plain model names instead of dangling anchors."""
    output = build_docs(tmp_path, Mock(content=csv_text([row()]).encode()), builder="latex")
    tex = next(output.glob("*.tex")).read_text()
    assert "Padim" in tex
    assert "benchmark-mvtecad-padim" not in tex
    assert "results.csv" not in tex


def test_unavailable_rebuild_removes_stale_csv(tmp_path: Path) -> None:
    """Rebuilding into existing output while unavailable does not keep serving old measurements."""
    output = build_docs(tmp_path, Mock(content=csv_text([row()]).encode()))
    assert (output / "_static/benchmark-data/results.csv").exists()
    build_docs(tmp_path, data.requests.ConnectionError("offline"))
    assert "Benchmark results are currently unavailable" in (output / "markdown/benchmarks.html").read_text()
    assert not (output / "_static/benchmark-data/results.csv").exists()
