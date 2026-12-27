"""Shared paths and inventory for the read-only dashboard export."""
from pathlib import Path
import csv
import hashlib
import json
import sys

PROJECT = Path(__file__).resolve().parents[2]
SITE = PROJECT / "dashboard"
ROOT = PROJECT / "outputs" / "dashboard_data"
OUT = SITE / "public" / "data"
DOCS = SITE / "docs"
local_deps = PROJECT / ".stage2-deps" / f"cp{sys.version_info.major}{sys.version_info.minor}"
if local_deps.is_dir():
    sys.path.insert(0, str(local_deps))


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def csv_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def source_audit():
    manifest = csv_rows(ROOT / "manifest.csv")
    schema = read_json(ROOT / "field_schema.json")
    catalog = csv_rows(ROOT / "chart_catalog.csv")
    availability = csv_rows(ROOT / "data_completeness.csv")
    audit = read_json(ROOT / "dashboard_data_audit.json")
    assert (ROOT / "README.md").read_text(encoding="utf-8")
    assert audit["status"] == "passed"
    for row in manifest:
        file = ROOT / row["path"]
        assert file.stat().st_size == int(row["size_bytes"]) and digest(file) == row["sha256"], file
    return {"verified_file_hashes": len(manifest), "source_schemas": len(schema["files"]),
            "source_catalog_entries": len(catalog), "historical_gaps": [r["asset"] for r in availability if r["exists"] == "False"]}


def asset_inventory():
    return [{"path": p.relative_to(OUT).as_posix(), "bytes": p.stat().st_size, "sha256": digest(p)}
            for p in sorted(OUT.rglob("*.json")) if p != OUT / "manifest.json"]

