"""Validate exported JSON, the frozen source receipts and chart-specific identities."""
from pipeline import OUT, ROOT, DOCS, read_json, write_json, asset_inventory, source_audit
import explore
import forecast
import mechanism
import json


def reject_constant(value):
    raise ValueError("Non-finite JSON value: " + value)


def main():
    report = {"status": "failed"}
    try:
        report["source"] = source_audit()
        manifest = read_json(OUT / "manifest.json")
        assert manifest["files"] == asset_inventory()
        assert len(manifest["charts"]) == 20
        for item in manifest["files"]:
            with (OUT / item["path"]).open(encoding="utf-8") as f:
                json.load(f, parse_constant=reject_constant)
        for module in [explore, forecast, mechanism]:
            report[module.__name__] = module.validate(ROOT, OUT)
        assert read_json(OUT / "overview/findings.json") == report["mechanism"]["findings"]
        report.update(status="passed", charts=20, frontend_files=len(manifest["files"])+1,
                      frontend_bytes=sum(x["bytes"] for x in manifest["files"])+(OUT/"manifest.json").stat().st_size)
    except Exception as exc:
        report["error"] = repr(exc)
        raise
    finally:
        write_json(DOCS / "data_validation.json", report)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

