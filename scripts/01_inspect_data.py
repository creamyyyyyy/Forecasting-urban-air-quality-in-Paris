"""阶段一入口。先核验发布原件，再允许基于原件审阅字段和时间轴。"""

import argparse
import hashlib
import json
import os
import platform
import sys
from importlib import metadata
from pathlib import Path
from time import perf_counter

import yaml
from quality_audit import audit


ROOT = Path(__file__).resolve().parents[1]
PACKAGES = "numpy pandas scipy scikit-learn lightgbm torch pyarrow PyYAML joblib pytest tqdm".split()


def installed_versions():
    versions = {}
    for name in PACKAGES:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def inspect_file(path, expected_md5):
    result = {"file": path.name, "published_md5": expected_md5}
    if not path.is_file():
        return {**result, "status": "missing"}
    contents = path.read_bytes()
    md5 = hashlib.md5(contents, usedforsecurity=False).hexdigest()
    return {**result, "bytes": len(contents), "md5": md5,
            "sha256": hashlib.sha256(contents).hexdigest(),
            "status": "verified" if md5 == expected_md5 else "checksum_mismatch"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/core.yaml")
    parser.add_argument("--smoke", action="store_true", help="在独立目录运行来源核验")
    parser.add_argument("--resume", action="store_true", help="复查当前原件，再继续审阅")
    args = parser.parse_args()
    start = perf_counter()
    config_path = ROOT / args.config
    config_bytes = config_path.read_bytes()
    config = yaml.safe_load(config_bytes)
    data = config["data"]
    raw = ROOT / data["raw_dir"]
    files = [inspect_file(raw / name, checksum) for name, checksum in data["published_md5"].items()]
    output = ROOT / data["audit_dir"]
    if args.smoke:
        output = output / "smoke"
    report = {
        "record": data["record_url"], "version": data["version"], "files": files,
        "config_sha256": hashlib.sha256(config_bytes).hexdigest(),
        "python": sys.version, "executable": sys.executable, "platform": platform.platform(),
        "logical_cpu_count": os.cpu_count(), "packages": installed_versions(),
        "mode": "smoke" if args.smoke else "full",
        "status": "blocked_source_files",
    }
    if all(item["status"] == "verified" for item in files):
        csv_paths = [raw / name for name in data["published_md5"] if name.endswith(".csv")]
        report["csv_byte_identical"] = csv_paths[0].read_bytes() == csv_paths[1].read_bytes()
        report["status"] = "source_verified"
        if not args.smoke:
            output.mkdir(parents=True, exist_ok=True)
            audit(raw / "Raw_DATA.csv", output, ROOT / data["processed_dir"],
                  config["experiment"]["split_fractions"])
            report["status"] = "stage_1_complete"
    report["elapsed_seconds"] = round(perf_counter() - start, 6)
    output.mkdir(parents=True, exist_ok=True)
    destination = output / "source_check.json"
    destination.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(report["status"], destination.relative_to(ROOT), report["elapsed_seconds"], "s")
    return 2 if report["status"] == "blocked_source_files" else 0


if __name__ == "__main__":
    sys.exit(main())
