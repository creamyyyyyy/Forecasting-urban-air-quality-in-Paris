"""Assemble this host's audit-only CPython 3.12 packages from local wheel cache."""
import argparse
from pathlib import Path
import shutil
import zipfile

p=argparse.ArgumentParser()
p.add_argument("--target",required=True,type=Path)
p.add_argument("--pip-cache",required=True,type=Path)
p.add_argument("--yaml-package",required=True,type=Path)
a=p.parse_args()
target=a.target.resolve()
target.mkdir(parents=True,exist_ok=True)
wanted={"numpy-2.0.0","scipy-1.14.0","scikit_learn-1.5.1","threadpoolctl-3.5.0","joblib-1.4.2"}
for file in a.pip_cache.rglob("*.body"):
    if not zipfile.is_zipfile(file):
        continue
    with zipfile.ZipFile(file) as z:
        found=[name for name in z.namelist() if name.endswith(".dist-info/WHEEL")]
        if len(found)!=1:
            continue
        name=found[0].split(".dist-info/")[0]
        if name not in wanted:
            continue
        meta=z.read(found[0])
        if b"cp312-cp312-win_amd64" not in meta and b"py3-none-any" not in meta:
            continue
        assert all((target/entry).resolve().is_relative_to(target) for entry in z.namelist())
        z.extractall(target)
        print(name)
        wanted.remove(name)
if wanted:
    raise SystemExit(f"Missing local wheels: {sorted(wanted)}")
shutil.copytree(a.yaml_package,target/"yaml",ignore=shutil.ignore_patterns("*.pyd","__pycache__"),dirs_exist_ok=True)
