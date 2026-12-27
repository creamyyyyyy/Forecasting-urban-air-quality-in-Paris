"""Create the recorded Windows x64 E2 environment using a Python 3.12 pip host."""
import argparse
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import urllib.request
import zipfile

parser=argparse.ArgumentParser()
parser.add_argument("--work",type=Path,required=True)
args=parser.parse_args()
if sys.platform!="win32" or sys.version_info[:2]!=(3,12):
    raise SystemExit("Use a Windows x64 CPython 3.12 pip host.")
work=args.work.resolve(); work.mkdir(exist_ok=True,parents=True)
tmp=work/"e2_tmp"; tmp.mkdir(exist_ok=True)
os.environ.update(TEMP=str(tmp),TMP=str(tmp))
def verify(path,expected):
    with path.open("rb") as f:
        if hashlib.file_digest(f,"sha256").hexdigest()!=expected:
            raise ValueError(f"Digest mismatch: {path}")

def unpack(path,target):
    target.mkdir(exist_ok=True)
    with zipfile.ZipFile(path) as z:
        assert all((target/entry).resolve().is_relative_to(target) for entry in z.namelist())
        z.extractall(chr(92)*2+"?"+chr(92)+str(target))

def pip(action,*args):
    subprocess.run([sys.executable,"-B","-m","pip","--isolated","--disable-pip-version-check",action,
                    "--only-binary=:all:","--no-cache-dir","--no-deps",*map(str,args)],check=True)

archive=work/"python-3.12.0-embed-amd64.zip"
if not archive.exists():
    urllib.request.urlretrieve("https://www.python.org/ftp/python/3.12.0/"+archive.name,archive)
verify(archive,"c87f000e3dae1a572e98e81daeb622f8bc6f22664093fc9c70989b5f0018d49b")
unpack(archive,work/"e2_python3120")
sci=["joblib==1.5.3","numpy==2.4.4","pandas==3.1.0","python-dateutil==4.0.0","PyYAML==6.0.3","scikit-learn==1.8.0",
     "scipy==1.17.1","threadpoolctl==3.8.0","tzdata==2026.6"]
support=["filelock==4.3.2","fsspec==2026.9.0","Jinja2==3.1.6","MarkupSafe==3.0.4","mpmath==1.3.0","networkx==3.4.2",
         "packaging==26.4","setuptools==75.6.0","six==1.17.0","sympy==1.13.1","typing-extensions==4.16.0"]
for folder,packages in [("e2_env",sci),("e2_support",support)]:
    pip("install","--target",work/folder,"--index-url","https://pypi.org/simple",*packages)
wheels=work/"e2_wheels"; wheels.mkdir(exist_ok=True)
torch_wheel=wheels/"torch-2.5.1+cpu-cp312-cp312-win_amd64.whl"
if not torch_wheel.exists():
    pip("download","-d",wheels,"--index-url","https://download.pytorch.org/whl/cpu","torch==2.5.1+cpu")
verify(torch_wheel,"a6b720410350765d3d77c01a5ce098a6c45af446284e45e87a98b8a16e7d564d")
unpack(torch_wheel,work/"e2_torch")
