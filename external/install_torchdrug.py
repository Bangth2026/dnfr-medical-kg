"""Install torchdrug 0.2.1 on Python >= 3.11 (its metadata says <3.11, so pip refuses it): fetch the wheel from PyPI
directly, install it without dependency resolution, then apply patch_torchdrug.py."""
import json, os, subprocess, sys, urllib.request
meta = json.load(urllib.request.urlopen("https://pypi.org/pypi/torchdrug/0.2.1/json"))
url = [f["url"] for f in meta["urls"] if f["filename"].endswith(".whl")][0]
whl = os.path.join("/tmp", os.path.basename(url))
urllib.request.urlretrieve(url, whl)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "--ignore-requires-python", whl], check=True)
subprocess.run([sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), "patch_torchdrug.py")], check=True)
print("torchdrug 0.2.1 installed and patched")
