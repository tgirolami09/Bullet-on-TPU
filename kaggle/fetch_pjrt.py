#!/usr/bin/env python3
"""Download PJRT plugins (CPU, CUDA) from the latest zml/pjrt-artifacts release.

    python3 kaggle/fetch_pjrt.py DEST

Writes DEST/cpu/libpjrt_cpu.so and DEST/cuda/libpjrt_cuda.so (with whatever the archives ship
next to them). For Kaggle CPU / GPU sessions; TPU sessions use libtpu instead.
"""

import io
import json
import os
import sys
import tarfile
import urllib.request
import zipfile


def get(url):
    req = urllib.request.Request(url, headers={"User-Agent": "bullet-tpu"})
    return urllib.request.urlopen(req, timeout=300).read()


def extract(blob, name, dest):
    os.makedirs(dest, exist_ok=True)
    if name.endswith(".zip"):
        zipfile.ZipFile(io.BytesIO(blob)).extractall(dest)
    elif ".tar" in name or name.endswith(".tgz"):
        tarfile.open(fileobj=io.BytesIO(blob)).extractall(dest)
    else:
        open(os.path.join(dest, name), "wb").write(blob)


def main():
    dest = sys.argv[1]
    release = json.loads(get("https://api.github.com/repos/zml/pjrt-artifacts/releases?per_page=1"))[0]
    print("release", release["tag_name"])
    for kind in ("cpu", "cuda"):
        for asset in release["assets"]:
            n = asset["name"]
            if kind in n and "linux" in n and ("amd64" in n or "x86_64" in n):
                print("downloading", n, asset["size"])
                extract(get(asset["browser_download_url"]), n, os.path.join(dest, kind))
                break
        for root, _, files in os.walk(os.path.join(dest, kind)):
            for f in files:
                if f.startswith("libpjrt") and f.endswith(".so"):
                    src = os.path.join(root, f)
                    link = os.path.join(dest, kind, f"libpjrt_{kind}.so")
                    if src != link and not os.path.exists(link):
                        os.symlink(src, link)
                    print(kind, "plugin", src)


if __name__ == "__main__":
    main()
