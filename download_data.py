"""Fetch and verify the three public battery datasets used in Sections 4.4–4.5.

    python download_data.py            # download what can be downloaded, verify everything present
    python download_data.py --verify   # only verify files already in data/

Keysight 21700 cells (Zenodo, CC BY 4.0) are downloaded automatically and checked against the MD5
sums that Zenodo publishes. The TUM and LiPo archives are served through pages that need a browser;
download them by hand from the addresses below, put the zip files in data/ under any name, and run
this script again: it unpacks them and checks the unpacked files against the SHA-256 sums of the
versions used in the manuscript.

The QuantumScape benchmark (Sections 4.4-4.7) is cloned from GitHub by experiments/03_quantumscape.py.
"""
import argparse
import glob
import hashlib
import json
import os
import sys
import urllib.request
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")

TUM = {
    "name": "TUM impedance data with ECM (Lin et al., 2026)",
    "page": "https://doi.org/10.14459/2025mp1838532",
    "zip_marker": "m1838532",
    "target": os.path.join(DATA, "tum"),
    "files": {   # path inside data/tum -> sha256
        "m1838532/Impedance_data/Impedance_data_with_ECM_A.txt":
            "672df7430d52cdce1861541d3bb9228c74db1bd74e009e2323be155c83ebcacb",
        "m1838532/Impedance_data/Impedance_data_with_ECM_B.txt":
            "d98276fa47531261a5213a66a58492177894812c640d42875d3c9276006af28d",
    },
}
LIPO = {
    "name": "LiPo LP-503562-IS-3 EIS, capacity and ECM data (Galeotti et al., 2023)",
    "page": "https://doi.org/10.17632/stcppt2r68.1",
    "zip_marker": "LiPo",
    "target": os.path.join(DATA, "lipo"),
    "tree_files": 7005,
    "tree_sha256": "b465e703346aa23dfc8c0dec789101561dc002adc53f325fb4ed88280ef69ad7",
}
KEYSIGHT = {
    "name": "EIS data of 54 21700 cells (Moertelmaier, Kasper & Clark, 2025)",
    "record": "https://zenodo.org/api/records/15422339",
    "target": os.path.join(DATA, "keysight"),
}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def tree_hash(root):
    """One SHA-256 over all files below root: their relative paths and contents, in sorted order."""
    h, n = hashlib.sha256(), 0
    for base, dirs, files in os.walk(root):
        dirs.sort()
        for f in sorted(files):
            p = os.path.join(base, f)
            rel = "./" + os.path.relpath(p, root)
            h.update(rel.encode())
            h.update(bytes.fromhex(sha256(p)))
            n += 1
    return n, h.hexdigest()


def safe_unzip(zpath, target):
    """Unpack without following links or writing outside target."""
    os.makedirs(target, exist_ok=True)
    root = os.path.realpath(target)
    with zipfile.ZipFile(zpath) as z:
        for m in z.infolist():
            dest = os.path.realpath(os.path.join(target, m.filename))
            if not dest.startswith(root + os.sep) and dest != root:
                raise SystemExit(f"Refusing unsafe path in {zpath}: {m.filename}")
        z.extractall(target)


def find_zip(marker):
    hits = [p for p in glob.glob(os.path.join(DATA, "*.zip")) if marker.lower() in os.path.basename(p).lower()]
    return hits[0] if hits else None


def do_tum():
    t = TUM
    missing = [f for f in t["files"] if not os.path.exists(os.path.join(t["target"], f))]
    if missing:
        z = find_zip(t["zip_marker"])
        if z is None:
            print(f"[TUM] not found. Download the zip from {t['page']} into data/ and run again.")
            return False
        safe_unzip(z, t["target"])
    ok = True
    for f, h in t["files"].items():
        p = os.path.join(t["target"], f)
        good = os.path.exists(p) and sha256(p) == h
        ok &= good
        print(f"[TUM] {f}: {'OK' if good else 'CHECKSUM MISMATCH or missing'}")
    return ok


def do_lipo():
    t = LIPO
    if not os.path.isdir(t["target"]) or not os.listdir(t["target"]):
        z = find_zip(t["zip_marker"])
        if z is None:
            print(f"[LiPo] not found. Download the zip from {t['page']} into data/ and run again.")
            return False
        safe_unzip(z, t["target"])
    n, h = tree_hash(t["target"])
    good = n == t["tree_files"] and h == t["tree_sha256"]
    print(f"[LiPo] {n} files: {'OK' if good else 'CHECKSUM MISMATCH (files differ from the version used)'}")
    return good


def do_keysight(verify_only):
    t = KEYSIGHT
    os.makedirs(t["target"], exist_ok=True)
    try:
        with urllib.request.urlopen(t["record"], timeout=60) as r:
            rec = json.load(r)
    except Exception as e:  # network problems: report, do not crash
        print(f"[Keysight] could not read the Zenodo record ({type(e).__name__}); skipped.")
        return False
    n, missing, changed = 0, [], []
    for f in rec.get("files", []):
        key, md5 = f["key"], f["checksum"].split(":", 1)[1]
        if not key.startswith("ID") or not key.endswith(".csv"):
            continue
        n += 1
        p = os.path.join(t["target"], key)
        if not os.path.exists(p) and not verify_only:
            urllib.request.urlretrieve(f["links"]["self"], p)
        if not os.path.exists(p):
            missing.append(key)
        elif hashlib.md5(open(p, "rb").read()).hexdigest() != md5:
            changed.append(key)
    if missing:
        print(f"[Keysight] {len(missing)} of {n} cell files not downloaded yet (run without --verify).")
    if changed:
        print(f"[Keysight] CHECKSUM MISMATCH: {', '.join(sorted(changed))}")
    if not missing and not changed:
        print(f"[Keysight] {n} cell files OK")
    return not missing and not changed


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--verify", action="store_true", help="do not download, only verify")
    args = ap.parse_args()
    os.makedirs(DATA, exist_ok=True)
    res = {"TUM": do_tum(), "LiPo": do_lipo(), "Keysight": do_keysight(args.verify)}
    print("\nSummary:", ", ".join(f"{k} {'OK' if v else 'not ready'}" for k, v in res.items()))
    sys.exit(0 if all(res.values()) else 1)


if __name__ == "__main__":
    main()
