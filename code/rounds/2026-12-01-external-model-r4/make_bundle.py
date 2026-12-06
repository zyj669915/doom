import hashlib, json, os, zipfile, datetime

ROOT = os.path.dirname(os.path.abspath(__file__))
SKIP_DIRS = {"CAOS_FlyCNS", "__pycache__", ".venv"}
SKIP_EXT = {".npy"}
SKIP_FILES = {"r4_lite_graph.npz", "optic_lobe_net.npz", "REVIEW_PACKAGE_R4.zip"}
INCLUDE_DIRS = {"hybrid_runs", "doom_runs", "target_test"}


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


files = []
for dirpath, dirnames, filenames in os.walk(ROOT):
    dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS]
    rel_dir = os.path.relpath(dirpath, ROOT)
    if rel_dir != "." and rel_dir.split(os.sep)[0] not in INCLUDE_DIRS:
        continue
    for fn in filenames:
        if fn in SKIP_FILES or os.path.splitext(fn)[1] in SKIP_EXT:
            continue
        p = os.path.join(dirpath, fn)
        files.append((os.path.relpath(p, ROOT).replace("\\", "/"), p, os.path.getsize(p)))

entries = [{"path": r, "bytes": s, "sha256": sha(p)} for r, p, s in sorted(files)]
manifest = {
    "round": "R4",
    "date": "2026-12-01",
    "generated": datetime.datetime.now().isoformat(timespec="seconds"),
    "caos_commit": open(os.path.join(ROOT, "git_commit.txt")).read().strip(),
    "status_counts": {"PASS": 9, "FAIL": 3, "UNVERIFIED": 2, "BLOCKED": 2, "NOT_RUN": 7},
    "headline": {
        "vp_spikes_300ms_flash": 4097,
        "descending": 1933,
        "vnc_motor": 1581,
        "grey_total_spikes": 0,
        "doom_neural_final_err_deg": [24.33, -12.51],
        "doom_centroid_final_err_deg": [8.27, -8.40],
    },
    "files": entries,
}
with open(os.path.join(ROOT, "manifest.json"), "w", encoding="utf-8") as f:
    json.dump(manifest, f, indent=2, ensure_ascii=False)

zp = os.path.join(ROOT, "REVIEW_PACKAGE_R4.zip")
with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
    for e in entries:
        z.write(os.path.join(ROOT, e["path"]), "R4/" + e["path"])
    z.write(os.path.join(ROOT, "manifest.json"), "R4/manifest.json")
print(len(entries), "files", round(os.path.getsize(zp) / 1e6, 2), "MB")
