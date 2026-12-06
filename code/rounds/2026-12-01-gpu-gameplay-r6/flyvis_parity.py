"""Run the author-model extraction and the exact CAOS lattice parity tests."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from urllib.request import Request, urlopen


def fetch_llvmlite(output):
    output.mkdir(parents=True, exist_ok=True)
    with urlopen("https://pypi.org/pypi/llvmlite/0.46.0/json", timeout=15) as response:
        files = json.load(response)["urls"]
    item, = (file for file in files if "cp312-cp312-manylinux2014_x86_64" in file["filename"])
    length = item["size"]
    if length > 60_000_000:
        raise RuntimeError("wheel exceeds the allocation for this download")
    target = output / item["filename"]
    if target.exists():
        raise FileExistsError(target)
    width = (length + 7) // 8

    def chunk(start):
        stop = min(start + width, length) - 1
        request = Request(item["url"], headers={"Range": f"bytes={start}-{stop}"})
        with urlopen(request, timeout=30) as block:
            assert block.status == 206
            assert block.headers.get("Content-Range") == f"bytes {start}-{stop}/{length}"
            data = block.read(stop - start + 2)
        assert len(data) == stop - start + 1
        print("range verified", start, stop, flush=True)
        return data

    with ThreadPoolExecutor(max_workers=8) as pool:
        data = b"".join(pool.map(chunk, range(0, length, width)))
    sha = hashlib.sha256(data).hexdigest()
    assert sha == item["digests"]["sha256"]
    with target.open("xb") as handle:
        handle.write(data)
    print(target.name, sha, flush=True)


def run_extract(official, output, deps, caos, log):
    env = os.environ | {
        "PYTHONPATH": str(deps.resolve()) + os.pathsep + os.environ.get("PYTHONPATH",""),
        "FLYVIS_ROOT_DIR": str(official.resolve()),
        "FLYCNS_FLYVIS_EXTRACT": str(output.resolve()),
        "MPLBACKEND": "Agg",
        "CUDA_VISIBLE_DEVICES": "0",
    }
    # The official extractor uses Tensor.numpy() at several points and expects CPU tensors.
    subprocess.run([sys.executable, str(caos / "scripts/extract_flyvis_ensemble.py"), str(output)],
                   env=env | {"CUDA_VISIBLE_DEVICES": ""}, check=True)
    with log.open("xb") as stream:
        command = [sys.executable, "-m", "pytest", "-o", "addopts=", "-m", "data", "-q", "-rs",
                   str(caos / "tests/test_graded_parity.py")]
        result = subprocess.run(command, env=env, stdout=stream, stderr=subprocess.STDOUT)
    print(log.read_text(encoding="utf-8"), flush=True)
    result.check_returncode()
    assert "2 passed" in log.read_text(encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    command = parser.add_subparsers(dest="command", required=True)
    wheel = command.add_parser("wheel")
    wheel.add_argument("output", type=Path)
    extract = command.add_parser("extract")
    for name in ("official", "output", "deps", "caos", "log"):
        extract.add_argument(name, type=Path)
    args = parser.parse_args()
    if args.command == "wheel":
        fetch_llvmlite(args.output)
    else:
        run_extract(args.official, args.output, args.deps, args.caos, args.log)
