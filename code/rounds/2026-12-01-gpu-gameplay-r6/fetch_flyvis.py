"""Fetch only the official pretrained archive using the published downloader metadata."""
import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
import urllib.error
from urllib.parse import urlencode
from urllib.request import urlopen
from zipfile import ZipFile

CHECKSUM = "71c78d4070556a536b13b23ee3139cd2788aa2a9d07d430a223b4edead281db1"
FILE = "results_pretrained_models.zip"


def public_params(wheel):
    with ZipFile(wheel) as archive:
        source = ast.parse(archive.read("flyvis_cli/download_pretrained_models.py"))
    values = {}
    for node in ast.walk(source):
        if not isinstance(node, ast.Assign) or not isinstance(node.value, ast.Constant):
            continue
        for target in node.targets:
            if isinstance(target, ast.Name) and target.id in ("folder_id", "api_key"):
                values[target.id] = node.value.value
    return values


def http_json(path, query):
    with urlopen("https://www.googleapis.com/drive/v3/" + path + "?" + urlencode(query), timeout=20) as response:
        return json.load(response)


def run(wheel, output):
    output.mkdir(parents=True, exist_ok=False)
    config = public_params(wheel)
    query = f"'{config['folder_id']}' in parents and mimeType='application/zip'"
    response = http_json("files", {"q": query, "fields": "files(id,name,size)", "key": config["api_key"]})
    artifact, = (item for item in response["files"] if item["name"] == FILE)
    expected_bytes = int(artifact["size"])
    if expected_bytes > 16 * 2**20:
        raise RuntimeError("author archive grew beyond the bounded download allowance")
    url = "https://www.googleapis.com/drive/v3/files/" + artifact["id"] + "?" + urlencode(
        {"alt": "media", "key": config["api_key"]})
    downloaded = output / FILE
    with urlopen(url, timeout=30) as response, downloaded.open("xb") as dst:
        data = response.read(expected_bytes + 1)
        dst.write(data)
    sha = hashlib.sha256(data).hexdigest()
    assert len(data) == expected_bytes and sha == CHECKSUM
    model_root = output / "models"
    model_root.mkdir()
    with ZipFile(downloaded) as zipped:
        for info in zipped.infolist():
            path = model_root / info.filename
            if not path.resolve().is_relative_to(model_root.resolve()):
                raise ValueError("author archive contains an out-of-root file entry")
        zipped.extractall(model_root)
    with (output / "source.json").open("x", encoding="utf-8") as file:
        json.dump({"source": "official FlyVis 1.2.0 downloader", "file": FILE, "bytes": len(data),
                   "sha256": sha, "wheel": wheel.name}, file, indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("wheel", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    try:
        run(args.wheel, args.output)
    except urllib.error.URLError as exc:
        raise SystemExit(f"official archive download failed: {type(exc).__name__} status={getattr(exc, 'code', None)}")
