"""Build independent A/B/C/D Python source copies without writing upstream."""
import difflib
import importlib
import json
from pathlib import Path
import sys

RUN = Path(__file__).resolve().parent
MAIN = Path(r"D:\doom")
OLD = MAIN / "diagnostics/2026-11-30-lif-oracle"
RUNTIME = Path(r"D:\fly\doomfly")
GRAPH = RUNTIME / "outputs/doom/malecns_v1/graph.npz"
DATA = RUNTIME / "connectome_data/malecns_v1"
FILES = ("__init__.py", "brain.py", "loop.py", "retina.py", "readout.py", "vnc_cpg.py")
CONFIG = json.loads((RUN / "config.json").read_text(encoding="utf-8"))


def write_json(path, data):
    with path.open("x", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")


def load_arm(name, module):
    sys.path.insert(0, str(RUN / "copies"))
    return importlib.import_module(f"arm_{name}.live.{module}")


def apply_exact(text, key, replacement):
    if text.count(key) != 1:
        raise ValueError(f"expected one patch location for {key!r}")
    return text.replace(key, replacement)


def diff(old, new, name):
    return "".join(difflib.unified_diff(old.splitlines(keepends=True), new.splitlines(keepends=True),
                                        "a/code/live/" + name, "b/code/live/" + name))


def build():
    original = {f: (MAIN / "code/live" / f).read_text(encoding="utf-8") for f in FILES}
    wakeup = (OLD / "candidate-stimbrain.patch").read_text(encoding="utf-8")
    wake_lines = "".join(line[1:] for line in wakeup.splitlines(keepends=True)
                         if line.startswith("+") and not line.startswith("+++"))
    markers = "        self.counts.fill(0)\n"
    w_brain = apply_exact(original["brain.py"], markers, wake_lines + markers)
    assert diff(original["brain.py"], w_brain, "brain.py") == wakeup
    g_loop = apply_exact(original["loop.py"], "retina_gain_vec=retina.rgain)",
                         "retina_gain_vec=retina_gain * retina.rgain)")
    for name, fixes in CONFIG["arm_fixes"].items():
        altered = original.copy()
        if "gain" in fixes:
            altered["loop.py"] = g_loop
        if "wakeup" in fixes:
            altered["brain.py"] = w_brain
        dest = RUN / "copies" / f"arm_{name}" / "live"
        dest.mkdir(parents=True, exist_ok=False)
        for f, source in altered.items():
            with (dest / f).open("x", encoding="utf-8", newline="\n") as stream:
                stream.write(source)
        (RUN / f"arm_{name}.patch").write_text("".join(diff(original[f], altered[f], f) for f in FILES),
                                                encoding="utf-8", newline="\n")
    print("Created source copies A/B/C/D. Verified C/D wakeup matches archived patch.")


if __name__ == "__main__":
    build()
