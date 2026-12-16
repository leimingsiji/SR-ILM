"""Check the release without importing the tracker or deserializing weights."""
import argparse
import ast
import csv
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent
# Check external model files by digest without loading checkpoint objects.
CHECKPOINTS = {
    "yolo11m.pt": "d5ffc1a674953a08e11a8d21e022781b1b23a19b730afc309290bd9fb5305b95",
    "weights.pt": "b1ad41282047aadf77b790b39b86123242c6a86bf2a57c1432dd67936952ab09",
    "mot17_sbs_S50.pth": "eb2e83afe774c85f20b735a7fabc423659c022387187eba449419c18dd6b4fa9",
}
SPLITS = {"UAVDT official test": ("Table 2", 20, 16592, 375884),
          "VisDrone test-dev": ("Table 3", 17, 6635, 225803)}


def check(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1048576), b""):
            h.update(chunk)
    return h.hexdigest()


def text(name):
    return (ROOT / name).read_text(encoding="utf-8")


def manifest():
    files = set()
    for line in text("SHA256SUMS").splitlines():
        sha, name = line.split("  ", 1)
        path = ROOT / name
        check(name not in files and not path.is_symlink() and
              path.resolve().is_relative_to(ROOT), f"Invalid file entry: {name}")
        check(digest(path) == sha, f"Checksum mismatch: {name}")
        # Compile the source without importing GPU or tracking dependencies.
        if name.endswith(".py"):
            compile(text(name), name, "exec")
        files.add(name)
    check(len(files) == 25 and {"src/run_eval.py", "src/run_timing.py", "verify_release.py",
          "results/main_benchmarks.csv", "configs/frozen_readouts.json",
          "configs/sequence_membership.json", "configs/srilm_params.yaml"} <= files,
          "Incomplete release manifest")
    print(f"PASS  SHA-256 for {len(files)} repository files")


def parameters():
    # This frozen YAML contains only named sections and scalar numeric values.
    yaml = {}
    for row in text("configs/srilm_params.yaml").splitlines():
        row = row.split("#", 1)[0].rstrip()
        if not row:
            continue
        key, value = row.strip().split(":", 1)
        if not value:
            section = key
            yaml[section] = []
        else:
            yaml[section].append(float(value))
    # Read the active lifecycle settings from source without instantiating a tracker.
    source = text("src/tracker/lifecycle.py")
    defs = ast.parse(source)
    cls = next(n for n in defs.body if isinstance(n, ast.ClassDef) and n.name == "Lifecycle")
    init = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "__init__")
    attrs = {n.targets[0].attr: n.value.value for n in init.body if isinstance(n, ast.Assign)
             and isinstance(n.targets[0], ast.Attribute) and isinstance(n.value, ast.Constant)}
    assoc = next(ast.literal_eval(n.value) for n in defs.body if isinstance(n, ast.Assign)
                 and getattr(n.targets[0], "id", None) == "ASSOCIATION")
    check("ProgressiveMatcher(ASSOCIATION)" in source, "Association settings not applied")
    check(yaml["association"] == [assoc[f"stage{k}_threshold"] for k in (1, 2, 3)],
          "Association thresholds differ")
    fields = {
        "primary_pool": "min_conf tau_buffer max_dets_per_frame",
        "low_score_continuation": "tau_low min_conf low_iou_thresh",
        "admission": "tentative_confirmation_hits tentative_window_frames new_track_thresh "
                     "tentative_iou_threshold tentative_confirmed_candidate_inherit_iou_threshold",
        "duplicates": "duplicate_iou_threshold", "retention": "max_lost_age"}
    for category, keys in fields.items():
        check(yaml[category] == [attrs[k] for k in keys.split()], f"Settings differ: {category}")
    check(yaml["projection"] == [1, attrs["tentative_confirmation_hits"]] and
          "state.lost == 1 and state.confirmed_hits >= self.tentative_confirmation_hits" in source,
          "Projection rule differs")
    pipe, geom, motion = (text("src/tracker/" + name + ".py") for name in ("pipeline", "readout", "motion"))
    check(yaml["rolling_orb"] == [5] and "w // 5, h // 5" in motion, "ORB scale differs")
    check(yaml["boundary_gate"] == [1, .5] and all(s in pipe for s in
          ("x <= 1", "y <= 1", "bw <= aw / 2", "bh <= ah / 2")), "Boundary rule differs")
    check(yaml["geometry"] == [1024, 3, .25, .50] and all(s in geom for s in
          ("w * h >= 1024", "[t - 2, t - 1]", "np.clip(offset, -0.25, 0.25)",
           "overlap(p, other).max() >= 0.5", "overlap(b, p[None, :])[0] < 0.5")), "Geometry differs")
    data = json.loads(text("configs/frozen_readouts.json"))
    trees = data["pedestrian_forest"]
    check(yaml["pedestrian_gate"] == [len(trees), .60] and len(trees) == 3 and
          "]) >= 0.6:" in pipe, "Publication threshold differs")

    # Count the leaves and validate each split against the ten gate features.
    def validate(node):
        if len(node) == 1:
            check(0 <= node[0] <= 1, "Invalid probability")
            return 1
        feature, split, left, right = node
        check(feature in range(10) and math.isfinite(split), "Invalid tree split")
        return validate(left) + validate(right)

    check(sum(map(validate, trees)) == 24, "Unexpected forest size")
    check(len(data["shape"]) == 7 and all(len(pair) == 2 and min(pair) > 0
          for pair in data["shape"].values()), "Unexpected scale pairs")
    for key in ("temporal", "variable"):
        p = data[key]
        check(len(p["mean"]) == len(p["scale"]) == 9 and min(p["scale"]) > 0 and
              len(p["coef"]) == len(p["bias"]) == 2 and all(len(r) == 9 for r in p["coef"]),
              f"Invalid readout: {key}")
    print("PASS  Table 1 settings, 3 trees, 7 scale pairs and 2 center regressors")


def tables():
    videos = json.loads(text("configs/sequence_membership.json"))
    rows = list(csv.DictReader(text("results/main_benchmarks.csv").splitlines()))
    # The public list also covers development and supplementary groups.
    # Only the two benchmark scopes contribute to Tables 2 and 3.
    check(len(rows) == 22, "Unexpected benchmark table size")
    for name, (table, count, frames, gt) in SPLITS.items():
        v = [r for r in videos if r["scope"] == name]
        check(len(v) == len({r["sequence"] for r in v}) == count and
              sum(r["frames"] for r in v) == frames and sum(r["eligible_GT"] for r in v) == gt, name)
        selected = [r for r in rows if r["paper_reference"] == table and r["scope"] == name]
        methods = {r["method"] for r in selected}
        check(len(methods) == 11 and {"SR-ILM", "SR-ILM Core"} <= methods, table)
        for r in selected:
            # Reconstruct MOTA from error counts, allowing for the table's rounding.
            errors = sum(int(r[key]) for key in ("FP", "FN", "IDSW"))
            check(abs(100 * (1 - errors / gt) - float(r["MOTA"])) < .00501, r["method"])
        print(f"PASS  {table} | {name} | {count} videos | {frames} frames | {gt} GT | 11 rows")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--require-weights", action="store_true", help="Require both detectors")
    parser.add_argument("--with-reid", action="store_true", help="Also require the appearance model")
    args = parser.parse_args()
    manifest()
    parameters()
    tables()
    for name, expected in CHECKPOINTS.items():
        path = ROOT / "weights" / name
        # Flags require the named weights. Always check any weights present.
        required = args.with_reid if name.endswith(".pth") else args.require_weights
        check(expected in text("weights/README.md"), f"Missing digest for {name}")
        if path.is_file():
            value = digest(path)
            check(value == expected, f"Checkpoint mismatch: {name}")
            print(f"PASS  {name}")
        elif required:
            raise ValueError(f"Missing {name}")
        else:
            print(f"SKIP  {name} not present")
    print("OK  Files and settings only. Use src/run_eval.py for model inference.")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, SyntaxError, KeyError) as error:
        raise SystemExit(f"FAIL  {error}")
