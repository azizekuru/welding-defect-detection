"""Preprocess and classify either complete LoHi-WELD subset."""
import argparse
import base64
import copy
import csv
import io
import json
import subprocess
import sys
from pathlib import Path

import cv2

SUBSET = "high_resolution_welds"
VARIANT = "illumination_clahe"
SUBSET_COUNTS = {SUBSET: 1022, "low_resolution_welds": 2000}
REFERENCE_SOURCES = {
    "dev_011": "200908_115650_0000000001_CAM1_NG_1.jpg",
    "dev_019": "200907_115929_0000000001_CAM1_NG_1.jpg",
    "dev_022": "200908_030045_0000000001_CAM1_OK_1.jpg",
    "dev_023": "200908_085948_0000000001_CAM1_NG_0.jpg",
}


def request_template(repo, protocol, api):
    def image_part(png):
        return {"inlineData": {"mimeType": "image/png", "data": base64.b64encode(png).decode("ascii")}}

    parts = [{"text": protocol["prompt"]}]
    for i, reference in enumerate(protocol["reference_images"], 1):
        source = repo / "data/lohi-weld/low_resolution_welds" / REFERENCE_SOURCES[reference["sample_id"]]
        image = cv2.imread(str(source), cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise ValueError(f"Cannot decode reference photo: {source}")
        ok, png = cv2.imencode(".png", image)
        if not ok or api.digest(png.tobytes()) != reference["sha256"]:
            raise ValueError(f"Reference image does not match the frozen protocol: {source.name}")
        parts.extend([{"text": f"Reference {i}:"}, image_part(png.tobytes()),
                      {"text": "Reference labels: " + json.dumps(reference["labels"])}])
    parts.extend([{"text": "QUERY PHOTOGRAPH:"}, image_part(b""),
                  {"text": "Return the four boolean fields for the single query weld only."}])
    return json.dumps({"contents": [{"role": "user", "parts": parts}],
                       "generationConfig": protocol["generation_config"]}).encode()


def capture_group(source_name):
    return Path(source_name).stem.rsplit("_", 1)[0]


def sealed_write(path, data):
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(f"Existing file differs: {path}")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_bytes(data)
        tmp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True, type=Path)
    parser.add_argument("--work", required=True, type=Path)
    parser.add_argument("--subset", choices=SUBSET_COUNTS, default=SUBSET)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prepare-only", action="store_true")
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--run", action="store_true")
    args = parser.parse_args()

    repo, work = args.repo.resolve(), args.work.resolve()
    sys.path.insert(0, str(repo / "scripts"))
    import run_development as runner
    from run_frozen_reference_test import processed
    from prepare_classical_v2 import encode

    api = runner.pilot
    protocol_path = repo / "configs/final_reference_protocol_v2.json"
    template_path = repo / "configs/final_reference_request_template_v2.json"
    protocol_bytes = protocol_path.read_bytes()
    protocol = json.loads(protocol_bytes)
    template_bytes = (template_path.read_bytes() if template_path.is_file()
                      else request_template(repo, protocol, api))
    if api.digest(template_bytes) != protocol["request_template_sha256"]:
        raise ValueError("The request template does not match the frozen protocol")
    template = json.loads(template_bytes)
    parts = template["contents"][0]["parts"]
    if parts[-2]["inlineData"] != {"mimeType": "image/png", "data": ""}:
        raise ValueError("Unexpected query image placeholder")
    model = protocol["model_requested"]
    subset = args.subset
    data = repo / "data/lohi-weld" / subset
    paths = sorted(data.glob("*.jpg"))
    if len(paths) != SUBSET_COUNTS[subset]:
        raise ValueError(f"Expected {SUBSET_COUNTS[subset]} JPG files, found {len(paths)}")
    inventory_path = repo / "reports/inventory.csv"
    with inventory_path.open(encoding="utf-8-sig", newline="") as stream:
        inventory = {row["image"]: row for row in csv.DictReader(stream) if row["subset"] == subset}
    if set(inventory) != {path.name for path in paths}:
        raise ValueError("The subset photographs do not match inventory.csv")

    output = work / "results"
    tasks, rows = [], []
    for i, path in enumerate(paths, 1):
        annotation = json.loads(path.with_suffix(".json").read_bytes())
        labels = {shape["label"] for shape in annotation["shapes"]}
        row = inventory[path.name]
        if labels != {label for label in api.CLASSES if int(row[label]) > 0}:
            raise ValueError(f"Invalid or inconsistent labels: {path.name}")
        sample_id = f"{subset}__{path.stem}"
        photo = work / "processed" / f"{sample_id}.png"
        if args.prepare_only:
            image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
            if image is None or image.shape != (int(row["height"]), int(row["width"])):
                raise ValueError(f"Unexpected dimensions: {path.name}")
            png = encode(processed(image, protocol["preprocessing"]))
            sealed_write(photo, png)
            if i % 100 == 0 or i == len(paths):
                print(f"Prepared {i}/{len(paths)}", flush=True)
        else:
            png = photo.read_bytes()
        tasks.append(dict(sample_id=sample_id, variant=VARIANT, sha256=api.digest(png), path=photo))
        rows.append(dict(sample_id=sample_id, subset=subset, source_image=path.name,
                         **{label: int(label in labels) for label in api.CLASSES}))

    manifest = work / "private_manifest.csv"
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    manifest_bytes = stream.getvalue().encode("utf-8")
    expected = {
        "model_requested": model, "purpose": f"processed_{subset.removesuffix('_welds')}_dataset",
        "reference_protocol_sha256": api.digest(protocol_bytes),
        "request_template_sha256": protocol["request_template_sha256"],
        "preprocessing": protocol["preprocessing"], "subset": subset,
        "query_labels_supplied": False, "query_variant": VARIANT,
        "private_manifest_sha256": api.digest(manifest_bytes),
        "images": [{key: value for key, value in task.items() if key != "path"} for task in tasks],
    }
    excluded_samples = []
    if subset == "low_resolution_welds":
        reference_groups = {capture_group(name) for name in REFERENCE_SOURCES.values()}
        excluded_samples = sorted(row["sample_id"] for row in rows
                                  if capture_group(row["source_image"]) in reference_groups)
        expected["metric_exclusions_reference_capture_groups"] = excluded_samples
        print(f"{len(excluded_samples)} reference/capture-group images will be excluded from metrics.")
    plan_path = work / "preparation_plan.json"
    if args.prepare_only:
        sealed_write(manifest, manifest_bytes)
        sealed_write(plan_path, (json.dumps(expected, indent=2) + "\n").encode())
        print(f"Verified {len(tasks)} processed images and labels. No API requests.")
        return 0
    if manifest.read_bytes() != manifest_bytes or json.loads(plan_path.read_bytes()) != expected:
        raise ValueError("Prepared inputs changed; check the preprocessing plan")
    if output.exists():
        saved = json.loads((output / "run_config.json").read_bytes())
        if any(saved.get(key) != value for key, value in expected.items()):
            raise ValueError("Existing results use different inputs or settings")
    cache = runner.load_records(output, tasks, model)
    reusable = {key for key, (_, record) in cache.items() if record["status"] == "ok"}

    def build_payload(png):
        body = copy.deepcopy(template)
        body["contents"][0]["parts"][-2]["inlineData"]["data"] = base64.b64encode(png).decode("ascii")
        return body

    api.build_payload = build_payload
    runner.plan = lambda _: (tasks, expected, cache, reusable)
    if excluded_samples:
        def evaluate_without_reference_groups(_):
            command = [sys.executable, str(Path(__file__).with_name("evaluate_pilot.py")),
                       "--run", str(output), "--truth", str(manifest)]
            for sample_id in excluded_samples:
                command.extend(["--exclude-sample", sample_id])
            result = subprocess.run(command, check=False).returncode
            if result == 0:
                summary_file = output / "summary.json"
                summary = json.loads(summary_file.read_bytes())
                summary.update(accuracy_evaluated=True, evaluation_directory="evaluation")
                summary_file.write_text(json.dumps(summary, indent=2), encoding="utf-8")
            return result

        runner.evaluate_locally = evaluate_without_reference_groups
    sys.argv = [sys.argv[0], "--model", model, "--output", str(output),
                "--truth", str(manifest), "--interval", "6", "--timeout", "300"]
    if args.dry_run:
        sys.argv.append("--dry-run")
    status = runner.main()
    if status == 0 and args.run:
        evaluation = output / "evaluation"
        metrics = evaluation / "metrics.json"
        report = json.loads(metrics.read_bytes())
        report["limitation"] = (
            "Complete high-resolution subset evaluated retrospectively. "
            "All images have annotations, so binary balanced accuracy is undefined."
            if subset == SUBSET else
            "Low-resolution subset evaluated retrospectively; reference capture groups "
            "were classified but excluded from scoring."
        )
        metrics.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        md = evaluation / "evaluation.md"
        text = md.read_text(encoding="utf-8").replace("# Development evaluation", f"# {subset.replace(chr(95), chr(32)).title()} evaluation")
        text = text.replace("Selected development images; no population estimate, significance claim or model ranking.",
                            report["limitation"])
        md.write_text(text, encoding="utf-8")
    return status


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, KeyError) as error:
        raise SystemExit(f"ERROR: {error}")
