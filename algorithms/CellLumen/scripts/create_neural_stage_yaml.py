#!/usr/bin/env python3
"""Create a local Studio stage config from the unchanged unified baseline."""
from __future__ import annotations

import argparse
import copy
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
from zoneinfo import ZoneInfo

import yaml


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    cpp = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--python", type=Path, required=True,
                        help="Python with torch, numpy, scipy, tifffile and PyYAML")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    stamp = dt.datetime.now(ZoneInfo("America/Los_Angeles")).strftime("%Y%m%d_%H%M%S")
    output = (args.output or cpp / "config" / f"🧬Cell_illuminate_Ultimate_{stamp}.yaml").resolve()
    if output.exists():
        raise FileExistsError(output)
    baseline = cpp / "config/🦠CellLumen_CurrentBest_UnifiedPixelDispatch_STAGE_v3.yaml"
    runtime = cpp / "runtime/cell_lumen_neural_stage"
    manifest_path = runtime / "package_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    assert manifest["deployment_use"] == "experimental_stage"
    assert manifest["production_eligible"] is False
    for name, checksum in manifest["files"].items():
        assert sha(runtime / name) == checksum, name
    interpreter = args.python.expanduser().resolve()
    ledger = cpp / "build/standalone_candidate_ledger_audit"
    for path in (interpreter, ledger):
        if not path.is_file() or not os.access(path, os.X_OK):
            raise FileNotFoundError(f"Executable required: {path}")

    controller = dict(enabled=True, eligibleProfile="PAVAC_V3_DEFAULT",
                      pythonPath=str(interpreter), timeoutSeconds=600,
                      internalZScale=7.0, physicalZScale=4.0)
    files = {
        "runtime": runtime / "native_runtime.py",
        "packageManifest": manifest_path,
        "checkpoint": runtime / "epoch_060.pt",
        "normalizer": runtime / "normalizer.json",
        "endpointMarker": runtime / "endpoint_060.json",
        "ledger": ledger,
        "shapeSettings": runtime / "shape_settings.json",
        "trainingDomain": runtime / "training_domain.json",
    }
    for key, path in files.items():
        controller[key + "Path"] = os.path.relpath(path, output.parent)
        controller[key + "Sha256"] = sha(path)

    original = yaml.safe_load(baseline.read_text())
    document = copy.deepcopy(original)
    document["cell_lumen"] = copy.deepcopy(original["cell_lumen"])
    documents = [("PAVAC_V3_DEFAULT", document)]
    for profile, item in document["profiles"].items():
        item["expanded_config"] = copy.deepcopy(original["profiles"][profile]["expanded_config"])
        documents.append((profile, item["expanded_config"]))
    for profile, config in documents:
        lumen = config["cell_lumen"]
        pavac = profile == "PAVAC_V3_DEFAULT"
        lumen["neuralController"] = copy.deepcopy(controller) if pavac else {"enabled": False}
        lumen["output"] = dict(previewImagesEnabled=False, ellipsoidOnly=pavac)
        if pavac:
            lumen["fineTopologyPrototypeEnabled"] = False
    metadata = document["unified_density_profile_yaml"]
    metadata.update(name="Cell illuminate Pavac neural stage for Studio review",
                    generated_on=stamp, status="EXPERIMENTAL_STAGE_NOT_FINAL_GOAL",
                    neural_stage_checkpoint_sha256=controller["checkpointSha256"],
                    neural_stage_baseline_sha256=sha(baseline),
                    neural_stage_note="Training-fit evidence only. Unknown data and all biological identities are not certified. Naming follows the requested convention; this is a stage release.")
    # Check every existing algorithm value. Only export/UI policy changes here.
    for profile, config in documents:
        expected = original if config is document else original["profiles"][profile]["expanded_config"]
        actual_lumen = copy.deepcopy(config["cell_lumen"])
        actual_lumen.pop("neuralController")
        actual_lumen.pop("output")
        if profile == "PAVAC_V3_DEFAULT":
            actual_lumen["fineTopologyPrototypeEnabled"] = expected["cell_lumen"]["fineTopologyPrototypeEnabled"]
        assert actual_lumen == expected["cell_lumen"], profile
        if config is not document:
            assert {k:v for k,v in config.items() if k != "cell_lumen"} == {
                k:v for k,v in expected.items() if k != "cell_lumen"}, profile
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("# Experimental stage for visual review; not a completed Ultimate goal.\n"
                      + yaml.safe_dump(document, allow_unicode=True, sort_keys=False), encoding="utf-8")
    release = dict(schema="cell_lumen_neural_stage_release_v1", yaml=output.name,
                   yaml_sha256=sha(output), checkpoint_sha256=controller["checkpointSha256"],
                   package_manifest_sha256=sha(manifest_path), production_eligible=False)
    index = output.parent / "cell_lumen_neural_stage_release.json"
    temporary = index.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(release, ensure_ascii=False, indent=2) + "\n")
    os.replace(temporary, index)
    print(output)


if __name__ == "__main__":
    main()
