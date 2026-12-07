"""Bind a Studio run to fresh native evidence without importing an ML runtime.

An enabled YAML describes intent, not execution. Only a consistent completed
bridge, worker, fresh feature manifest and exported CSV can report ML applied.
This receipt verifies local artifacts; it is not an operating-system IO trace.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
from pathlib import Path
import re
import time
import uuid

import yaml

from ..runtime.portable_config import (
    auxiliary_resource_pins, portable_metadata, portable_binary,
    read_document, resolve_document,
)

SCHEMA = "studio_auto_detection_receipt_v1"
START_FILE = "auto_detection_receipt_start.json"
FINISH_FILE = "auto_detection_receipt.json"
COMPONENTS = {
    "runtime": "runtime", "package_manifest": "packageManifest",
    "checkpoint": "checkpoint", "normalizer": "normalizer",
    "endpoint_marker": "endpointMarker", "ledger": "ledger",
    "shape_settings": "shapeSettings", "training_domain": "trainingDomain",
}
SELECTOR = re.compile(r"^\[CellLumen Standalone Runtime Profile Selector\].*?selected=(\S+).*?ambiguous=(\d).*?reason=(\S+)", re.M)


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _json(path: Path):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            _require(key not in result, f"Duplicate JSON field: {key}")
            result[key] = value
        return result
    return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique)


def _write(path: Path, value):
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def _rows(path: Path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def _merge(base, overlay):
    result = dict(base)
    for key, value in overlay.items():
        result[key] = _merge(result[key], value) if isinstance(result.get(key), dict) and isinstance(value, dict) else value
    return result


def _yaml(path: Path, pins, chain=()):
    path = path.resolve()
    _require(path not in chain, "Circular YAML base_config")
    pins[str(path)] = _sha(path)
    document = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    _require(isinstance(document, dict), "YAML root must be a mapping")
    base = document.get("base_config")
    if base:
        base_path = Path(str(base)).expanduser()
        document = _merge(_yaml(base_path if base_path.is_absolute() else path.parent / base_path, pins, (*chain, path)), document)
    return document


def _controller(document):
    value = document.get("cell_lumen", {}).get("neuralController", {})
    _require(isinstance(value, dict), "neuralController must be a mapping")
    return value


def _package_sources(package, runtime):
    schema = package.get("schema")
    _require(schema in ("cell_lumen_selection_package_v1", "native_neural_package_actual_views_v3"),
             "Unsupported neural package schema")
    legacy = schema == "native_neural_package_actual_views_v3"
    root = runtime.parent if legacy else runtime.parent.parent
    sources = {}
    for name, digest in package["files"].items():
        _require(not legacy or Path(name).name == name, "Legacy package source must be a basename")
        path = (root / name).resolve()
        _require(path.is_relative_to(root), "Package source path escapes runtime")
        sources[path] = digest
    return sources


def _pin_controller(controller, config_dir, pins):
    _require(controller.get("enabled") is True, "Controller enabled must be boolean true")
    binding = {"eligible_profile": controller.get("eligibleProfile"), "components": {}}
    for name, camel in COMPONENTS.items():
        path = Path(str(controller[camel + "Path"])).expanduser()
        path = (path if path.is_absolute() else config_dir / path).resolve()
        digest = _sha(path)
        _require(digest == controller[camel + "Sha256"], f"{name} checksum differs from YAML: {path}")
        pins[str(path)] = digest
        binding["components"][name] = {"path": str(path), "sha256": digest}
    package = _json(Path(binding["components"]["package_manifest"]["path"]))
    runtime = Path(binding["components"]["runtime"]["path"])
    for path, digest in _package_sources(package, runtime).items():
        _require(_sha(path) == digest, f"Package source checksum mismatch: {path}")
        pins[str(path)] = digest
    endpoint = _json(Path(binding["components"]["endpoint_marker"]["path"]))
    checkpoint = binding["components"]["checkpoint"]["sha256"]
    legacy = package["schema"] == "native_neural_package_actual_views_v3"
    expected_schema = 1 if legacy else 2
    _require(controller.get("responseSchema", 1) == expected_schema, "Response schema differs from model package")
    if legacy:
        domain = _json(Path(binding["components"]["training_domain"]["path"]))
        for name in ("checkpoint", "normalizer", "endpoint_marker"):
            _require(domain["bindings"][name + "_sha256"] == binding["components"][name]["sha256"],
                     f"Legacy training domain {name} differs")
    else:
        for name, digest in package["components"].items():
            _require(name in binding["components"] and digest == binding["components"][name]["sha256"], f"Package {name} binding mismatch")
        _require(endpoint["epoch"] == package["epoch"], "Checkpoint endpoint differs from package")
        _require(package["domain_bindings"]["checkpoint_sha256"] == checkpoint, "Training domain checkpoint differs")
    _require(endpoint["checkpoint_sha256"] == checkpoint, "Checkpoint endpoint differs from package")
    binding.update(epoch=endpoint["epoch"], response_schema=expected_schema, package_schema=package["schema"],
                   production_eligible=package.get("production_eligible"),
                   domain_probe_policy=controller.get("ambiguousDomainProbePolicy", "eligible_soft_winner_v1"))
    return binding


def prepare_auto_detection_receipt(binary: Path, config_path: Path, input_tiff: Path,
                                   output_dir: Path, *, write: bool = True,
                                   resolved_config_path: Path | None = None) -> dict:
    """Capture before starting QProcess without loading the model.

    Portable presets probe ML interpreter dependencies in a separate process.

    Return can_run=False on a binding error. Callers should show the issues and
    stop this dispatch, rather than silently falling back to another backend.
    """
    binary, config, raw, out = [Path(p).expanduser().resolve() for p in (binary, config_path, input_tiff, output_dir)]
    start = dict(schema=SCHEMA, run_id=uuid.uuid4().hex, started_ns=time.time_ns(),
                 status="inprogress", binary=str(binary), config=str(config), raw=str(raw),
                 output_dir=str(out), pins={}, controllers={}, enabled_profiles=[],
                 default_profile="", existing_paths=[], errors=[], preflight_verified=False,
                 ml_used=False, evidence_valid=False, can_run=False, issues=[], ml_requested=False)
    try:
        _require(out.is_dir(), "Run output directory does not exist")
        start["existing_paths"] = [str(p.resolve()) for p in out.rglob("*") if p.is_file()]
        _require(not (out / START_FILE).exists(), "A previous receipt already owns this output directory")
        _require(not (out / "neural_controller").exists(), "Pre-existing neural artifacts; use a fresh output directory")
        for path in (binary, raw):
            start["pins"][str(path)] = _sha(path)
        document = _yaml(config, start["pins"])
        if document.get("platform_candidate"):
            start["platform_candidate"] = document["platform_candidate"]
        if portable_metadata(document) is not None:
            _require(portable_binary(document) == binary, "Backend differs from the selected portable YAML")
            _require(resolved_config_path is not None, "Portable YAML has no resolved config for this run")
            resolved_config = Path(resolved_config_path).expanduser().resolve()
            _require(resolved_config.is_relative_to(out) and resolved_config != config,
                     "Resolved config must be a separate file in this run output")
            resolved_document = read_document(resolved_config)
            _require(resolved_document == resolve_document(document),
                     "Resolved config differs from the selected YAML and installed resources")
            start["resolved_config"] = str(resolved_config)
            start["pins"][str(resolved_config)] = _sha(resolved_config)
            start["pins"].update(auxiliary_resource_pins(document))
            document = resolved_document
        metadata, profiles = document.get("unified_density_profile_yaml", {}), document.get("profiles", {})
        default = metadata.get("default_profile", next(iter(profiles), "") if profiles else "")
        start["default_profile"] = default
        start["profile_names"] = list(profiles)
        documents = {"__root__": document}
        documents.update({name: profile.get("expanded_config", {}) for name, profile in profiles.items()})
        for name, doc in documents.items():
            ctl = _controller(doc)
            _require(isinstance(ctl.get("enabled", False), bool), "Invalid enabled field")
            if ctl.get("enabled") is True:
                start["ml_requested"] = True
                start["enabled_profiles"].append(name)
                start["controllers"][name] = _pin_controller(ctl, config.parent, start["pins"])
        start["neural_configured"] = bool(start["enabled_profiles"])
        models = {}
        for profile, binding in start["controllers"].items():
            checkpoint = binding["components"]["checkpoint"]
            manifest = binding["components"]["package_manifest"]
            key = (checkpoint["path"], checkpoint["sha256"], manifest["sha256"])
            models.setdefault(key, dict(checkpoint_path=checkpoint["path"], checkpoint_sha256=checkpoint["sha256"],
                                        epoch=binding["epoch"], package_manifest_sha256=manifest["sha256"], profiles=[]))["profiles"].append(profile)
        start["model_bindings"] = list(models.values())
        start["model_role"] = "Brightness candidates → learned keep / merge / new candidate selection → brightness ellipsoids"
        if start["controllers"] and all(b["response_schema"] == 1 for b in start["controllers"].values()):
            start["model_role"] = "Legacy model: brightness candidates → learned merge / rescue → brightness ellipsoids; original detections cannot be rejected"
        start["preflight_verified"] = True
        start["can_run"] = True
    except (OSError, ValueError, KeyError, TypeError, yaml.YAMLError) as exc:
        start["errors"].append(str(exc))
        start["status"] = "unverified"
    start["issues"] = list(start["errors"])
    start["summary"], start["details"] = format_auto_detection_receipt(start)
    if write and not (out / START_FILE).exists():
        _write(out / START_FILE, start)
    return start


def _artifact(path, out, start):
    path = Path(path).resolve()
    _require(path.is_relative_to(out) and path.is_file(), f"Evidence outside this run or missing: {path}")
    _require(str(path) not in start["existing_paths"], f"Evidence existed before this run: {path}")
    _require(path.stat().st_mtime_ns >= start["started_ns"], f"Evidence predates this run: {path}")
    return path


def _fresh_inputs(work, raw, base, start):
    out = Path(start["output_dir"])
    inputs = _json(_artifact(work / "inputs/manifest.json", out, start))
    _require(inputs["status"] == "completed" and inputs["gt_annotation_reads"] == 0 and inputs["old_manifest_input"] is False, "Fresh feature receipt invalid")
    _require(len(inputs["frames"]) == 1, "Expected one fresh frame")
    entry = inputs["frames"][0]
    _require(Path(entry["raw"]).resolve() == raw and entry["raw_sha256"] == start["pins"][str(raw)], "Fresh features belong to another raw image")
    _require(Path(entry["source_original"]).resolve() == base and entry["source_original_sha256"] == _sha(base), "Fresh features belong to another baseline")
    for path_key, hash_key in (("node_csv", "node_sha256"), ("edge_csv", "edge_sha256"), ("source_candidate_csv", "source_candidate_csv_sha256")):
        path = _artifact(entry[path_key], out, start)
        _require(_sha(path) == entry[hash_key], f"Fresh {path_key} checksum mismatch")
    return entry


def _verify_worker_reads(worker, entry, raw, base, work, binding):
    """Check the worker's Python audit report, not an OS-level IO trace.

    Older reports without this field cannot attest an applied ML run. They
    remain unverified rather than inferring that the correct inputs were read.
    """
    reported = worker.get("python_read_paths")
    _require(isinstance(reported, list) and all(isinstance(p, str) and Path(p).is_absolute() for p in reported),
             "Worker lacks a valid Python read-path report; input use cannot be verified")
    reads = {Path(p).resolve() for p in reported}
    components = binding["components"]
    required = {raw, base, *(Path(entry[k]).resolve() for k in ("node_csv", "edge_csv", "source_candidate_csv")),
                Path(components["checkpoint"]["path"]), Path(components["normalizer"]["path"])}
    missing = sorted(str(p) for p in required - reads)
    _require(not missing, "Worker did not report reading this run's required inputs: " + ", ".join(missing))
    package = _json(Path(components["package_manifest"]["path"]))
    allowed = {raw, *(Path(value["path"]) for value in components.values()),
               *_package_sources(package, Path(components["runtime"]["path"]))}
    unexpected = sorted(str(p) for p in reads if p not in allowed and not p.is_relative_to(work))
    _require(not unexpected, "Worker reported reading inputs outside this run and model binding: " + ", ".join(unexpected))
    return len(reads)


def _verify_run(start, result, csv_path, output):
    out, raw = Path(start["output_dir"]), Path(start["raw"])
    _require(start["preflight_verified"], "Preflight binding was not verified")
    for path, digest in start["pins"].items():
        _require(_sha(Path(path)) == digest, f"Input or runtime changed since start: {path}")
    csv_path = _artifact(csv_path, out, start)
    result.update(output_csv=str(csv_path), output_csv_sha256=_sha(csv_path), final_count=len(_rows(csv_path)))
    selectors = SELECTOR.findall(output)
    if selectors:
        result["selected_profile"], result["selection_ambiguous"], result["selection_reason"] = selectors[-1]
    requests = list(out.glob("neural_controller/run_*/native_request.json"))
    _require(len(requests) <= 1, "Multiple neural runs cannot be attributed to this single frame")
    if not requests:
        if "neural controller failed" in output:
            result.update(status="failure", reason="Native controller failed; brightness baseline preserved")
        elif "[CellLumen Neural] bypass=" in output:
            reason = re.findall(r"\[CellLumen Neural\] bypass=(\S+)", output)[-1]
            result.update(status="bypassed", reason=reason, evidence_valid=True)
        elif not start["enabled_profiles"] or (selectors and selectors[-1][1] == "0" and selectors[-1][0] in start.get("profile_names", []) and selectors[-1][0] not in start["enabled_profiles"]):
            result.update(status="disabled", reason="Selected configuration disables the neural controller", evidence_valid=True)
        else:
            result.update(status="unverified", reason="No native ML receipt. Binary capability or route cannot be confirmed")
        return
    request_path = _artifact(requests[0], out, start)
    work = request_path.parent
    request = _json(request_path)
    _require(request["schema"] == "cell_lumen_native_request_v1", "Unknown native request schema")
    _require(Path(request["raw"]).resolve() == raw, "Native request belongs to another raw image")
    _require(request["selection_fresh"] in (True, "true"), "Profile selection was not fresh")
    active = request["active_profile"]
    binding = start["controllers"].get(active) or (start["controllers"].get("__root__") if not start["default_profile"] else None)
    _require(binding is not None, "Native request uses an unexpected enabled profile")
    for key, expected in binding["components"].items():
        # The C++ producer records runtime_sha256, but no runtime_path. The
        # path is already captured from YAML and pinned before launching.
        path_matches = key == "runtime" or Path(request[key + "_path"]).resolve() == Path(expected["path"])
        _require(path_matches and request[key + "_sha256"] == expected["sha256"], f"Native {key} differs from launch binding")
    result.update(active_profile=active, selected_profile=request.get("selected_profile"),
                  selection_reason=request.get("selection_reason"), soft_winning_profile=request.get("soft_winning_profile"),
                  domain_probe=request.get("domain_probe"), domain_probe_policy=request.get("domain_probe_policy", binding["domain_probe_policy"]),
                  checkpoint_sha256=binding["components"]["checkpoint"]["sha256"], checkpoint_path=binding["components"]["checkpoint"]["path"],
                  epoch=binding["epoch"], evidence_dir=str(work))
    base = _artifact(work / "baseline.csv", out, start)
    _require(Path(request["baseline"]).resolve() == base, "Unexpected baseline path")
    count = len(_rows(base))
    _require(int(request["baseline_count"]) == count, "Baseline row count differs")
    result["baseline_count"] = count
    bridge = _json(_artifact(work / "bridge_status.json", out, start))
    if bridge["status"] == "failed_baseline_preserved":
        result.update(status="failure", reason=bridge.get("reason", "Native bridge failed"), evidence_valid=True)
        return
    response = _json(_artifact(work / "response.json", out, start))
    legacy = binding["response_schema"] == 1
    domain = _json(_artifact(work / ("training_domain_decision.json" if legacy else "domain_decision.json"), out, start))
    result["domain_reason"] = domain.get("reason")
    result["outside_features"] = domain.get("outside_features", [])
    entry = _fresh_inputs(work, raw, base, start)
    if bridge["status"] == "abstained_baseline_preserved":
        _require(response["status"] == "abstained" and response["model_forward_calls"] == 0 and domain["controller_allowed"] is False, "Conflicting abstention evidence")
        _require(not (work / "corrected.csv").exists(), "Abstention has model output artifacts")
        if legacy:
            worker = _json(_artifact(work / "worker_report.json", out, start))
            _require(worker["status"] == "abstained" and worker["model_forward_calls"] == 0
                     and worker["training_domain_decision"] == domain == response["training_domain_decision"]
                     and worker["gt_reads"] == 0 and worker["unexpected_read_denials"] == []
                     and worker["fresh_features"] is True, "Conflicting legacy abstention evidence")
        else:
            _require(not (work / "worker_report.json").exists(), "Abstention has model output artifacts")
        _require(_sha(csv_path) == _sha(base), "Abstained output differs from preserved baseline")
        result.update(status="domainabstained", reason=response["reason"], model_forward_calls=0, evidence_valid=True)
        return
    _require(bridge["status"] == "applied" and response["status"] == "completed"
             and response["schema"] == binding["response_schema"], "Bridge did not apply the completed ML output")
    _require(domain["controller_allowed"] is True, "Applied model without a passing domain check")
    worker = _json(_artifact(work / "worker_report.json", out, start))
    _require(worker["status"] == "completed" and worker["model_forward_calls"] == 1
             and (response.get("fresh_features") if legacy else worker.get("fresh_features")) is True
             and worker["gt_reads"] == 0 and worker["unexpected_read_denials"] == [], "Worker evidence is incomplete or inconsistent")
    if legacy:
        _require(worker["training_domain_decision"] == domain == response["training_domain_decision"]
                 and response["model_forward_calls"] == 1 and response["GT_reads"] == 0
                 and response["unexpected_read_denials"] == [], "Conflicting legacy model evidence")
    result["worker_python_read_path_count"] = _verify_worker_reads(worker, entry, raw, base, work, binding)
    result["worker_python_reads_verified"] = True
    checkpoint = result["checkpoint_sha256"]
    _require(worker["checkpoint_sha256"] == response["model_checkpoint_sha256"] == checkpoint, "Executed checkpoint differs from requested checkpoint")
    corrected = _artifact(work / "corrected.csv", out, start)
    _require(Path(response["output_csv"]).resolve() == corrected, "Response output path differs")
    _require(_sha(corrected) == response["output_csv_sha256"] == _sha(csv_path), "Imported CSV differs from the applied ML output")
    groups = response["rows"]
    _require(len(groups) == result["final_count"] == int(bridge["final_count"]), "Applied row count differs")
    _require(response["baseline_count"] == count == int(bridge["baseline_count"]), "Applied baseline count differs")
    originals = [i for group in groups for i in group["original_rows"]]
    rejected = [] if legacy else [r["original_row"] for r in response["rejected_originals"]]
    _require(sorted(originals + rejected) == list(range(1, count + 1)), "Original detections are not partitioned exactly once")
    result.update(status="applied", ml_used=True, evidence_valid=True, model_forward_calls=1,
                  fresh_features=True, gt_reads_reported=0, newly_selected_groups=sum(not g["original_rows"] for g in groups),
                  merged_groups=sum(len(g["original_rows"]) > 1 for g in groups),
                  merged_original_rows=sum(max(0, len(g["original_rows"]) - 1) for g in groups),
                  rejected_original_rows=len(rejected), reason="Native bridge applied this run's verified ML output")
    result["candidate_stats"] = worker.get("groups", {})


def finish_auto_detection_receipt(start: dict, output_csv: Path | None,
                                  process_output: str = "", exit_code: int | None = 0,
                                  *, write: bool = True) -> dict:
    """Classify current run. Inconsistent/missing evidence never reports ML used."""
    result = {key: start.get(key) for key in ("schema", "run_id", "started_ns", "binary", "config", "resolved_config", "raw", "output_dir", "pins", "model_bindings", "model_role", "ml_requested")}
    result.update(status="unverified", ml_used=False, evidence_valid=False, errors=list(start.get("errors", [])), finished_ns=time.time_ns())
    try:
        out = Path(start["output_dir"])
        if write:
            _require(_json(out / START_FILE) == start, "Launch receipt changed or belongs to another run")
        if exit_code is None:
            result.update(status="inprogress", reason="Native process is still running")
        elif exit_code != 0:
            result.update(status="failure", reason=f"Native process exited with code {exit_code}")
        elif output_csv is None:
            result.update(status="failure", reason="Native process did not provide its output CSV")
        else:
            _verify_run(start, result, Path(output_csv), process_output)
            if result.get("evidence_valid"):
                from .detection_csv import native_output_z_scale
                try:
                    result["output_z_scale"] = native_output_z_scale(Path(output_csv), result, process_output)
                except (ValueError, OSError, KeyError, TypeError):
                    # Older backends do not always report the physical axes' units.
                    # Their execution receipt stays valid without claiming a scale.
                    pass
    except (OSError, ValueError, KeyError, TypeError) as exc:
        result.update(status="unverified", ml_used=False, evidence_valid=False, reason=str(exc))
        result["errors"].append(str(exc))
    result["summary"], result["details"] = format_auto_detection_receipt(result)
    if write:
        _write(Path(start["output_dir"]) / FINISH_FILE, result)
    return result


def format_auto_detection_receipt(receipt: dict) -> tuple[str, str]:
    status = receipt.get("status", "unverified")
    labels = {"applied": "ML applied", "domainabstained": "ML skipped: outside supported image range or invalid domain evidence",
              "bypassed": "ML bypassed by runtime route", "disabled": "ML disabled for this profile",
              "failure": "ML or backend failed", "unverified": "ML execution unverified", "inprogress": "ML execution pending"}
    summary = labels.get(status, "ML execution unverified")
    if status == "inprogress" and receipt.get("ml_requested") is False:
        summary = "Brightness detection pending · ML disabled in this configuration"
    if status == "applied":
        summary += f" · epoch {receipt.get('epoch')} · {receipt.get('baseline_count')} → {receipt.get('final_count')} cells"
    lines = [summary]
    for model in receipt.get("model_bindings") or []:
        lines.append(f"Requested model (configuration only): epoch {model['epoch']}; profiles {', '.join(model['profiles'])}")
        lines.append(f"Requested checkpoint: {model['checkpoint_path']}")
        lines.append(f"Requested checkpoint SHA256: {model['checkpoint_sha256']}")
    fields = ("reason", "raw", "binary", "config", "resolved_config", "output_csv", "active_profile", "selected_profile", "selection_reason",
              "soft_winning_profile", "domain_probe", "domain_probe_policy", "domain_reason", "outside_features",
              "checkpoint_path", "checkpoint_sha256", "epoch", "model_forward_calls", "fresh_features",
              "worker_python_reads_verified", "worker_python_read_path_count",
              "baseline_count", "final_count", "newly_selected_groups", "merged_groups", "merged_original_rows",
              "rejected_original_rows", "candidate_stats", "model_role", "evidence_dir")
    for key in fields:
        if key in receipt and receipt[key] is not None:
            lines.append(f"{key.replace('_', ' ')}: {receipt[key]}")
    for key in ("raw", "binary", "config", "resolved_config"):
        path = receipt.get(key)
        digest = receipt.get("pins", {}).get(path)
        if digest:
            lines.append(f"{key} SHA256: {digest}")
    for error in receipt.get("errors", []):
        lines.append(f"Verification issue: {error}")
    lines.append("Range inclusion is not an accuracy guarantee. Counts describe algorithm changes, not GT accuracy.")
    return summary, "\n".join(lines)
