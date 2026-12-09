#!/usr/bin/env python3
"""Posthoc center and lineage evaluation for a sealed Hayes replay run.

No image or inference module is imported. GT is opened only after predictions
have been parsed and hashed. This records provenance; it is not a sandbox proof
that the separate inference process never accessed GT. These are explicit graph
edge metrics, not the official Cell Tracking Challenge DET or TRA scores.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.transform import Rotation
from tiff_sequence_inputs import frame_number


MODES = ("gt_ellipsoid", "fixed18", "neighbor")


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def endpoint(frame, identity):
    return int(frame), str(identity)


def point_dict(key):
    return {"frame": key[0], "cell_id": key[1]}


def edge_dict(edge):
    return {"from": point_dict(edge[0]), "to": point_dict(edge[1]), "kind": edge[2]}


def finite_array(value, shape, label):
    result = np.asarray(value, dtype=float)
    if result.shape != shape or not np.all(np.isfinite(result)):
        raise ValueError(f"Invalid {label}: expected finite array {shape}")
    return result


def shape_matrix(value, label):
    matrix = finite_array(value, (3, 3), label)
    if not np.allclose(matrix, matrix.T) or np.linalg.eigvalsh(matrix).min() <= 0:
        raise ValueError(f"Invalid {label}: shape matrix must be symmetric positive definite")
    return matrix


def read_predictions(path):
    payload = json.loads(Path(path).read_text())
    coordinate = payload.get("coordinate_system", {})
    if coordinate.get("order") != "xyz" or coordinate.get("units") != "raw_voxel":
        raise ValueError("Predictions must declare raw_voxel XYZ coordinates")
    rows = {}
    frames = []
    for frame in payload["frames"]:
        number = int(frame["frame"])
        if number in frames:
            raise ValueError(f"Duplicate prediction frame {number}")
        frames.append(number)
        for cell in frame["cells"]:
            key = endpoint(number, cell["cell_id"])
            if not key[1] or key in rows:
                raise ValueError(f"Duplicate or empty prediction identity: {key}")
            rows[key] = dict(
                center=finite_array(cell["center_xyz"], (3,), f"prediction center {key}"),
                tensor=shape_matrix(cell["shape_matrix"], f"prediction shape {key}"),
                parent_id=cell.get("parent_id"),
            )
    frames.sort()
    if not frames or frames != list(range(frames[0], frames[-1] + 1)):
        raise ValueError("Evaluation requires a nonempty consecutive frame sequence")
    edges = set()
    outgoing, incoming = defaultdict(list), defaultdict(list)
    for record in payload["edges"]:
        source = endpoint(record["from_frame"], record["from_cell_id"])
        target = endpoint(record["to_frame"], record["to_cell_id"])
        kind = record["kind"]
        item = source, target, kind
        if source not in rows or target not in rows or target[0] != source[0] + 1:
            raise ValueError(f"Invalid or nonadjacent prediction edge {item}")
        if kind not in {"continuation", "division"} or item in edges:
            raise ValueError(f"Invalid kind or duplicate prediction edge {item}")
        if kind == "continuation" and source[1] != target[1]:
            raise ValueError(f"Continuation changed identity: {item}")
        if kind == "division" and rows[target]["parent_id"] != source[1]:
            raise ValueError(f"Division disagrees with daughter parent_id: {item}")
        edges.add(item)
        outgoing[source].append(item)
        incoming[target].append(item)
    if any(len(value) > 1 for value in incoming.values()):
        raise ValueError("A prediction has more than one parent")
    for key, values in outgoing.items():
        if len(values) > 2 or (len(values) == 2 and any(e[2] != "division" for e in values)):
            raise ValueError(f"Invalid branching at {key}")
    # Stable IDs present on consecutive frames must not silently omit an edge.
    for key in rows:
        previous = endpoint(key[0] - 1, key[1])
        if previous in rows and (previous, key, "continuation") not in edges:
            raise ValueError(f"Missing continuation edge for stable identity {key}")
        parent = rows[key]["parent_id"]
        if previous not in rows and parent:
            parent_key = endpoint(key[0] - 1, parent)
            if parent_key in rows and (parent_key, key, "division") not in edges:
                raise ValueError(f"Missing division edge for daughter {key}")
    return payload, frames, rows, edges


def read_gt(path, frames):
    rows = {}
    excluded_trash = []
    with Path(path).open(newline="", encoding="utf-8-sig") as stream:
        source_rows = list(csv.DictReader(stream))
    for number, record in enumerate(source_rows, start=2):
        frame = frame_number(record.get("file") or "")
        if frame is None:
            raise ValueError(f"Cannot extract GT frame from row {number}")
        if frame not in frames:
            continue
        identity = record.get("nodeId") or record.get("name")
        key = endpoint(frame, identity or "")
        if key in rows or not identity:
            raise ValueError(f"Duplicate or empty GT identity {key}")
        if record.get("isTrash", "0").lower() in {"true", "yes", "1"}:
            excluded_trash.append({"row_1based": number, **point_dict(key)})
            continue
        # Saved Studio angles rotate in its saved display calibration. Convert
        # the complete tensor to raw TIFF coordinates, not only the c radius.
        if record.get("annotationZScale"):
            zscale = float(record["annotationZScale"])
        else:
            from pipeline_voxel_calibration import csv_geometry_metric
            sx, sy, sz = csv_geometry_metric(record)
            zscale = sz / ((sx + sy) / 2)
        if not np.isfinite(zscale) or zscale <= 0:
            raise ValueError(f"Invalid saved geometry scale in GT row {number}")
        z = float(record["displayZ"]) if record.get("displayZ") else float(record["z"]) / zscale
        c = float(record["displayCRadius"]) * zscale if record.get("displayCRadius") else float(record["cRadius"])
        radii = np.array([float(record["aRadius"]), float(record["bRadius"]), c])
        if np.any(radii <= 0):
            raise ValueError(f"Nonpositive GT radius in row {number}")
        rotation = Rotation.from_euler("xyz", [float(record.get(f"theta_{axis}") or 0) for axis in "xyz"]).as_matrix()
        inv_scale = np.diag([1., 1., 1. / zscale])
        tensor = inv_scale @ rotation @ np.diag(radii ** 2) @ rotation.T @ inv_scale
        rows[key] = dict(
            center=np.array([float(record["x"]), float(record["y"]), z]),
            tensor=shape_matrix(tensor, f"GT row {number}"),
            unknown="unknown" in record.get("objectCategory", "").lower(),
            parent_id=record.get("parentId") or None,
            row_1based=number,
        )
    if set(frames) != {key[0] for key in rows}:
        raise ValueError("GT lacks one or more evaluated prediction frames")
    return rows, excluded_trash


def gt_graph(rows):
    """Persistent nodeId means one track; parentId is a birth link, not per row."""
    by_id = defaultdict(list)
    for key, row in rows.items():
        by_id[key[1]].append(key)
    edges, issues = set(), []
    for identity, keys in by_id.items():
        keys.sort()
        parents = {rows[key]["parent_id"] for key in keys}
        if len(parents) != 1:
            raise ValueError(f"GT parent changes within identity {identity}")
        for left, right in zip(keys, keys[1:]):
            if right[0] == left[0] + 1:
                edges.add((left, right, "continuation"))
            else:
                issues.append({"kind": "identity_gap", "from": point_dict(left), "to": point_dict(right)})
        parent = next(iter(parents))
        if parent:
            source = endpoint(keys[0][0] - 1, parent)
            if source in rows:
                edges.add((source, keys[0], "division"))
            else:
                issues.append({"kind": "missing_parent_observation", "daughter": point_dict(keys[0]), "parent_id": parent})
    return edges, issues


def gt_identity_scope(rows, edges, frames):
    outgoing = {edge[0] for edge in edges}
    incoming = {edge[1] for edge in edges}
    return dict(
        unlinked_observations_after_first_frame=[point_dict(key) for key in sorted(rows) if key[0] > frames[0] and key not in incoming],
        unlinked_observations_before_last_frame=[point_dict(key) for key in sorted(rows) if key[0] < frames[-1] and key not in outgoing],
        interpretation="Unlinked rows may be genuine entry or exit, renaming, or missing annotation links. No missing link is inferred from geometric proximity.",
    )


def match_frame(predictions, gt, mode, zscale=4., *, spacing_xyz=None):
    pkeys, gkeys = sorted(predictions), sorted(key for key, row in gt.items() if not row["unknown"])
    unknown = [(key, row) for key, row in gt.items() if row["unknown"]]
    scale = np.diag(spacing_xyz if spacing_xyz is not None else [1., 1., zscale])
    pc = np.asarray([predictions[key]["center"] @ scale for key in pkeys]).reshape(-1, 3)
    gc = np.asarray([gt[key]["center"] @ scale for key in gkeys]).reshape(-1, 3)
    distance = np.linalg.norm(pc[:, None, :] - gc[None, :, :], axis=2)
    rho = np.zeros_like(distance)
    for j, key in enumerate(gkeys):
        delta = pc - gc[j]
        rho[:, j] = np.sqrt(np.maximum(0., np.einsum("ni,ij,nj->n", delta, np.linalg.inv(scale @ gt[key]["tensor"] @ scale), delta)))
    nn = np.linalg.norm(gc[:, None, :] - gc[None, :, :], axis=2)
    np.fill_diagonal(nn, np.inf)
    gates = np.minimum(18., .45 * nn.min(axis=1)) if len(gkeys) else np.empty(0)
    valid = {"gt_ellipsoid": rho <= 1. + 1e-7, "fixed18": distance <= 18., "neighbor": distance <= gates[None, :]}[mode]
    # A bounded normalized distance tie breaker makes one invalid edge cost
    # more than any possible change among all valid edges: maximum cardinality.
    cost = np.where(valid, distance / max(1., float(distance.max(initial=0.))), min(len(pkeys), len(gkeys)) + 1.)
    pi, gi = linear_sum_assignment(cost)
    pairs, mapping = [], {}
    for i, j in zip(pi, gi):
        if not valid[i, j]:
            continue
        pk, gk = pkeys[i], gkeys[j]
        mapping[pk] = gk
        volume_ratio = float(np.sqrt(np.linalg.det(predictions[pk]["tensor"]) / np.linalg.det(gt[gk]["tensor"])))
        pairs.append(dict(prediction=point_dict(pk), gt=point_dict(gk), gt_row_1based=gt[gk]["row_1based"], center_distance=float(distance[i, j]), ellipsoid_rho=float(rho[i, j]), neighbor_gate=float(gates[j]), ellipsoid_volume_ratio=volume_ratio))
    ignored, extra = [], []
    for key in pkeys:
        if key in mapping:
            continue
        center = predictions[key]["center"]
        in_unknown = any((center - row["center"]) @ np.linalg.inv(row["tensor"]) @ (center - row["center"]) <= 1. + 1e-7 for _, row in unknown)
        (ignored if in_unknown else extra).append(key)
    missing = [key for key in gkeys if key not in mapping.values()]
    summary = dict(known_gt=len(gkeys), unknown_gt_excluded=len(unknown), predictions=len(pkeys), matched=len(pairs), missing=len(missing), extra=len(extra), ignored_prediction_count=len(ignored))
    return dict(**summary, pairs=pairs, missing_gt=[point_dict(key) for key in missing], extra_predictions=[point_dict(key) for key in extra], ignored_predictions=[point_dict(key) for key in ignored]), mapping, set(ignored)


def scores(tp, fp, fn):
    return dict(tp=tp, fp=fp, fn=fn, precision=tp / (tp + fp) if tp + fp else None, recall=tp / (tp + fn) if tp + fn else None, f1=2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None)


def division_events(edges):
    grouped = defaultdict(set)
    for source, target, kind in edges:
        if kind == "division":
            grouped[source].add(target)
    return {(source, tuple(sorted(targets))) for source, targets in grouped.items() if len(targets) == 2}


def evaluate_graph(pred_edges, gt_edges, gt_rows, mapping, ignored):
    known_edges = {edge for edge in gt_edges if not gt_rows[edge[0]]["unknown"] and not gt_rows[edge[1]]["unknown"]}
    outgoing, incoming = defaultdict(set), defaultdict(set)
    # Include edges to Unknown when recognizing whether identity information
    # exists. Those precise edges remain unscored; unrelated edges can be wrong.
    for edge in gt_edges:
        outgoing[edge[0]].add(edge)
        incoming[edge[1]].add(edge)
    matched, false, unscorable, ignored_edges = set(), [], [], []
    states = {}
    for edge in sorted(pred_edges):
        source, target, kind = edge
        mapped = mapping.get(source), mapping.get(target), kind
        if source in ignored or target in ignored:
            state = "unknown_endpoint"
            ignored_edges.append(edge_dict(edge))
        elif mapped[0] is None or mapped[1] is None:
            state = "false_unmatched_endpoint"
            false.append(dict(**edge_dict(edge), reason=state))
        elif mapped in known_edges:
            state = "correct"
            matched.add(mapped)
        elif not outgoing[mapped[0]] and not incoming[mapped[1]]:
            state = "unresolved_gt_identity_gap"
            unscorable.append(dict(**edge_dict(edge), mapped_from=point_dict(mapped[0]), mapped_to=point_dict(mapped[1]), reason=state))
        else:
            state = "false_identity_or_event_kind"
            false.append(dict(**edge_dict(edge), mapped_from=point_dict(mapped[0]), mapped_to=point_dict(mapped[1]), reason=state))
        states[edge] = state
    by_kind = {}
    missing = known_edges - matched
    for kind in ("continuation", "division"):
        by_kind[kind] = scores(sum(e[2] == kind for e in matched), sum(e["kind"] == kind for e in false), sum(e[2] == kind for e in missing))
    gevents = division_events(known_edges)
    pevents = division_events(pred_edges)
    matched_events, false_events, unscorable_events = set(), [], []
    for source, targets in sorted(pevents):
        mapped_source = mapping.get(source)
        mapped_targets = [mapping.get(t) for t in targets]
        mapped_event = (mapped_source, tuple(sorted(mapped_targets))) if mapped_source is not None and all(t is not None for t in mapped_targets) else None
        data = dict(parent=point_dict(source), daughters=[point_dict(t) for t in targets])
        if mapped_event in gevents:
            matched_events.add(mapped_event)
        elif any(states[(source, target, "division")] in {"unknown_endpoint", "unresolved_gt_identity_gap"} for target in targets) and not any(states[(source, target, "division")].startswith("false") for target in targets):
            unscorable_events.append(data)
        else:
            false_events.append(data)
    return dict(
        all_edges=scores(len(matched), len(false), len(missing)), by_kind=by_kind,
        gt_annotated_edges=len(known_edges), gt_edges_excluded_unknown=len(gt_edges) - len(known_edges),
        predicted_edges=len(pred_edges), ignored_edges=ignored_edges, unscorable_edges=unscorable,
        false_edges=false, missing_edges=[edge_dict(e) for e in sorted(missing)],
        divisions=dict(**scores(len(matched_events), len(false_events), len(gevents - matched_events)),
            gt_complete_binary_events=len(gevents), predicted_complete_binary_events=len(pevents),
            predicted_incomplete_division_parents=len({source for source, _, kind in pred_edges if kind == "division"}) - len(pevents),
            false_events=false_events, unscorable_events=unscorable_events,
            missed_events=[dict(parent=point_dict(source), daughters=[point_dict(t) for t in targets]) for source, targets in sorted(gevents - matched_events)]),
    )


def evaluate(predictions, gt, frames, pred_edges, gt_edges, *, spacing_xyz=None):
    results = {}
    for mode in MODES:
        frame_results, mapping, ignored = [], {}, set()
        for frame in frames:
            result, one_map, one_ignored = match_frame({k: v for k, v in predictions.items() if k[0] == frame}, {k: v for k, v in gt.items() if k[0] == frame}, mode, spacing_xyz=spacing_xyz)
            frame_results.append(dict(frame=frame, **result))
            mapping.update(one_map)
            ignored.update(one_ignored)
        totals = {key: sum(row[key] for row in frame_results) for key in ("known_gt", "unknown_gt_excluded", "predictions", "matched", "missing", "extra", "ignored_prediction_count")}
        ratios = [p["ellipsoid_volume_ratio"] for row in frame_results for p in row["pairs"]]
        totals["median_matched_ellipsoid_volume_ratio"] = float(np.median(ratios)) if ratios else None
        results[mode] = dict(totals=totals, frames=frame_results, lineage=evaluate_graph(pred_edges, gt_edges, gt, mapping, ignored))
    return results


def evaluate_brightness(manifest_path, lineage_hash, gt, frames):
    """Score the exact native detections captured before Hayes in this run."""
    manifest_path = Path(manifest_path)
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("status") != "complete" or manifest.get("lineage_sha256") != lineage_hash:
        raise ValueError("Brightness baseline manifest is not the completed evaluated run")
    records = {}
    inputs = []
    for record in manifest["frames"]:
        frame = int(record["frame"])
        path = manifest_path.parent / record["detections_path"]
        if sha256(path) != record["detection_sha256"]:
            raise ValueError(f"Brightness capture hash mismatch: {path}")
        value = json.loads(path.read_text())
        if int(value["frame"]) != frame:
            raise ValueError("Brightness capture frame mismatch")
        records[frame] = {
            endpoint(frame, cell["cell_id"]): dict(center=finite_array(cell["center_xyz"], (3,), "native center"), tensor=shape_matrix(cell["shape_matrix"], "native tensor"))
            for cell in value["cells"]
        }
        if len(records[frame]) != len(value["cells"]):
            raise ValueError("Duplicate native candidate identities")
        inputs.append(dict(frame=frame, path=str(path.resolve()), sha256=record["detection_sha256"]))
    if sorted(records) != frames:
        raise ValueError("Brightness and lineage frame scopes differ")
    results = {}
    for mode in MODES:
        per_frame = []
        for frame in frames:
            result, _, _ = match_frame(records[frame], {k: v for k, v in gt.items() if k[0] == frame}, mode)
            per_frame.append(dict(frame=frame, **result))
        totals = {key: sum(f[key] for f in per_frame) for key in ("known_gt", "predictions", "matched", "missing", "extra", "ignored_prediction_count")}
        results[mode] = dict(totals=totals, frames=per_frame)
    return dict(protocol="Exact native brightness captures that seeded this same run, before Hayes. Posthoc center metrics only; no baseline lineage is inferred.", manifest_path=str(manifest_path.resolve()), manifest_sha256=sha256(manifest_path), inputs=inputs, results=results)


def write_summary(report, path):
    lines = ["# Hayes demo evaluation", "", "This report evaluates the completed predictions against manual GT after inference. It is not the official CTC TRA metric, and a center inside a GT ellipsoid does not establish accurate 3D shape.", "", f"Frames: {report['frames'][0]} through {report['frames'][-1]}. Prediction SHA256: `{report['prediction_sha256']}`.", "", "| Criterion | Matched | Missing | Extra | Edge TP | Edge FP | Edge FN | Division TP | Division FP | Division FN |", "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for mode in MODES:
        entry = report["results"][mode]
        t, e, d = entry["totals"], entry["lineage"]["all_edges"], entry["lineage"]["divisions"]
        lines.append(f"| {mode} | {t['matched']} | {t['missing']} | {t['extra']} | {e['tp']} | {e['fp']} | {e['fn']} | {d['tp']} | {d['fp']} | {d['fn']} |")
    if "brightness_baseline" in report:
        lines += ["", "## Native brightness comparison", "", "These are the exact image-only native detections consumed by this run, using identical GT and matching. There is no baseline lineage claim.", "", "| Criterion | Brightness missing | Brightness extra | Hayes missing | Hayes extra |", "| --- | ---: | ---: | ---: | ---: |"]
        for mode in MODES:
            baseline = report["brightness_baseline"]["results"][mode]["totals"]
            final = report["results"][mode]["totals"]
            lines.append(f"| {mode} | {baseline['missing']} | {baseline['extra']} | {final['missing']} | {final['extra']} |")
    lines += ["", "Distances use `(x,y,4*z_raw)` in XY pixel units, not micrometers. Fixed distance gate is 18. Neighbor gate is `min(18,0.45*nearest known GT center distance)`. Matching first maximizes one-to-one match count, then minimizes total center distance. Unknown GT rows are excluded per observation; only otherwise unmatched predictions inside those Unknown ellipsoids are ignored.", "", "Lineage uses explicit persistent GT nodeId for continuation and birth parentId for division. A correct division event requires the mother and both daughters, at the exact annotated adjacent frames, and the correct event kind. Missing detection endpoints remain missed GT edges and missed divisions. Predicted edges with unmatched endpoints count as false unless that endpoint is explicitly ignored as Unknown.", "", "The GT contains unresolved identity gaps: a predicted connection between a GT source with no annotated successor and a GT target with no annotated predecessor cannot be verified. These links are reported separately and excluded from precision; they are not automatically treated as correct. An edge conflicting with an explicitly annotated successor or predecessor is false. Row-level Unknown labels are not propagated along tracks.", "", "| Criterion | Unscorable identity links | Ignored Unknown links | Unscorable binary events |", "| --- | ---: | ---: | ---: |"]
    for mode in MODES:
        value = report["results"][mode]["lineage"]
        lines.append(f"| {mode} | {len(value['unscorable_edges'])} | {len(value['ignored_edges'])} | {len(value['divisions']['unscorable_events'])} |")
    lines += ["", "## Scope", "", report["scope"], "", "## Evidence", "", f"- Prediction: `{report['prediction_path']}`", f"- GT: `{report['gt_path']}`", f"- GT SHA256: `{report['gt_sha256']}`", f"- Evaluation code SHA256: `{report['code_sha256']}`", "- Per-frame pairs, unmatched objects, missed edges, false edges and binary events are in `evaluation.json`.", ""]
    Path(path).write_text("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lineage", type=Path, required=True)
    parser.add_argument("--gt", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expected-prediction-sha256")
    parser.add_argument("--native-manifest", type=Path, help="Completed run manifest for scoring its exact native brightness baseline")
    parser.add_argument("--scope", default="Development sequence. Prior fitted residual comparisons used this GT, and stable G2 training included its biological image content. No claim of held-out method selection or generalization. The new run's own detector/model usage must be checked in its run manifest.")
    args = parser.parse_args()
    before = sha256(args.lineage)
    if args.expected_prediction_sha256 and args.expected_prediction_sha256 != before:
        raise ValueError("Prediction differs from the supplied sealed hash")
    payload, frames, predictions, pred_edges = read_predictions(args.lineage)
    parsed_at = datetime.now(timezone.utc).isoformat()
    gt_before = sha256(args.gt)
    gt, trash = read_gt(args.gt, frames)
    gt_edges, issues = gt_graph(gt)
    result = evaluate(predictions, gt, frames, pred_edges, gt_edges)
    if before != sha256(args.lineage) or gt_before != sha256(args.gt):
        raise RuntimeError("Prediction or GT changed during evaluation")
    report = dict(schema="hayes_demo_evaluation_v1", prediction_path=str(args.lineage.resolve()), prediction_sha256=before,
        prediction_parsed_before_gt_at=parsed_at, gt_path=str(args.gt.resolve()), gt_sha256=gt_before,
        code_sha256=sha256(__file__), frames=frames, prediction_coordinate_system=payload.get("coordinate_system"),
        evaluation_coordinate_system="x,y,4*z_raw; XY pixel units", excluded_trash=trash, gt_graph_issues=issues,
        gt_identity_scope=gt_identity_scope(gt, gt_edges, frames),
        results=result, scope=args.scope, official_ctc_metric=False, inference_unchanged=True)
    if args.native_manifest:
        report["brightness_baseline"] = evaluate_brightness(args.native_manifest, before, gt, frames)
        if before != sha256(args.lineage) or gt_before != sha256(args.gt):
            raise RuntimeError("Prediction or GT changed during baseline evaluation")
    args.output.mkdir(parents=True, exist_ok=True)
    destination = args.output / "evaluation.json"
    destination.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    write_summary(report, args.output / "EVALUATION.md")
    print(json.dumps({mode: {"centers": value["totals"], "edges": value["lineage"]["all_edges"], "division_events": {key: value["lineage"]["divisions"][key] for key in ("tp", "fp", "fn")}} for mode, value in result.items()}, indent=2))


if __name__ == "__main__":
    main()
