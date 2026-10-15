#!/usr/bin/env python3
"""Build the Pos1 diagnostic report from frozen replay and posthoc evaluation.

This script cannot modify predictions or optimize parameters. It is specific to
the requested Pos1 f1 through f15 demonstration and its recorded failure cases.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

import numpy as np

from evaluate_hayes_demo import read_gt, sha256


def extract_evidence(run, evaluation):
    manifest = json.loads((run / "manifest.json").read_text())
    seal = json.loads((run / "prediction_seal.json").read_text())
    if manifest["status"] != "complete":
        raise ValueError("Report requires a completed run")
    for filename, key in (("manifest.json", "manifest_sha256"), ("events.jsonl", "events_sha256"), ("lineage.json", "lineage_sha256")):
        if sha256(run / filename) != seal[key]:
            raise ValueError(f"Sealed file changed: {filename}")
    if evaluation["prediction_sha256"] != seal["lineage_sha256"]:
        raise ValueError("Evaluation and replay refer to different predictions")
    lineage = json.loads((run / "lineage.json").read_text())
    frames = {frame["frame"]: frame["cells"] for frame in lineage["frames"]}
    fixed = evaluation["results"]["fixed18"]
    # The prose below diagnoses this particular frozen experiment. Do not
    # silently reuse its numeric claims for a future model or a tuned run.
    if (fixed["totals"]["known_gt"], fixed["totals"]["missing"], fixed["totals"]["extra"]) != (172, 1, 13):
        raise ValueError("This diagnostic report requires the recorded Pos1 f1 to f15 result")
    mapping = {(f["frame"], p["prediction"]["cell_id"]): p["gt"]["cell_id"] for f in fixed["frames"] for p in f["pairs"]}
    false_events = fixed["lineage"]["divisions"]["false_events"]
    selected_cases = {(4, "cell_00002"), (12, "cell_00007")}
    selected_cases.update((event["parent"]["frame"] + 1, event["parent"]["cell_id"]) for event in false_events)
    decision_costs = defaultdict(list)
    with (run / "events.jsonl").open() as stream:
        for line in stream:
            event = json.loads(line)
            key = (event["frame"], event["cell_id"])
            if key in selected_cases and event["kind"] == "decision" and event.get("terms", {}).get("exact_full_roi"):
                decision_costs[key].append({field: event[field] for field in ("seq", "hypothesis_id", "decision", "decision_kind", "terms")})
    best_options = []
    for key, records in sorted(decision_costs.items()):
        groups = defaultdict(list)
        for record in records:
            groups[record["decision_kind"]].append(record)
        best_options.append(dict(frame=key[0], parent_id=key[1], options=[min(group, key=lambda v: v["terms"]["total"]) for group in groups.values()]))
    extras = {(f["frame"], p["cell_id"]) for f in fixed["frames"] for p in f["extra_predictions"]}
    extra_records = [dict(frame=frame, **cell) for frame, cells in frames.items() for cell in cells if (frame, cell["cell_id"]) in extras]
    event_records = []
    for event in false_events:
        frame, cid = event["parent"]["frame"], event["parent"]["cell_id"]
        mother = next(c for c in frames[frame] if c["cell_id"] == cid)
        children = [c for c in frames[frame + 1] if c.get("parent_id") == cid and c.get("event") == "division"]
        event_records.append(dict(parent_frame=frame, mother=mother, gt_mother=mapping.get((frame, cid)), daughters=children, gt_daughters=[mapping.get((frame + 1, c["cell_id"])) for c in children]))
    spacing = np.array(manifest["coordinate_system"]["spacing_xyz"])
    parent = next(c for c in frames[11] if c["cell_id"] == "cell_00007")
    radius = float(np.linalg.det(np.diag(spacing) @ parent["shape_matrix"] @ np.diag(spacing)) ** (1. / 6.))
    native = json.loads((run / "segmentation/f0012/detections.json").read_text())
    candidates = [dict(candidate_id=c["cell_id"], center_xyz=c["center_xyz"], distance=float(np.linalg.norm((np.array(c["center_xyz"]) - parent["center_xyz"]) * spacing))) for c in native["cells"] if c["cell_id"] in {"d0012_0015", "d0012_0016"}]
    return manifest, frames, dict(
        schema="hayes_demo_failure_evidence_v1", run=str(run.resolve()), evaluation_sha256=sha256(run / "evaluation/evaluation.json"),
        lineage_sha256=seal["lineage_sha256"], events_sha256=seal["events_sha256"],
        false_binary_events=event_records, best_finalist_costs_by_kind=best_options,
        extra_objects=extra_records, extras_by_selected_event=dict(Counter(c["event"] for c in extra_records)),
        missed_division_search=dict(frame=12, parent=parent, parent_equivalent_radius=radius, search_radius_multiplier=manifest["settings"]["search_radius_multiplier"], search_distance_limit=radius * manifest["settings"]["search_radius_multiplier"], daughter_candidates=candidates),
    )


def plot_f4(run, manifest, frames, evaluation, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Ellipse
    from PIL import Image

    gt, _ = read_gt(evaluation["gt_path"], evaluation["frames"])
    fig, axes = plt.subplots(2, 3, figsize=(11, 7))
    for column, frame in enumerate((3, 4, 5)):
        image = next(f for f in manifest["frames"] if f["frame"] == frame)
        # Only read the displayed slices and crop; no TIFF copy is created.
        with Image.open(image["image_path"]) as source:
            planes = []
            for z in range(16, 41):
                source.seek(z)
                planes.append(np.asarray(source.crop((265, 80, 355, 180))))
            raw = np.stack(planes)
        high = np.percentile(raw, 99.7)
        gt_shapes = [(row["center"], row["tensor"]) for key, row in gt.items() if key[0] == frame and key[1].startswith("SPIMA_t001_cell_002_")]
        final = [c for c in frames[frame] if c["cell_id"] in {"cell_00002", "cell_00014", "cell_00015"}]
        native = json.loads((run / image["detections_path"]).read_text())["cells"]
        for row, projection in enumerate(((0, 1), (0, 2))):
            ax = axes[row, column]
            array = raw.max(axis=0 if row == 0 else 1)
            extent = [264.5, 354.5, 79.5, 179.5] if row == 0 else [264.5, 354.5, 15.5, 40.5]
            ax.imshow(array, cmap="gray", origin="lower", extent=extent, vmin=0, vmax=high, aspect=1 if row == 0 else 4)
            def draw(center, tensor, color, dashed=False):
                indices = list(projection)
                shape = np.asarray(tensor)[np.ix_(indices, indices)]
                values, vectors = np.linalg.eigh(shape)
                order = np.argsort(values)[::-1]
                values, vectors = values[order], vectors[:, order]
                point = np.asarray(center)[indices]
                ax.add_patch(Ellipse(point, 2 * np.sqrt(values[0]), 2 * np.sqrt(values[1]), angle=np.degrees(np.arctan2(vectors[1, 0], vectors[0, 0])), fill=False, edgecolor=color, lw=1.5, linestyle="--" if dashed else "-"))
                ax.scatter(*point, marker="+", s=30, c=color)
            for center, tensor in gt_shapes:
                draw(center, tensor, "#20dfdc")
            for cell in final:
                draw(cell["center_xyz"], cell["shape_matrix"], "#ff63bb", True)
            for cell in native:
                center = cell["center_xyz"]
                if 265 < center[0] < 355 and 80 < center[1] < 180 and 16 < center[2] < 41:
                    ax.scatter(center[projection[0]], center[projection[1]], marker="o", s=14, facecolor="none", edgecolor="#ffc055")
            ax.set_title(f"f{frame}: {'XY' if row == 0 else 'XZ'} projection")
            ax.set_xlabel("raw x")
            ax.set_ylabel("raw y" if row == 0 else "raw z (displayed at 4x)")
    fig.suptitle("A true division is merged at f4 and reported at f5\nGT: cyan | Hayes: magenta dashed | native brightness centers: orange", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, .93))
    fig.savefig(output / "f4_delayed_division.png", dpi=150)
    plt.close(fig)


def write_report(run, output, manifest, evaluation, evidence):
    baseline = evaluation["brightness_baseline"]["results"]
    results = evaluation["results"]
    lines = ["# Pos1 f1 to f15: Hayes replay results", "", "The complete Studio demonstration now has a recorded 3D perturbation sequence and an explicit lineage result. This experiment reduced extra centers, but introduced one missed cell under the fixed distance criterion. It has not achieved zero misses or a fully correct lineage tree.", "", "## Frozen experiment", "", f"The run contains {len(manifest['frames'])} consecutive TIFF frames, {manifest['event_count']:,} recorded events, 172 known GT observations and 5 explicitly Unknown observations. No GT initializes or steers inference. The native Cell Lumen brightness detector supplies all initial candidates; the neural controller is disabled in the separate resolved configuration. No training was performed.", "", "This is an experimental 3D extension inspired by Hayes. It does not reproduce the paper's multiple possible worlds, stochastic propagation, or final ancestry backtracking. The current solver makes a joint ownership decision within each frame and propagates that result. The sequence has been used for prior objective development; this is not held-out validation of method selection.", "", "## Same-run center comparison", "", "| Criterion | Native matched | Native miss | Native extra | Hayes matched | Hayes miss | Hayes extra |", "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for mode in ("gt_ellipsoid", "fixed18", "neighbor"):
        b, h = baseline[mode]["totals"], results[mode]["totals"]
        lines.append(f"| {mode} | {b['matched']} | {b['missing']} | {b['extra']} | {h['matched']} | {h['missing']} | {h['extra']} |")
    lines += ["", "All three matchings are one-to-one with maximum cardinality and then minimum total center distance. `gt_ellipsoid` means the predicted center lies inside the annotated ellipsoid; it is not 3D shape overlap. `fixed18` uses distance at most 18 in `(x,y,4*z_raw)`. `neighbor` uses `min(18,0.45*nearest known GT center distance)`. These are XY pixel units, not micrometers. Unknown GT rows are excluded per observation, and otherwise unmatched predictions inside their annotated ellipsoids are ignored. The baseline uses the exact brightness detections consumed by this run, not a separate model or changed TIFF.", "", "## Lineage against explicit annotation", "", "| Criterion | Correct edges | False edges | Missed edges | Correct divisions | False divisions | Missed divisions |", "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for mode in ("gt_ellipsoid", "fixed18", "neighbor"):
        e, d = results[mode]["lineage"]["all_edges"], results[mode]["lineage"]["divisions"]
        lines.append(f"| {mode} | {e['tp']} | {e['fp']} | {e['fn']} | {d['tp']} | {d['fp']} | {d['fn']} |")
    lines += ["", "GT supplies 131 evaluable continuation edges and 12 daughter edges forming six complete binary divisions. A division is correct only when the mother, both daughters, event kind and exact adjacent frames agree. Missing detections remain missed edges and events. The fixed-distance result also contains 18 links across unresolved GT identity gaps and 7 links involving explicitly ignored Unknown observations; those are separately listed and excluded from precision. No binary event is unscorable in this run. These are explicit graph metrics, not official CTC TRA. There is no lineage baseline for brightness-only independent frames.", "", "## Why the remaining errors happen", "", "### One true daughter is lost by a wrong merge", "", "At f4, native candidate `d0004_0002` matches GT `SPIMA_t001_cell_002_10` at distance 6.91789. Hayes combines it with `d0004_0003` into one continuation, `cell_00002`. That output matches the other daughter, so one real GT daughter is missing. The native stage had the evidence; the later topology decision removes its separate identity.", "", "Among the recorded optimized finalists, the fitted full-ROI residual itself favors the wrong merged body: MSE 0.01068479 versus 0.01186195 for the two-body alternative. Total costs are 0.47438155 versus 0.55527319. The error is therefore not explained solely by the 0.03 extra-body penalty. At f5, the algorithm finally selects the two daughters, one frame late. The available one-body fit explains this ROI better than the tested pair after finite coordinate search. This is not a proof that no better two-body fit exists. The uniform two-level intensity approximation, search initialization and optimization budget can all contribute.", "", "![Recorded failure: true f4 division delayed to f5](f4_delayed_division.png)", "", "The figure shows local raw intensity maximum projections and projected ellipsoid contours. Projections aid diagnosis; scoring uses the complete recorded 3D ROI, not these 2D pictures.", "", "### Two false splits are driven by ownership and birth costs", "", "| Transition | Predicted mother | Annotated mother | What happened |", "| --- | --- | --- | --- |", "| f3 to f4 | cell_00008 | SPIMA_t001_cell_008_1 | Two nearby detections become daughters; one corresponds to the continuing GT cell and the other is extra. |", "| f4 to f5 | cell_00002 | SPIMA_t001_cell_002_11 at f4 | The missed f4 division is emitted one frame late; both f5 daughters exist, but lineage timing is wrong. |", "| f8 to f9 | cell_00012 | SPIMA_t001_cell_008_1 at f8 | One daughter is extra. The other matches a renamed GT root at f9, so that individual identity link is unscorable; the extra daughter makes the proposed binary event false. |", "", "For the first and third cases, the selected split does not have the lowest local residual or total. At f4 the best continuation costs 0.27203577, versus split 0.46704587. At f9 the best continuation costs 0.30117970, versus split 0.39454935. However, a continuation leaves another native candidate requiring a birth with cost 0.6. The joint ownership solver chooses a split to explain both candidates more cheaply than continuation plus birth. The current constraint makes every native candidate either consumed or born; there is no explicit background explanation. Calling these two errors simply 'residual prefers two cells' would be inaccurate.", "", "### One true division never enters the candidate set", "", "For GT `SPIMA_t001_cell_007_1` at f11 to f12, the propagated parent has equivalent radius 12.07251. The configured search distance is 2.5 times this radius, or 30.18127. One daughter candidate is 7.74182 away, but the second is 33.45795 away and excluded before pair construction. The first becomes a continuation and the second a new root. Both centers are present, but their parent-daughter links are wrong. This is a proposal-range failure, not failure of a pixel residual comparison: that two-daughter hypothesis was never scored.", "", "### Thirteen extra centers are not thirteen identical failures", "", "The fixed-distance extras comprise 7 births, 2 daughter outputs from false splits, 2 continuations of prior extras, 1 unobserved continuation, and 1 merge correction output. These are selected-event categories, not proven biological classes. Their frames, positions, source candidates and hypothesis IDs are all recorded in `failure_evidence.json`. The algorithm has no calibrated mechanism to reject a native foreground fragment as background and can retain unsupported tracks when no candidate falls in its search range.", "", "## What was improved and what remains unproved", "", "The new objective uses one fixed ROI for all hypotheses of a parent, an order-independent union mask, fitted foreground and background intensities, independent axis changes, translation and rotation. Both single-body and two-body hypotheses receive coordinate search. Sampled search proposals are labeled as sampled; every finalist and its seed are checked on all ROI voxels, and a finalist worse than its exact seed is discarded. Costs, generic priors, accepted and rejected alternatives are logged. This fixes concrete inconsistencies in the older C++ perturb code, without changing stable G2.", "", "Those engineering improvements do not make fluorescence residual a unique test of biological identity. The solver also sums per-parent normalized ROI objectives; it is not minimizing one non-overlapping global reconstruction of the whole image. Search range, finite coordinate steps, pair-only merge proposals and uncalibrated motion, volume, birth and extra-body priors remain experimental assumptions. A numerical optimum of this assignment problem is not proof of a correct lineage. The median matched ellipsoid volume ratio alone also cannot establish shape accuracy.", "", "The earlier 14/117 false split preference came from an oracle-localized full-voxel fitted-level test with 90 single-body candidates and 54 pair candidates. Expanding the single-body bank to 306 candidates reduced false preferences to 2/117 while retaining 5/6 true-division preferences. Those tests used GT location, shape and neighbor exclusion, so they cannot be compared as automatic tracking accuracy with this image-only run. The current run is the first complete replay demonstration here, not a demonstrated superior biological tracker.", "", "Unit checks found no calibration explanation for the diagnosed errors. Native output calibration is recorded as 7, native radii and rotations are transformed as a complete tensor into raw TIFF coordinates, saved GT geometry is independently converted from its own calibration, and matching uses the declared factor 4. The observed wrong merge, birth tradeoff and omitted pair are explicit decisions with those coordinates.", "", "Recommended next research steps are based on the diagnosed mechanisms, rather than increasing a single split penalty: (1) a calibrated competing background or artifact explanation, so an extra brightness fragment does not force a birth or division; (2) uncertainty-based expansion of the motion search, so plausible distant daughters remain in the hypothesis set, with the computational budget recorded separately from biological acceptance; (3) a future-frame window that can revise an earlier merge or split while enforcing ancestry consistency. Calibration must use independent sequences, and the same held-out frames must compare all alternatives. These changes are not implemented or validated by this report. No parameter was tuned from these GT results.", "", "## Reproduce and inspect", "", "```bash", f"{sys.executable} -B C++/scripts/evaluate_hayes_demo.py --lineage '{run}/lineage.json' --gt \"{evaluation['gt_path']}\" --output '{run}/evaluation' --native-manifest '{run}/manifest.json' --expected-prediction-sha256 {evaluation['prediction_sha256']}", f"MPLCONFIGDIR=/private/tmp/hayes_report_matplotlib {sys.executable} -B C++/scripts/report_hayes_demo.py --run '{run}' --output '{output}'", "```", "", "The commands above record the verified Python interpreter. Evaluation requires NumPy and SciPy; this report figure additionally requires matplotlib and Pillow. Evaluation does not rerun inference. The report command only reads images to produce the diagnostic figure.", "", f"Replay entry point: [{run.name}/manifest.json]({run / 'manifest.json'}). Open it with Studio's saved Hayes demo command. Replay needs the original TIFF paths to remain accessible, but does not need to rerun detection or optimization.", "", f"Full metrics: [evaluation.json]({run / 'evaluation/evaluation.json'}).", f"Prediction hash: `{evaluation['prediction_sha256']}`.", f"GT hash: `{evaluation['gt_sha256']}`.", f"Event hash: `{manifest['events_sha256']}`.", ""]
    (output / "RESULTS.md").write_text("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run, output = args.run.resolve(), args.output.resolve()
    evaluation = json.loads((run / "evaluation/evaluation.json").read_text())
    manifest, frames, evidence = extract_evidence(run, evaluation)
    output.mkdir(parents=True, exist_ok=True)
    evidence["report_script_sha256"] = sha256(__file__)
    (output / "failure_evidence.json").write_text(json.dumps(evidence, indent=2, allow_nan=False) + "\n")
    plot_f4(run, manifest, frames, evaluation, output)
    write_report(run, output, manifest, evaluation, evidence)
    print(output / "RESULTS.md")


if __name__ == "__main__":
    main()
