"""Isolated G2 training with instance balanced supervision and optional set coverage.

The default uses frozen SelectionModel and signed-union decoder. A separate
proposal-context ablation removes graph-wide proposal context from scoring;
the decoder stays fixed. No production files are written. Transfer starts from
random weights; published G2 already
saw Pos2 and Pos8, so loading it would invalidate those held-out positions.

Inputs: original raw-only image manifest and separate supervision manifest. Only
training feature and target files are opened. Validation/test scoring belongs in
a separate inference-then-evaluation process. See --help and protocol.json.
"""
from __future__ import annotations

import argparse
import ast
import csv
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sys
import time

sys.dont_write_bytecode = True
for _variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                  "VECLIB_MAXIMUM_THREADS"):
    os.environ[_variable] = "1"
import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RUNTIME = ROOT / "C++/runtime/cell_lumen_g2_expanded108_s300r300"
ARCHITECTURE = dict(node_dim=27, frame_dim=19, edge_dim=156, width=32, rounds=2)
FEATURE_KEYS = ("node_features", "frame_features", "edge_features")
INPUT_KEYS = FEATURE_KEYS + ("edge_endpoints",)


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def dump(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(obj, ensure_ascii=False, indent=2,
                                    allow_nan=False) + "\n")
    temporary.replace(path)


def rows(path):
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt", newline="") as stream:
        return list(csv.DictReader(stream))


def feature_names(runtime):
    """Read only constant feature declarations, without importing image libraries."""
    namespace = {"__builtins__": {"range": range}}
    wanted = {"FEATURES", "FRAME_FEATURES", "EXTRA_NODE_NAMES", "EDGE_NAMES",
              "COEFFICIENTS", "PROFILE_NAMES"}
    for name in ("candidate_features.py", "build_inputs.py", "profile_features.py"):
        path = runtime / "cell_lumen_neural_stage" / name
        for statement in ast.parse(path.read_text()).body:
            target = (statement.targets[0] if isinstance(statement, ast.Assign)
                      else statement.target if isinstance(statement, ast.AugAssign) else None)
            if isinstance(target, ast.Name) and target.id in wanted:
                exec(compile(ast.Module(body=[statement], type_ignores=[]), str(path),
                             "exec"), namespace)
    return dict(node=namespace["FEATURES"] + namespace["EXTRA_NODE_NAMES"],
                frame=namespace["FRAME_FEATURES"],
                edge=namespace["EDGE_NAMES"] + namespace["PROFILE_NAMES"])


def split_entries(entries, scope):
    splits = dict(train=[], validation=[], test=[], excluded=[])
    for entry in entries:
        match = re.fullmatch(r"pos(\d+)_f(\d+)", entry["key"])
        if not match:
            raise ValueError("Unrecognized frame key: " + entry["key"])
        pos, frame = map(int, match.groups())
        if pos == 4 or (pos == 6 and frame == 19):
            split = "excluded"
        elif scope == "all_gt":
            split = "train"
        else:
            split = "validation" if pos == 8 else "test" if pos == 2 else "train"
        splits[split].append(entry["key"])
    if len(entries) != len({e["key"] for e in entries}):
        raise ValueError("Duplicate frame keys")
    return {k: sorted(v) for k, v in splits.items()}


def read_frame(entry, names):
    for kind in ("node", "edge"):
        if sha(entry[kind + "_csv"]) != entry[kind + "_sha256"]:
            raise ValueError("Feature file hash mismatch: " + entry["key"])
        if entry[kind + "_feature_names"] != names[kind]:
            raise ValueError("Feature schema differs from frozen G2")
    nodes, edges = rows(entry["node_csv"]), rows(entry["edge_csv"])
    n = len(nodes)
    if not n:
        raise ValueError("Empty candidate graph: " + entry["key"])
    data = dict(
        node_features=np.asarray([[float(r[k]) for k in names["node"]] for r in nodes],
                                 np.float32),
        frame_features=np.asarray(entry["frame_features"], np.float32),
        edge_features=np.asarray([[float(r[k]) for k in names["edge"]] for r in edges],
                                 np.float32).reshape(-1, len(names["edge"])),
        edge_endpoints=np.asarray([[int(r["left"]), int(r["right"])] for r in edges],
                                  np.int64).reshape(-1, 2),
        candidate_ids=np.asarray([int(r["candidate_id"]) for r in nodes], np.int64),
        points_xy4z=np.asarray([[float(r[k]) for k in "xyz"] for r in nodes]) * [1, 1, 4],
    )
    if data["frame_features"].shape != (19,) or any(
            not np.isfinite(data[k]).all() for k in FEATURE_KEYS):
        raise ValueError("Nonfinite features or invalid context shape")
    ep = data["edge_endpoints"]
    if len(ep) and (ep.min() < 0 or ep.max() >= n):
        raise ValueError("Invalid edge endpoints")
    if len(np.unique(data["candidate_ids"])) != n:
        raise ValueError("Duplicate candidate IDs")
    return data


def prepare_target(target, entry, data):
    for kind in ("selection", "relations"):
        if sha(target[kind]) != target[kind + "_sha256"]:
            raise ValueError("Target file hash mismatch")
    for kind in ("node", "edge"):
        if target[kind + "_sha256"] != entry[kind + "_sha256"]:
            raise ValueError("Targets belong to another feature graph")
    selection = json.loads(Path(target["selection"]).read_text())
    if selection["candidate_ids"] != data["candidate_ids"].tolist():
        raise ValueError("Candidate ID binding mismatch")
    n = len(data["candidate_ids"])
    owner = np.full(n, -1, np.int64)
    bags = []
    for ordinal, bag in enumerate(selection["bags"], 1):
        indices = np.asarray(bag, np.int64)
        if len(indices):
            if len(np.unique(indices)) != len(indices) or indices.min() < 0 or indices.max() >= n:
                raise ValueError("Invalid instance bag")
            if (owner[indices] != -1).any():
                raise ValueError("Ambiguous bag membership must be ignored")
            owner[indices] = ordinal
        bags.append(torch.from_numpy(indices))
    background = np.asarray(selection["background_indices"], np.int64)
    unknown = np.asarray(selection["unknown_indices"], np.int64)
    for indices in (background, unknown):
        if len(indices) and (indices.min() < 0 or indices.max() >= n or
                             len(np.unique(indices)) != len(indices)):
            raise ValueError("Invalid background/ignored indices")
    if len(background):
        if (owner[background] != -1).any():
            raise ValueError("Background overlaps positive bag")
        owner[background] = 0
    if len(unknown) and (owner[unknown] != -1).any():
        raise ValueError("Ignored candidates receive supervision")
    relation = rows(target["relations"])
    endpoints = np.asarray([[int(r["left"]), int(r["right"])] for r in relation],
                           np.int64).reshape(-1, 2)
    labels = np.asarray([[int(r["affinity"]), int(r["ownership"])] for r in relation],
                        np.int64).reshape(-1, 2)
    if not np.array_equal(endpoints, data["edge_endpoints"]):
        raise ValueError("Relation endpoint binding mismatch")
    if [int(r["edge_index"]) for r in relation] != list(range(len(relation))):
        raise ValueError("Relation row order mismatch")
    if not np.isin(labels, (-1, 0, 1)).all():
        raise ValueError("Invalid relation label")
    a, b = owner[endpoints[:, 0]], owner[endpoints[:, 1]]
    if np.any(labels[(a < 0) | (b < 0)] != -1):
        raise ValueError("Ignored candidate participates in supervised relation")
    # In this experiment relation supervision is strictly known identity equality.
    known = (a > 0) & (b > 0)
    if np.any(labels[known][labels[known] >= 0] !=
              np.repeat((a[known] == b[known])[:, None], 2, axis=1)[labels[known] >= 0]):
        raise ValueError("Relation label conflicts with known GT ownership")
    groups, weights = [], []
    for column in range(2):
        classes = []
        for label in (0, 1):
            indices = np.flatnonzero(labels[:, column] == label)
            pair_groups = {}
            for index in indices:
                pair = tuple(sorted((int(a[index]), int(b[index]))))
                pair_groups.setdefault(pair, []).append(int(index))
            classes.append([torch.tensor(v, dtype=torch.long)
                            for _, v in sorted(pair_groups.items())])
        groups.append(classes)
        weight = np.zeros(len(labels), np.float32)
        present_classes = sum(bool(g) for g in classes)
        for pair_groups in classes:
            for indices in pair_groups:
                weight[indices.numpy()] = 1. / (present_classes * len(pair_groups) * len(indices))
        weights.append(torch.from_numpy(weight))
    centers = selection.get("GT_centers_xy4z")
    if centers is not None and np.asarray(centers).shape != (len(bags), 3):
        raise ValueError("GT center diagnostic binding mismatch")
    result = dict(bags=bags, background=torch.from_numpy(background),
                  owner=owner, relation_labels=torch.from_numpy(labels),
                  relation_groups=groups, relation_weights=weights, gt_centers=centers)
    audit = dict(key=entry["key"], candidates=n, edges=len(endpoints),
                 instances=len(bags), coverable_instances=sum(bool(len(g)) for g in bags),
                 uncovered_GT_names=[selection["GT_names"][i] for i, g in enumerate(bags) if not len(g)],
                 positive_candidates=int((owner > 0).sum()), background_candidates=len(background),
                 ignored_candidates=int((owner < 0).sum()),
                 relation_counts={name: {str(v): int((labels[:, j] == v).sum()) for v in (-1, 0, 1)}
                                  for j, name in enumerate(("affinity", "ownership"))})
    return result, audit


def normalizer_from_training(dataset, keys, input_hash):
    statistics = {}
    for name in FEATURE_KEYS:
        # Pool only training data. Float64 avoids cancellation from float32 sums.
        def values():
            for key in keys:
                array = dataset[key]["raw"][name]
                yield array.astype(np.float64).reshape(-1, array.shape[-1])
        total = sum(len(v) for v in values())
        if not total:
            raise ValueError("Cannot fit statistics on empty training inputs")
        mean = sum(v.sum(0) for v in values()) / total
        variance = sum(((v - mean) ** 2).sum(0) for v in values()) / total
        std = np.sqrt(variance)
        scale = np.where(std > 1e-8, std, 1.)
        statistics[name] = dict(mean=mean.tolist(), scale=scale.tolist(), count=total,
                               constant_columns=np.flatnonzero(std <= 1e-8).tolist())
    return dict(schema="g2_training_only_normalizer_v1", training_keys=keys,
                input_manifest_sha256=input_hash, statistics=statistics,
                heldout_feature_reads=0)


def objective(scores, target, coverage_weight):
    """Equal instances, present binary classes, relation identity pairs and frames.

    Max-MIL coverage is aligned with the unchanged selection > 0 decoder. Unlike
    noisy-OR, simply duplicating low-confidence candidates cannot satisfy it.
    Empty bags have no gradient and are separately reported as irrecoverable here.
    """
    selection = scores["selection"]
    bags = [g for g in target["bags"] if len(g)]
    positive = torch.stack([F.softplus(-selection[g]).mean() for g in bags]).mean() if bags else None
    background = target["background"]
    negative = F.softplus(selection[background]).mean() if len(background) else None
    classes = [x for x in (positive, negative) if x is not None]
    selection_loss = torch.stack(classes).mean() if classes else selection.sum() * 0
    coverage = torch.stack([F.softplus(-selection[g].max()) for g in bags]).mean() if bags else selection.sum() * 0
    heads = []
    for column, name in enumerate(("affinity", "ownership")):
        weights = target["relation_weights"][column]
        if bool((weights > 0).any()):
            labels = target["relation_labels"][:, column]
            heads.append((F.softplus(scores[name] * (1 - 2 * labels.clamp_min(0))) * weights).sum())
    relation_loss = torch.stack(heads).mean() if heads else selection.sum() * 0
    total = selection_loss + relation_loss + coverage_weight * coverage
    return total, dict(selection=float(selection_loss.detach()),
                       relation=float(relation_loss.detach()), coverage=float(coverage.detach()))


def frame_diagnostics(scores, sample):
    active = scores["selection"].detach().cpu().numpy() > 0
    owner, points = sample["target"]["owner"], sample["raw"]["points_xy4z"]
    covered, dispersion, center_error = 0, [], []
    centers = sample["target"]["gt_centers"]
    for index, group in enumerate(sample["target"]["bags"]):
        selected = group.numpy()[active[group.numpy()]]
        if not len(selected):
            continue
        covered += 1
        center = points[selected].mean(0)
        dispersion.append(float(np.sqrt(((points[selected] - center) ** 2).sum(1).mean())))
        if centers is not None:
            center_error.append(float(np.linalg.norm(center - centers[index])))
    from cell_lumen_selection_v2.decode import full_fg_groups
    groups, stats = full_fg_groups(active.astype(float),
        np.minimum(scores["affinity"].detach().numpy(), scores["ownership"].detach().numpy()),
        sample["raw"]["edge_endpoints"])
    # These GT ownership diagnostics do not select outputs or alter decoding.
    instance_groups = {i: 0 for i in range(1, len(sample["target"]["bags"]) + 1)}
    mixed = 0
    for group in groups:
        identities = set(owner[group]) - {-1, 0}
        mixed += len(identities) > 1
        for identity in identities:
            instance_groups[int(identity)] += 1
    return dict(instances=len(instance_groups), covered_instances=covered,
                selected_candidates=int(active.sum()), selected_background=int((active & (owner == 0)).sum()),
                output_groups=len(groups), mixed_identity_groups=mixed,
                instances_in_multiple_groups=sum(v > 1 for v in instance_groups.values()),
                within_identity_RMS=dispersion, within_identity_center_error=center_error)


def run(args):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(args.seed)
    runtime = args.runtime_root.resolve()
    if args.out.resolve().is_relative_to(runtime) or args.out.resolve().is_relative_to(ROOT / "C++/config"):
        raise ValueError("Training output cannot be a runtime or stable config directory")
    sys.path.insert(0, str(runtime))
    from cell_lumen_selection_v2.model import SelectionModel
    inputs = json.loads(args.inputs.read_text())
    targets = json.loads(args.targets.read_text())
    if targets.get("input_manifest_sha256") != sha(args.inputs):
        raise ValueError("Supervision manifest is bound to different image inputs")
    names = feature_names(runtime)
    if inputs.get("feature_names") != names:
        raise ValueError("Input manifest feature order differs from frozen runtime")
    splits = split_entries(inputs["frames"], args.scope)
    if not splits["train"] or (args.scope == "transfer" and
                               (not splits["validation"] or not splits["test"])):
        raise ValueError("Requested split is incomplete")
    target_by_key = {f["key"]: f for f in targets["frames"]}
    if len(target_by_key) != len(targets["frames"]):
        raise ValueError("Duplicate target keys")
    splits["new_frame_diagnostic"] = []
    if args.training_scope == "old_only":
        for key in splits["train"]:
            if not isinstance(target_by_key[key].get("old_G2_training_overlap"), bool):
                raise ValueError("old_only requires explicit old_G2_training_overlap for every train frame")
        splits["new_frame_diagnostic"] = [k for k in splits["train"]
                                          if not target_by_key[k]["old_G2_training_overlap"]]
        splits["train"] = [k for k in splits["train"] if target_by_key[k]["old_G2_training_overlap"]]
        if not splits["train"]:
            raise ValueError("No old training frames remain")
    entries = {f["key"]: f for f in inputs["frames"]}
    dataset, audit = {}, []
    for key in splits["train"]:
        entry = entries[key]
        raw = read_frame(entry, names)
        target, report = prepare_target(target_by_key[key], entry, raw)
        dataset[key] = dict(raw=raw, target=target)
        audit.append(report)
    normalizer = normalizer_from_training(dataset, splits["train"], sha(args.inputs))
    for sample in dataset.values():
        data = dict(sample["raw"])
        for name in FEATURE_KEYS:
            stats = normalizer["statistics"][name]
            data[name] = ((data[name] - np.asarray(stats["mean"], np.float32)) /
                          np.asarray(stats["scale"], np.float32)).astype(np.float32)
        sample["inputs"] = [torch.from_numpy(data[k]) for k in INPUT_KEYS]
    source_paths = [Path(__file__), runtime / "cell_lumen_selection_v2/model.py",
                    runtime / "cell_lumen_selection_v2/decode.py"] + [
                        runtime / "cell_lumen_neural_stage" / name for name in
                        ("candidate_features.py", "build_inputs.py", "profile_features.py")]
    variant = getattr(args, "model_variant", "g2")
    model_class = SelectionModel
    variant_source = None
    variant_details = None
    if variant == "proposal_context_ablation_v1":
        from g2_proposal_context_ablation import ProposalContextAblation, variant_metadata
        model_class = ProposalContextAblation
        variant_details = variant_metadata()
        variant_source = Path(__file__).with_name("g2_proposal_context_ablation.py")
        source_paths.append(variant_source)
    elif variant != "g2":
        raise ValueError("Unknown research model variant")
    sources = {str(path): sha(path) for path in source_paths}
    protocol = dict(schema="g2_recall_training_v1", scope=args.scope,
        training_scope=args.training_scope, objective=args.objective,
        coverage_weight=1. if args.objective == "coverage" else 0.,
        architecture=ARCHITECTURE, feature_names=names, splits=splits,
        initialization="random; no pretrained checkpoint", seed=args.seed,
        optimizer=dict(name="AdamW", lr=.001, weight_decay=.0001, scheduler="constant"),
        primary_endpoint_epochs=100, planned_epochs=args.epochs, run_kind=args.run_kind,
        endpoint_selection="fixed endpoint; validation and test are not read by trainer",
        input_manifest=str(args.inputs.resolve()), input_manifest_sha256=sha(args.inputs),
        target_manifest=str(args.targets.resolve()), target_manifest_sha256=sha(args.targets),
        source_hashes=sources, production_eligible=False, decoder_changed=False,
        feature_inputs_exclude=["position", "frame number", "candidate ID", "GT geometry", "GT count"],
        supervision="all unique valid bag members positive; verified background negative; all others ignored",
        coverage="mean over coverable GT of softplus(-max(selection logits in bag)); empty bags reported separately",
        balancing="mean per GT positive bag; balanced present node classes; mean per identity pair then relation class then head; equal frames",
        frozen_unused_heads=["foreground", "residual", "quality"],
        limitations=["Not production checkpoint; unused heads stay randomly initialized.",
            "Fixed G2 arithmetic mean may shift centers when multiple candidates survive.",
            "Known bag coverage does not prove distinct output coverage after relation grouping.",
            "GT ellipsoid labels are weak shape supervision, not voxel boundary truth.",
            "G2 witness competition is a design difference, not established cause of each unseen miss.",
            "Global image context is retained; this experiment does not remove crop dependence.",
            "New20 frames are previously reviewed targeted diagnostics, not a blind holdout.",
            "old_only uses old frame keys with current resolved annotations and corrected raw binding; not exact original-label replay."])
    if variant_source is not None:
        protocol.update(model_variant=variant, variant_metadata=variant_details,
            variant_source_sha256=sha(variant_source),
            context_ablation="Independent node/pair scores; normalized proposal-context fields masked; no message passing or global node pooling.")
        protocol["limitations"] = [v for v in protocol["limitations"]
                                  if not v.startswith("Global image context is retained;")]
        protocol["limitations"].append("Shared-feature score invariance only; rebuilt features, baseline detector context and graph grouping can still depend on the proposal pool.")
        protocol["frozen_unused_heads"] += ["messages", "updates"]
    args.out.mkdir(parents=True, exist_ok=True)
    lock_path = args.out / "training.lock"
    import fcntl
    lock = lock_path.open("a+")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    saved = None
    if args.resume:
        previous_protocol_sha256 = sha(args.out / "protocol.json")
        previous = json.loads((args.out / "protocol.json").read_text())
        for key in protocol:
            if key not in ("planned_epochs",) and previous[key] != protocol[key]:
                raise ValueError("Resume protocol mismatch: " + key)
        saved = torch.load(args.out / "latest.pt", map_location="cpu", weights_only=True)
        if saved["protocol_sha256"] != previous_protocol_sha256 or \
                saved["normalizer_sha256"] != sha(args.out / "normalizer.json") or \
                json.loads((args.out / "normalizer.json").read_text()) != normalizer:
            raise ValueError("Checkpoint does not belong to the declared run and normalizer")
        if saved["training_frame_keys"] != splits["train"] or saved["epoch"] > args.epochs:
            raise ValueError("Resume checkpoint training scope or endpoint mismatch")
        if args.epochs > previous["planned_epochs"]:
            if not args.extension_reason:
                raise ValueError("Extension requires training-only diagnostic reason")
            dump(args.out / "extension.json", dict(previous_endpoint=previous["planned_epochs"],
                 new_endpoint=args.epochs, training_diagnostic_reason=args.extension_reason,
                 test_used_for_extension=False))
    elif (args.out / "protocol.json").exists():
        raise ValueError("Output already contains a run; use --resume")
    dump(args.out / "normalizer.json", normalizer)
    protocol["normalizer_sha256"] = sha(args.out / "normalizer.json")
    dump(args.out / "protocol.json", protocol)
    dump(args.out / "supervision_audit.json", dict(frames=audit,
        train_instances=sum(r["instances"] for r in audit),
        uncovered_instances=sum(r["instances"] - r["coverable_instances"] for r in audit),
        heldout_feature_files_opened=0, heldout_target_files_opened=0))
    snapshot = args.out / "source_snapshot"
    snapshot.mkdir(exist_ok=True)
    for path in source_paths:
        shutil.copyfile(path, snapshot / path.name)
    model = model_class(**ARCHITECTURE)
    for name, parameter in model.named_parameters():
        unused = ("foreground.", "residual.", "quality.")
        if variant_source is not None:
            unused += ("messages.", "updates.")
        parameter.requires_grad_(not name.startswith(unused))
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=.001,
                                  weight_decay=.0001)
    completed, history, compute_seconds = 0, [], 0.
    if args.resume:
        model.load_state_dict(saved["state_dict"], strict=True)
        optimizer.load_state_dict(saved["optimizer_state_dict"])
        torch.set_rng_state(saved["torch_rng_state"])
        completed, history, compute_seconds = saved["epoch"], saved["history"], saved["compute_seconds"]
    keys = splits["train"]
    dump(args.out / "ready.json", dict(training_frames=len(keys), splits=splits,
         parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
         normalizer_sha256=protocol["normalizer_sha256"], no_deployment=True))
    for epoch in range(completed + 1, args.epochs + 1):
        if (args.out / "STOP_REQUESTED").exists():
            dump(args.out / "status.json", dict(status="stopped_at_saved_epoch", completed_epochs=epoch-1))
            return
        start, losses = time.monotonic(), []
        model.train()
        for index in torch.randperm(len(keys)).tolist():
            sample = dataset[keys[index]]
            optimizer.zero_grad(set_to_none=True)
            scores = model(*sample["inputs"])
            loss, components = objective(scores, sample["target"], protocol["coverage_weight"])
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite training loss")
            loss.backward()
            if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):
                raise ValueError("Nonfinite gradient")
            optimizer.step()
            losses.append(dict(total=float(loss.detach()), **components))
        compute_seconds += time.monotonic() - start
        history.append(dict(epoch=epoch, mean_loss={k: float(np.mean([r[k] for r in losses]))
                             for k in losses[0]}, compute_seconds=compute_seconds))
        checkpoint = dict(schema="g2_recall_checkpoint_v1", state_dict=model.state_dict(),
            architecture=ARCHITECTURE, feature_names=names, normalizer_sha256=protocol["normalizer_sha256"],
            training_frame_keys=keys, training_scope=args.training_scope, scope=args.scope,
            objective=args.objective, seed=args.seed,
            protocol_sha256=sha(args.out / "protocol.json"), production_eligible=False,
            epoch=epoch, optimizer_state_dict=optimizer.state_dict(), torch_rng_state=torch.get_rng_state(),
            history=history, compute_seconds=compute_seconds)
        if variant_source is not None:
            checkpoint.update(model_variant=variant, variant_metadata=variant_details,
                              variant_source_sha256=protocol["variant_source_sha256"])
        temporary = args.out / "latest.pt.tmp"
        torch.save(checkpoint, temporary)
        temporary.replace(args.out / "latest.pt")
        if epoch in (1, 25, 50, 100, 200, 300) or epoch == args.epochs:
            shutil.copyfile(args.out / "latest.pt", args.out / f"epoch_{epoch:03}.pt")
            model.eval()
            with torch.no_grad():
                diagnostics = [dict(key=k, **frame_diagnostics(model(*dataset[k]["inputs"]), dataset[k]))
                               for k in keys]
            dump(args.out / f"training_diagnostics_{epoch:03}.json", dict(epoch=epoch, frames=diagnostics,
                interpretation="Training ownership diagnostics only; not heldout GT matching accuracy"))
        dump(args.out / "status.json", dict(status="running", completed_epochs=epoch,
             mean_loss=history[-1]["mean_loss"], compute_seconds=compute_seconds))
        if epoch == 1 or epoch % 5 == 0:
            print(json.dumps(history[-1]), flush=True)
    endpoint = args.out / f"epoch_{args.epochs:03}.pt"
    dump(args.out / "completion.json", dict(status="completed", checkpoint=str(endpoint.resolve()),
         checkpoint_sha256=sha(endpoint), normalizer_sha256=protocol["normalizer_sha256"],
         completed_epochs=args.epochs, compute_seconds=compute_seconds,
         scope=args.scope, objective=args.objective, production_eligible=False,
         validation_and_test_not_read=True))
    dump(args.out / "status.json", dict(status="completed", completed_epochs=args.epochs,
         compute_seconds=compute_seconds, checkpoint=str(endpoint.resolve())))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True, help="Raw-only G2 image_inputs_manifest.json")
    parser.add_argument("--targets", type=Path, required=True, help="Separate supervision manifest.json")
    parser.add_argument("--out", type=Path, required=True, help="New isolated output directory")
    parser.add_argument("--runtime-root", type=Path, default=DEFAULT_RUNTIME)
    parser.add_argument("--scope", choices=("transfer", "all_gt"), default="transfer")
    parser.add_argument("--training-scope", choices=("old_only", "current"), default="current",
                        help="old_only excludes all newly added frame keys from loss and normalizer")
    parser.add_argument("--objective", choices=("bce", "coverage"), default="coverage")
    parser.add_argument("--model-variant", choices=("g2", "proposal_context_ablation_v1"),
                        default="g2", help="Isolated architecture control; stable runtime is never edited")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--seed", type=int, default=20261007)
    parser.add_argument("--run-kind", choices=("primary", "benchmark"), default="primary")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--extension-reason", default="", help="Training-only reason for endpoint extension")
    args = parser.parse_args()
    if args.epochs < 1 or (args.run_kind == "primary" and args.epochs not in (100, 300)):
        parser.error("Primary endpoint must be 100 or training-justified 300; use benchmark for short runs")
    if args.run_kind == "primary" and args.epochs == 300 and not (args.resume and args.extension_reason):
        parser.error("300 epochs requires --resume and --extension-reason based only on training diagnostics")
    run(args)


if __name__ == "__main__":
    main()
