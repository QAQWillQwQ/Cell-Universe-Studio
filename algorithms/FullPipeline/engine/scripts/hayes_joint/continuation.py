"""Transfer evidence of persistence between two independently fitted sets of bodies."""
import numpy as np
from scipy.optimize import linear_sum_assignment
from collections import defaultdict


def _correspondence(cells, baseline):
    if not cells or not baseline:
        return {}
    distances = np.empty((len(cells), len(baseline)))
    for i, a in enumerate(cells):
        delta = np.asarray(a["center_xyz"]) - np.asarray([b["center_xyz"] for b in baseline])
        tensors = np.asarray(a["shape_matrix"]) + np.asarray([b["shape_matrix"] for b in baseline])
        distances[i] = np.einsum("ij,ij->i", delta, np.linalg.solve(tensors, delta[..., None])[..., 0])
    rows, cols = linear_sum_assignment(distances)
    return {baseline[j]["cell_id"]: (cells[i]["cell_id"], float(np.exp(-distances[i,j]/2)))
            for i,j in zip(rows, cols)
            if distances[i,j] == np.min(distances[i]) and distances[i,j] == np.min(distances[:,j])}


def continuation_support(frames, baseline):
    """A recorded continuation casts at most one vote against losing the parent.

    A vote requires a one-to-one association of both ends with final body proposals.
    Confidence decreases with disagreement of centers in ellipsoid coordinates.
    This is an evidence weight, not a calibrated biological survival probability.
    """
    old = {f["frame"]: f["cells"] for f in baseline["frames"]}
    matches = {f["frame"]: _correspondence(f["cells"], old[f["frame"]]) for f in frames}
    outgoing = defaultdict(list)
    for edge in baseline["edges"]:
        outgoing[edge["from_frame"], edge["from_cell_id"]].append(edge)
    support = defaultdict(dict)
    for (frame, pid), edges in outgoing.items():
        if len(edges) != 1 or edges[0]["kind"] != "continuation":
            continue
        edge = edges[0]
        left = matches[frame].get(pid)
        right = matches[edge["to_frame"]].get(edge["to_cell_id"])
        if left and right:
            support[edge["to_frame"]][left[0]] = left[1]*right[1]
    return support
