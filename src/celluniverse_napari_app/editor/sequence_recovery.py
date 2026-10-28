"""Keep draft frame positions attached to their exact TIFF when a list changes."""
from copy import deepcopy


def remap_recovery_sequence(payload, original_paths, chosen_paths):
    if original_paths == chosen_paths:
        return payload
    positions = {path: index for index, path in enumerate(chosen_paths)}
    mapping = {index: positions[path] for index, path in enumerate(original_paths) if path in positions}

    def protected(index):
        raise ValueError(
            "The recovery copy contains edits for an excluded TIFF variant: "
            + str(original_paths[int(index)])
            + ". The original recovery copy is preserved. Open that TIFF separately to recover its edits."
        )

    result = deepcopy(payload)
    current = int(payload.get("current_volume_index", 0))
    if current not in mapping and payload.get("cells"):
        protected(current)
    for key in ("working_cells_by_index", "sequence_cells_by_index", "working_saved_fingerprints",
                "sequence_selected_by_index"):
        remapped = {}
        for index, value in payload.get(key, {}).items():
            old = int(index)
            if old not in mapping:
                if key != "sequence_selected_by_index" and value not in ([], "[]", "", None):
                    protected(old)
                continue
            remapped[str(mapping[old])] = value
        result[key] = remapped
    for key in ("gt_link_edges",):
        for edge in payload.get(key, []):
            for index in edge:
                if int(index) not in mapping:
                    protected(index)
        result[key] = [[mapping[int(index)] for index in edge] for edge in payload.get(key, [])]
    for index in payload.get("promoted_working_indices", []):
        if int(index) not in mapping:
            protected(index)
    result["promoted_working_indices"] = [mapping[int(index)] for index in payload.get("promoted_working_indices", [])]
    for index in payload.get("empty_gt_source_frames", {}).values():
        if int(index) not in mapping:
            protected(index)
    result["empty_gt_source_frames"] = {path: mapping[int(index)]
        for path, index in payload.get("empty_gt_source_frames", {}).items()}
    # An empty removed crop has no work to lose. Move the view to a retained
    # neighbor; all cell data above remains attached to the same source path.
    result["current_volume_index"] = mapping.get(current,
        mapping[min(mapping, key=lambda index: abs(index-current))])
    if current not in mapping and payload.get("editing_source") == "working":
        result["cells"] = deepcopy(result["working_cells_by_index"].get(
            str(result["current_volume_index"]), []))
    result["volume_paths"] = [str(path) for path in chosen_paths]
    return result
