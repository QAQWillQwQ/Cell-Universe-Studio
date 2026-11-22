"""Conservative experimental trimming of unsupported observations.

Only unbranched prefixes, suffixes or complete isolated chains may be trimmed.
An interior gap or contact with a division requires joint graph optimization
and is retained for review. This is a structural safeguard, not evidence that
a dim biological cell is absent.
"""
from copy import deepcopy
from collections import defaultdict
from .endpoint_completion import validate_graph, reidentify

def trim_unsupported_endpoints(payload, proposed):
    """Apply caller-supplied image proposals without creating internal gaps.

    Proposals must use original observation IDs. This component does not read
    GT, assign biological categories, or decide whether a body lacks evidence.
    All surviving shapes and observation edges are preserved. Renumbered IDs
    retain presence_source_id for audit; old decision logs are invalidated.
    """
    validate_graph(payload)
    keys={(f["frame"],c["cell_id"]) for f in payload["frames"] for c in f["cells"]}
    proposed=set(proposed)
    if not proposed<=keys:
        raise ValueError("Unknown observation in rejection proposals")
    graph=defaultdict(set)
    for e in payload["edges"]:
        a=(e["from_frame"],e["from_cell_id"]);b=(e["to_frame"],e["to_cell_id"])
        if a in proposed and b in proposed:
            graph[a].add(b);graph[b].add(a)
    unseen=set(proposed);removed=set();components=[]
    while unseen:
        root=min(unseen);component={root};pending=[root];unseen.remove(root)
        while pending:
            for child in graph[pending.pop()]:
                if child not in component:
                    component.add(child);unseen.discard(child);pending.append(child)
        entering=[];leaving=[];division=False
        for e in payload["edges"]:
            a=(e["from_frame"],e["from_cell_id"]);b=(e["to_frame"],e["to_cell_id"])
            if a not in component and b not in component:continue
            division |= e["kind"]=="division"
            if b in component and a not in component:entering.append(a)
            if a in component and b not in component:leaving.append(b)
        reason=("division_boundary_retained" if division else
                "internal_gap_retained" if entering and leaving else
                "unsupported_endpoint_trimmed")
        if reason=="unsupported_endpoint_trimmed":removed.update(component)
        components.append(dict(observations=sorted(component),reason=reason,
                               entering=sorted(entering),leaving=sorted(leaving)))
    result=deepcopy(payload)
    for f in result["frames"]:
        f["cells"]=[c for c in f["cells"] if (f["frame"],c["cell_id"]) not in removed]
        for c in f["cells"]:c["presence_source_id"]=c["cell_id"]
    removed_edges=[]
    keep=[]
    for e in result["edges"]:
        a=e["from_frame"],e["from_cell_id"];b=e["to_frame"],e["to_cell_id"]
        if a in removed or b in removed:removed_edges.append(e)
        else:keep.append(e)
    result["edges"]=keep
    reidentify(result)
    # Every surviving edge remains the same edge between the same 3D observations.
    remap={(f["frame"],c["cell_id"]):(f["frame"],c["presence_source_id"])
           for f in result["frames"] for c in f["cells"]}
    transformed={(remap[e["from_frame"],e["from_cell_id"]],remap[e["to_frame"],e["to_cell_id"]],e["kind"])
                 for e in result["edges"]}
    expected={((e["from_frame"],e["from_cell_id"]),(e["to_frame"],e["to_cell_id"]),e["kind"])
              for e in payload["edges"] if (e["from_frame"],e["from_cell_id"]) not in removed
              and (e["to_frame"],e["to_cell_id"]) not in removed}
    if transformed != expected:
        raise ValueError('Trimming changed surviving observation edges')
    result.pop('decisions', None)
    return result,dict(proposed=sorted(proposed),removed=sorted(removed),
      retained_for_review=sorted(proposed-removed),components=components,
      removed_edges=removed_edges,geometry_changed=False,
      surviving_observation_edges_unchanged=True,gt_access=False)

