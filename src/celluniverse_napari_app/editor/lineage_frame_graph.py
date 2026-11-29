"""Expand saved track records into a graph with one node per observation.

No observations or biological relationships are inferred. A gap edge is only
an explicit display diagnostic: it must not be painted as an ordinary link.
"""
from collections import defaultdict
from operator import index as integer_index


def build_frame_graph(tracks, children, frame_numbers):
    """Return nodes, edges, gaps and issues for the complete recorded lineage.

    Node keys are ``(track_key, sequence_index, row_index)``. ``frame_numbers``
    maps sequence indices to the actual TIFF frame numbers. Edges have a kind
    of ``continuation``, ``parent`` or ``gap``; a gap retains its underlying
    relation and the absent frame numbers without inventing intermediate nodes.
    Duplicate identities at one frame retain every observation, but no edge
    uses an ambiguous observation as an endpoint.
    """
    numbers = [integer_index(number) for number in frame_numbers]
    nodes, edges, gaps, issues = {}, [], [], []
    by_track = {}
    abnormal_ids = defaultdict(list)
    incoming = {}
    connected = set()
    for i, (before, after) in enumerate(zip(numbers, numbers[1:])):
        if after <= before:
            issues.append(f'Frame order is not increasing at sequence indices {i} and {i + 1}: {before} → {after}.')

    for track_key, track in tracks.items():
        groups = defaultdict(list)
        by_number = defaultdict(list)
        abnormal = set(track.get('abnormal_records', ()))
        for raw_frame, raw_row in sorted(track['records']):
            frame, row = integer_index(raw_frame), integer_index(raw_row)
            if not 0 <= frame < len(numbers) or row < 0:
                raise ValueError(f'{track_key}: record ({frame}, {row}) is outside the loaded sequence.')
            key = (track_key, frame, row)
            if key in nodes:
                issues.append(f'{track_key}: duplicate reference to record ({frame}, {row}).')
                nodes[key]['ambiguous'] = True
                continue
            nodes[key] = dict(track_key=track_key, frame_index=frame, row_index=row,
                              frame_number=numbers[frame], abnormal=(frame, row) in abnormal,
                              ambiguous=False)
            observation, sources = track.get('abnormal_links', {}).get((frame, row), ('', ()))
            if observation:
                abnormal_ids[(numbers[frame], observation)].append(key)
            if sources:
                incoming[key] = sources
            groups[frame].append(key)
            by_number[numbers[frame]].append(key)
        by_track[track_key] = groups
        for number, keys in by_number.items():
            if len(keys) > 1:
                issues.append(f'{track_key}: {len(keys)} records share frame {number}; connections are ambiguous.')
                for key in keys:
                    nodes[key]['ambiguous'] = True

    def connect(source, target, relation):
        if (source, target) in connected:
            return
        if target in incoming and relation != 'abnormal':
            return
        if nodes[source]['ambiguous'] or nodes[target]['ambiguous']:
            return
        if nodes[source]['abnormal'] != nodes[target]['abnormal']:
            issues.append(f'{source[0]} (frame {nodes[source]["frame_number"]}) → '
                          f'{target[0]} (frame {nodes[target]["frame_number"]}): different spheroid labels.')
            return
        first, last = nodes[source]['frame_number'], nodes[target]['frame_number']
        if last <= first:
            issues.append(f'{source[0]} → {target[0]}: cannot connect nonincreasing frames {first} → {last}.')
            return
        edge = dict(source=source, target=target, kind=relation if last == first + 1 else 'gap',
                    relation=relation, missing_frames=tuple(range(first + 1, last)))
        connected.add((source, target))
        edges.append(edge)
        if edge['kind'] == 'gap':
            gaps.append(edge)

    for target, sources in incoming.items():
        number = nodes[target]['frame_number']
        for observation in sources:
            matches = abnormal_ids.get((number - 1, observation), ())
            if len(matches) != 1:
                issues.append(f'{target[0]}: abnormal source in frame {number - 1} is missing or ambiguous.')
            elif nodes[target]['abnormal'] and nodes[matches[0]]['abnormal']:
                connect(matches[0], target, 'abnormal')

    for track_key, groups in by_track.items():
        frames = sorted(groups)
        for first, last in zip(frames, frames[1:]):
            if len(groups[first]) == len(groups[last]) == 1:
                connect(groups[first][0], groups[last][0], 'continuation')

    for parent, kids in children.items():
        if parent not in by_track or not by_track[parent]:
            issues.append(f'{parent}: no parent observation is loaded.')
            continue
        parent_group = by_track[parent][max(by_track[parent])]
        for child in dict.fromkeys(kids):
            if child not in by_track or not by_track[child]:
                issues.append(f'{child}: no child observation is loaded.')
                continue
            child_group = by_track[child][min(by_track[child])]
            if len(parent_group) == len(child_group) == 1:
                connect(parent_group[0], child_group[0], 'parent')

    return dict(nodes=nodes, edges=edges, gaps=gaps, issues=issues)
