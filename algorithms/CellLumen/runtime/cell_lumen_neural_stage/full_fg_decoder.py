"""One frozen all-foreground decoder; no GT, ownership or model imports."""
import csv
import io
import numpy as np
from scipy.spatial import cKDTree


def validate_originals(nodes, baseline):
    """A flag is not an anchor until bound to an actually preserved CSV row."""
    points = np.array([[float(row[k]) for k in ('x', 'y', 'z')] for row in nodes])
    actual = np.zeros(len(nodes), dtype=bool)
    original_rows = np.array([int(row['original_row_1based']) for row in nodes])
    seen = []
    for i, node in enumerate(nodes):
        original = int(node['is_original'])
        assert original in (0, 1)
        row = original_rows[i]
        assert (row > 0) == bool(original), ('original flag/row mismatch', i)
        if not original:
            continue
        assert row <= len(baseline), ('missing actual baseline row', i, row)
        exact = tuple(float(baseline[row - 1][k]) for k in ('x', 'y', 'z'))
        assert tuple(points[i]) == tuple(float(format(v, '.9g')) for v in exact), ('baseline binding mismatch', i, row)
        seen.append(int(row))
        actual[i] = True
    assert sorted(seen) == list(range(1, len(baseline) + 1)), 'baseline rows must bind exactly once'
    return points, actual, original_rows


def full_fg_groups(foreground, affinity, endpoints):
    # Identical signed union order/barriers as frozen60; only active mask differs.
    active = foreground > 0
    parent = np.arange(len(active))
    members = {int(i): {int(i)} for i in np.flatnonzero(active)}
    barriers = {i: set() for i in members}
    pair_active = active[endpoints[:, 0]] & active[endpoints[:, 1]]
    negative = np.flatnonzero(pair_active & (affinity <= 0))
    positive = np.flatnonzero(pair_active & (affinity > 0))
    for index in negative:
        i, j = map(int, endpoints[index])
        barriers[i].add(j)
        barriers[j].add(i)

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = int(parent[i])
        return i

    veto = 0
    for index in positive[np.argsort(-affinity[positive], kind='stable')]:
        i, j = map(int, endpoints[index])
        a, b = root(i), root(j)
        if a == b:
            continue
        if barriers[a] & members[b] or barriers[b] & members[a]:
            veto += 1
            continue
        if len(members[a]) < len(members[b]):
            a, b = b, a
        parent[b] = a
        members[a] |= members.pop(b)
        barriers[a] = (barriers[a] | barriers.pop(b)) - members[a]
    groups = sorted([sorted(g) for g in members.values()], key=lambda x: x[0])
    assert sorted(i for g in groups for i in g) == np.flatnonzero(active).tolist()
    return groups, dict(retained_candidates=int(active.sum()), positive_edges=len(positive), negative_edges=len(negative), vetoed_unions=veto)


def decide(groups, residual, quality, candidate_ids, actual, original_rows):
    decisions = []
    for index, group in enumerate(groups):
        rescue = [i for i in group if residual[i] > 0]
        anchors = [i for i in group if actual[i]]
        item = dict(group_index=index, members=[int(candidate_ids[i]) for i in group],
                    actual_original_rows=[int(original_rows[i]) for i in anchors],
                    anchor_candidate_ids=[int(candidate_ids[i]) for i in anchors],
                    rescue_candidate_ids=[int(candidate_ids[i]) for i in rescue],
                    representative_candidate_id=None, representative_local_index=None)
        if anchors:
            item['decision'] = 'baseline_anchored'
        elif not rescue:
            item['decision'] = 'no_rescue'
        else:
            representative = max(rescue, key=lambda i: (float(quality[i]), -int(candidate_ids[i])))
            item.update(decision='selected', representative_local_index=representative,
                        representative_candidate_id=int(candidate_ids[representative]))
        decisions.append(item)
    return decisions


def append_preserving_baseline(basebytes, baseline, points, decisions, candidate_ids,
                               foreground, residual, quality, raw_name):
    assert basebytes.endswith((b'\n', b'\r'))
    assert baseline
    fields = list(baseline[0])
    basepoints = np.array([[float(row[k]) for k in ('x', 'y', 'z')] for row in baseline])
    tree = cKDTree(basepoints * [1., 1., 4.])
    centers = {tuple(p) for p in basepoints}
    rows, details, skipped = [], [], []
    for decision in decisions:
        if decision['decision'] != 'selected':
            continue
        local = decision['representative_local_index']
        point = tuple(points[local])
        cid = int(candidate_ids[local])
        if point in centers:
            decision['decision'] = 'exact_existing_center'
            skipped.append(dict(candidate_id=cid, reason='exact_existing_center', group_index=decision['group_index']))
            continue
        centers.add(point)
        _, nearest = tree.query(np.array(point) * [1., 1., 4.], workers=1)
        name = f'residual_candidate_{cid:07d}'
        row = dict(baseline[int(nearest)])
        row.update(file=raw_name, name=name, x=point[0], y=point[1], z=point[2])
        rows.append(row)
        decision.update(decision='appended', name=name, borrowed_geometry_baseline_row=int(nearest) + 1)
        details.append(dict(name=name, representative_candidate_id=cid, members=decision['members'],
                            rescue_candidate_ids=decision['rescue_candidate_ids'],
                            representative_foreground_logit=float(foreground[local]),
                            representative_residual_logit=float(residual[local]),
                            representative_quality=float(quality[local]), has_original_member=False,
                            borrowed_geometry_baseline_row=int(nearest) + 1, group_index=decision['group_index']))
    buffer = io.StringIO(newline='')
    csv.DictWriter(buffer, fieldnames=fields, lineterminator='\n').writerows(rows)
    final = basebytes + buffer.getvalue().encode()
    assert final.startswith(basebytes)
    parsed = list(csv.DictReader(io.StringIO(final.decode('utf-8-sig'), newline='')))
    assert parsed[:len(baseline)] == baseline
    assert len({r['name'] for r in parsed}) == len(parsed), 'duplicate output names'
    return final, details, skipped
