"""I-717 original exposure, independent extra draws and single-reader padding."""
import random
from collections import Counter

import pytest

from cuneiform.reader import joint_draw as joint, paired_draw


def test_joint_schedule_retains_the_control_and_caps_every_period():
    old, new = joint.ORIGINAL, joint.ADDED
    total = Counter()
    for epoch in range(1, 25):
        control, _ = paired_draw.quotas(old, new, epoch)
        counts = joint.quotas(old, new, epoch)
        assert {p: counts[p] for p in old} == control
        assert sum(control.values()) == 95392 and counts["mb"] == 2316
        assert sum(counts[p] for p in new) == 19324
        assert all(0 < counts[p] <= 3 * n for p, n in (old | new).items())
        total.update(counts)
    assert total.total() == 2753184
    assert joint.quotas(old, new, 1) == dict(
        ur3=39094, ob=15977, mb=2316, nb=18019, na=19986, lb=4663, oakk=3171, ed3=5808, oa=4189, ach=1493)
    with pytest.raises(ValueError, match="inventory"):
        joint.quotas(old, new | {"lb": 3169, "ach": 1016}, 1)
    for epoch in (0, 25):
        with pytest.raises(ValueError, match="epoch"):
            joint.quotas(old, new, epoch)


def test_unpaired_batches_replay_the_control_rows_and_use_only_actual_sizes(monkeypatch):
    def pool(sizes):
        return [dict(period=p, h=32 + i, w=46 + i % 17) for p, n in sizes.items() for i in range(n)]

    monkeypatch.setattr(joint, "ORIGINAL", {"ur3": 64, "mb": 1, "nb": 16})
    monkeypatch.setattr(joint, "ADDED", {"lb": 4, "ed3": 16})
    monkeypatch.setattr(joint, "ORIGINAL_DRAWS", 81)
    monkeypatch.setattr(joint, "ADDED_DRAWS", 20)
    old, new = pool(joint.ORIGINAL), pool(joint.ADDED)
    old[64].update(h=2048, w=1024)
    state = random.getstate()
    plan = joint.plan_epoch(old, new, seed=79, epoch=1)
    assert state == random.getstate()
    assert joint.plan_digest(plan) == "688665c36330f48c1f3dd1558699b0c18c72a3920903b0ee036a803e99ad37ff"
    assert joint.plan_epoch(old, new, seed=80, epoch=1) != plan
    assert joint.plan_epoch(old, new, seed=79, epoch=2) != plan
    assert joint.plan_epoch(old, new, seed=79, epoch=1) == plan
    slots = [s for batch in plan for s in batch.slots]
    assert len(slots) == len({s.seed for s in slots}) == 101
    assert all(s.a == s.b and s.size_a == s.size_b for s in slots)
    control = paired_draw.plan_epoch(old, new, seed=79, epoch=1)
    # Paired plan from before sharing the packing API with I-717.
    assert joint.plan_digest(control) == "73d446cac9f98ce1474f78274c5be2d45c191d2cca1a88c0bc696c36adc49221"
    assert Counter(s.b for s in slots if s.b < 81) == Counter(s.a for batch in control for s in batch.slots)
    # Seven LB draws on four rows, thirteen ED III draws on sixteen rows.
    added = Counter(s.b for s in slots if s.b >= 81)
    assert sorted(added[i] for i in range(81, 85)) == [1, 2, 2, 2]
    assert sum(added[i] == 1 for i in range(85, 101)) == 13
    assert sum(batch.cells > 18000 for batch in plan) == 3
    for batch in plan:
        assert len(batch.slots) == 1 or batch.cells <= 18000
        assert batch.height == max(s.size_b[0] for s in batch.slots)
        assert batch.width == max(s.size_b[1] for s in batch.slots)
    with pytest.raises(ValueError, match="cell budget"):
        joint.plan_epoch(old, new, seed=79, epoch=1, max_cells=0)
    new[0]["w"] = 0
    with pytest.raises(ValueError, match="dimensions"):
        joint.plan_epoch(old, new, seed=79, epoch=1)
