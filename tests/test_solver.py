"""求解器单元测试：手算可验证的场景。"""
import itertools
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from solver import Measurement, Model, Op, compute_results


def make(bags, ops=(), ms=()):
    return Model(
        bags,
        [Op(*o) for o in ops],
        [Measurement(*m) for m in ms],
    )


def brute_feasible_vectors(model):
    """独立于 MILP：逐步模拟，枚举所有满足倒袋约束的错种分配向量。"""
    out = []
    ranges = [range(op.amount + 1) for op in model.ops]
    for vec in itertools.product(*ranges):
        wrong = {b: model.init_wrong[b] for b in model.bags}
        total = {b: model.init_total[b] for b in model.bags}
        snapshots = {0: dict(wrong)}
        ok = True
        for k, op in enumerate(model.ops, start=1):
            xk = vec[k - 1]
            if xk > wrong[op.src] or (op.amount - xk) > (total[op.src] - wrong[op.src]):
                ok = False
                break
            wrong[op.src] -= xk
            wrong[op.dst] += xk
            total[op.src] -= op.amount
            total[op.dst] += op.amount
            snapshots[k] = dict(wrong)
        if not ok:
            continue
        if any(snapshots[m.after_step][m.bag] != m.wrong for m in model.measurements):
            continue
        out.append((vec, dict(wrong)))
    return out


def test_split_then_merge_deterministic():
    # 先分后合：1号袋分两次各50粒入2、3号，再全部合入4号。
    # 全部倒空时错种随袋走，结果应完全确定。
    m = make(
        {1: (100, 10), 2: (0, 0), 3: (0, 0), 4: (0, 0)},
        [(1, 2, 50), (1, 3, 50), (2, 4, 50), (3, 4, 50)],
    )
    assert m.bag_range(1) == (0, 0)
    assert m.bag_range(2) == (0, 0)
    assert m.bag_range(3) == (0, 0)
    assert m.bag_range(4) == (10, 10)
    res = {r["bag"]: r for r in compute_results(m)}
    assert res[4]["priority"] == 1  # 嫌疑最大，优先复查
    assert res[1]["releasable"] and not res[4]["releasable"]


def test_partial_pour_ranges():
    # 1号袋 100 粒含 10 错种，倒 30 粒到 2 号：错种可全部过去也可一颗没去。
    m = make({1: (100, 10), 2: (0, 0)}, [(1, 2, 30)])
    assert m.bag_range(1) == (0, 10)
    assert m.bag_range(2) == (0, 10)


def test_chain_ranges():
    # 1号 10 粒含 5 错种；倒 6 粒到 2 号（至少带走 1 错种），再倒 3 粒到 3 号。
    m = make({1: (10, 5), 2: (0, 0), 3: (0, 0)}, [(1, 2, 6), (2, 3, 3)])
    assert m.bag_range(1) == (0, 4)
    assert m.bag_range(2) == (0, 3)
    assert m.bag_range(3) == (0, 3)


def test_measurement_narrows_to_exact():
    m = make({1: (100, 10), 2: (0, 0)}, [(1, 2, 30)], [(1, 1, 0)])
    assert m.bag_range(1) == (0, 0)  # 1 号确认无错种 → 可放行
    assert m.bag_range(2) == (10, 10)  # 错种全部在 2 号


def test_conflict_rejected():
    m = make({1: (100, 10), 2: (0, 0)}, [(1, 2, 30)], [(1, 1, 0)])
    # 与已接受的补记矛盾：2 号必然是 10，不可能是 3
    assert not m.is_feasible_with(Measurement(1, 2, 3))
    # 一致的补记可接受
    assert m.is_feasible_with(Measurement(1, 2, 10))


def test_conflict_with_initial_data():
    m = make({1: (100, 10), 2: (0, 0)}, [(1, 2, 30)])
    # 初始时点错种数必须等于登记值
    assert not m.is_feasible_with(Measurement(0, 1, 5))
    assert m.is_feasible_with(Measurement(0, 1, 10))


def test_impossible_value_rejected():
    m = make({1: (100, 10), 2: (0, 0)}, [(1, 2, 30)])
    assert not m.is_feasible_with(Measurement(1, 2, 31))  # 超过该袋当时总粒数
    assert not m.is_feasible_with(Measurement(1, 2, 11))  # 超过错种总量
    assert not m.is_feasible_with(Measurement(1, 2, -1))


def test_no_ops():
    m = make({1: (10, 3), 2: (5, 0)})
    assert m.bag_range(1) == (3, 3)
    assert m.bag_range(2) == (0, 0)
    assert not m.is_feasible_with(Measurement(0, 1, 2))
    assert m.is_feasible_with(Measurement(0, 1, 3))


def test_totals_tracking():
    m = make({1: (100, 10), 2: (0, 0), 3: (20, 1)}, [(1, 2, 30), (2, 3, 10)])
    assert m.total_at(1, 2) == 70
    assert m.total_at(2, 2) == 20
    assert m.total_at(3, 2) == 30


def test_priority_ordering():
    # 下限高者优先；下限相同比上限。
    m = make(
        {1: (50, 6), 2: (50, 4), 3: (0, 0)},
        [(1, 3, 20), (2, 3, 20)],
    )
    rows = compute_results(m)
    # 1 号下限 0、上限 6；2 号下限 0、上限 4；3 号上限 10
    by_bag = {r["bag"]: r for r in rows}
    assert by_bag[3]["priority"] == 1  # 上限最高（下限并列 0 时比上限）
    assert by_bag[1]["priority"] == 2
    assert by_bag[2]["priority"] == 3


# ---------------- 交班说明（explain_bag） ----------------

def test_explain_determined_clean_and_dirty():
    # 补记后 1 号确定干净、2 号确定有错：直接给结论，不构造两种分法
    m = make({1: (100, 10), 2: (0, 0)}, [(1, 2, 30)], [(1, 1, 0)])
    c = m.explain_bag(1)
    assert c["status"] == "clean" and c["max_wrong"] == 0
    assert "steps" not in c
    d = m.explain_bag(2)
    assert d["status"] == "dirty" and d["min_wrong"] >= 1
    assert "steps" not in d


def test_explain_no_ops_uses_initials():
    # 没有倒袋：错种数由初始登记确定，干净/有错直接下结论
    m = make({1: (10, 3), 2: (5, 0)})
    assert m.explain_bag(1)["status"] == "dirty"
    assert m.explain_bag(2)["status"] == "clean"


def test_explain_minimal_diff_one_step():
    # 单步部分倒袋：2 号可干净（倒 0 错种）也可有错（倒 ≥1），最少分歧 1 步
    m = make({1: (100, 10), 2: (0, 0)}, [(1, 2, 30)])
    e = m.explain_bag(2)
    assert e["status"] == "ambiguous"
    assert e["clean_final"] == 0 and e["dirty_final"] >= 1
    assert e["min_diff_steps"] == 1 and e["diff_steps"] == [1]
    assert len(e["steps"]) == 1 and e["steps"][0]["different"] is True
    # 两种分法给出的错种数都在可行域 0..30 内
    assert 0 <= e["steps"][0]["clean_wrong"] <= 30
    assert 0 <= e["steps"][0]["dirty_wrong"] <= 30
    # 与独立枚举一致
    feas = brute_feasible_vectors(m)
    vectors = {v for v, _ in feas}
    assert (e["steps"][0]["clean_wrong"],) in vectors
    assert (e["steps"][0]["dirty_wrong"],) in vectors


def test_explain_minimal_diff_two_steps_matches_bruteforce():
    # 经穷举确认的场景：3 号干净/有错翻转至少需要 2 个步骤不同
    bags = {1: (2, 1), 2: (2, 1), 3: (2, 0)}
    ops = [(1, 2, 1), (1, 3, 1), (2, 1, 1)]
    m = make(bags, ops)
    e = m.explain_bag(3)
    assert e["status"] == "ambiguous"
    assert e["min_diff_steps"] == 2
    assert e["diff_steps"] == [1, 2]
    # 独立暴力枚举复核最少分歧
    feas = brute_feasible_vectors(m)
    clean = [v for v, w in feas if w[3] == 0]
    dirty = [v for v, w in feas if w[3] >= 1]
    assert clean and dirty
    brute_min = min(
        sum(a != b for a, b in zip(c, d)) for c in clean for d in dirty
    )
    assert brute_min == 2
    # MILP 给出的两条向量本身都可行，且结论正确
    xv = tuple(s["clean_wrong"] for s in e["steps"])
    yv = tuple(s["dirty_wrong"] for s in e["steps"])
    final = {v: w for v, w in feas}
    assert final[xv][3] == 0 and final[yv][3] >= 1
    assert sum(a != b for a, b in zip(xv, yv)) == 2


def test_explain_respects_measurements():
    # 补记固定第 1 次倒走 2 粒错种；第 2 次是部分倒袋，1 号最终错种仍有两种可能
    m = make(
        {1: (10, 5), 2: (0, 0)},
        [(1, 2, 4), (1, 2, 3)],
        [(1, 1, 3)],  # 第 1 步后 1 号还剩 3 错种 → 第 1 次倒走 2 粒错种
    )
    e = m.explain_bag(1)
    assert e["status"] == "ambiguous"
    assert e["steps"][0]["clean_wrong"] == e["steps"][0]["dirty_wrong"] == 2
    feas = brute_feasible_vectors(m)
    vectors = {v for v, _ in feas}
    assert tuple(s["clean_wrong"] for s in e["steps"]) in vectors
    assert tuple(s["dirty_wrong"] for s in e["steps"]) in vectors
    # 第 1 步被补记锁死，只有第 2 步可以分歧
    assert e["diff_steps"] == [2]
    assert e["clean_final"] == 0 and e["dirty_final"] >= 1


def test_explain_unknown_bag():
    m = make({1: (10, 1)})
    assert m.explain_bag(99)["status"] == "infeasible"
