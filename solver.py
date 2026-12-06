"""错种数范围求解：把倒袋过程建模为整数线性规划（MILP）。

模型
----
- 每袋的初始总粒数、初始错种数为已知精确值。
- 第 k 次倒袋从 a_k 倒 n_k 粒到 b_k，其中错种数 x_k 为未知整数，满足：
    0 <= x_k <= n_k                        （倒出的错种不超过倒出的总数）
    x_k <= 倒前 a_k 袋的错种数              （错种不够倒不出）
    n_k - x_k <= 倒前 a_k 袋的好种数        （好种不够也倒不出）
- 各袋各时刻的总粒数完全确定；错种数 = 初始值 + 历次 x_k 的线性组合。
- 补记 = “某步之后某袋错种数 = m” 的等式约束。

对每只袋求最后一步错种数的最小值与最大值（整数解，精确）。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

MAX_BAGS = 12
MAX_OPS = 20


@dataclass
class Op:
    src: int
    dst: int
    amount: int


@dataclass
class Measurement:
    after_step: int  # 0 表示初始状态（任何倒袋之前），k 表示第 k 次倒袋之后
    bag: int
    wrong: int


class Model:
    """一只核对单（bags + ops + measurements）对应的约束模型。"""

    def __init__(self, init_total_wrong, ops, measurements):
        # init_total_wrong: {袋号: (初始总粒数, 初始错种数)}
        self.bags = sorted(init_total_wrong)
        self.init_total = {i: v[0] for i, v in init_total_wrong.items()}
        self.init_wrong = {i: v[1] for i, v in init_total_wrong.items()}
        self.ops = list(ops)
        self.measurements = list(measurements)
        self.T = len(self.ops)
        # totals[袋号][t] = 第 t 步之后该袋总粒数（确定值）
        self.totals = {i: [0] * (self.T + 1) for i in self.bags}
        for i in self.bags:
            self.totals[i][0] = self.init_total[i]
        for k, op in enumerate(self.ops, start=1):
            for i in self.bags:
                self.totals[i][k] = self.totals[i][k - 1]
            self.totals[op.src][k] -= op.amount
            self.totals[op.dst][k] += op.amount

    def total_at(self, bag, step):
        return self.totals[bag][step]

    def _w_coeffs(self, bag, t):
        """w_bag^t = init_wrong[bag] + coeffs · x，返回 coeffs（长度 T）。"""
        c = np.zeros(self.T)
        for k in range(1, t + 1):
            op = self.ops[k - 1]
            if op.dst == bag:
                c[k - 1] += 1.0
            if op.src == bag:
                c[k - 1] -= 1.0
        return c

    def _raw_constraints(self, extra_measurements=()):
        """构造约束的原始部分 (A, lb, ub)：A·x 在 [lb, ub] 之间。

        x 为长度 T 的“各次倒袋错种数”变量。供单目标求解与双副本说明模型复用。
        """
        rows, lb, ub = [], [], []
        for k in range(1, self.T + 1):
            op = self.ops[k - 1]
            a = op.src
            e = np.zeros(self.T)
            e[k - 1] = 1.0
            c = self._w_coeffs(a, k - 1)
            # x_k <= w_a^{k-1}  =>  (e_k - c)·x <= init_wrong[a]
            rows.append(e - c)
            lb.append(-np.inf)
            ub.append(self.init_wrong[a])
            # n_k - x_k <= total_a^{k-1} - w_a^{k-1}
            # => (c - e_k)·x <= total_a^{k-1} - n_k - init_wrong[a]
            rows.append(c - e)
            lb.append(-np.inf)
            ub.append(self.totals[a][k - 1] - op.amount - self.init_wrong[a])
        for m in list(self.measurements) + list(extra_measurements):
            if m.after_step == 0:
                continue  # 初始时点的等式在 _solve 中直接核对
            rows.append(self._w_coeffs(m.bag, m.after_step))
            rhs = float(m.wrong - self.init_wrong[m.bag])
            lb.append(rhs)
            ub.append(rhs)
        return rows, lb, ub

    def _build_constraints(self, extra_measurements=()):
        rows, lb, ub = self._raw_constraints(extra_measurements)
        if not rows:
            return []
        return [LinearConstraint(np.array(rows), np.array(lb), np.array(ub))]

    def _bounds(self):
        lb = np.zeros(self.T)
        ub = np.array([op.amount for op in self.ops], dtype=float)
        return Bounds(lb, ub)

    def _check_step0_measurements(self, extra_measurements=()):
        for m in list(self.measurements) + list(extra_measurements):
            if m.after_step == 0 and m.wrong != self.init_wrong[m.bag]:
                return False
        return True

    def _solve(self, objective, extra_measurements=()):
        """求解 min objective·x。返回 (是否可行, 最优值)。objective 为 None 时仅判可行。"""
        if not self._check_step0_measurements(extra_measurements):
            return False, None
        if self.T == 0:
            return True, 0.0
        c = np.zeros(self.T) if objective is None else objective
        res = milp(
            c=c,
            constraints=self._build_constraints(extra_measurements),
            integrality=np.ones(self.T),
            bounds=self._bounds(),
        )
        if res.status != 0:  # 0=最优；2=不可行；其余按失败处理
            return False, None
        return True, float(res.fun)

    def is_feasible_with(self, measurement):
        """在现有记录基础上追加一条补记，检查是否仍然自洽。"""
        if measurement.wrong < 0:
            return False
        if measurement.wrong > self.total_at(measurement.bag, measurement.after_step):
            return False
        ok, _ = self._solve(None, [measurement])
        return ok

    def bag_range(self, bag):
        """最后一步之后该袋错种数的 (下限, 上限)。"""
        c = self._w_coeffs(bag, self.T)
        ok_lo, v_lo = self._solve(c)
        ok_hi, v_hi = self._solve(-c)
        if not (ok_lo and ok_hi):
            raise RuntimeError("已有记录互相矛盾，模型不可行")
        lo = self.init_wrong[bag] + v_lo
        hi = self.init_wrong[bag] - v_hi
        return int(round(lo)), int(round(hi))


    def explain_bag(self, bag):
        """交班说明：为指定袋找两种都满足整单倒袋与清点记录的分法。

        - 分法 A：该袋最后错种数为 0（没有错种）；
        - 分法 B：该袋最后错种数 >= 1（至少一粒错种）。
        两种分法都满足全部约束，并在“分法不同的倒袋步数”尽可能少的前提下给出。

        返回 dict：
          status: "clean"（已确定干净，上限 0）/ "dirty"（已确定有错，下限 >=1）
                  / "ambiguous"（两种可能都存在，附两种分法）/ "infeasible"
          其余字段随状态给出（见下）。
        """
        if bag not in self.bags:
            return {"bag": bag, "status": "infeasible"}
        lo, hi = self.bag_range(bag)
        if hi == 0:
            return {"bag": bag, "status": "clean", "min_wrong": lo, "max_wrong": hi}
        if lo >= 1:
            return {"bag": bag, "status": "dirty", "min_wrong": lo, "max_wrong": hi}

        if not self._check_step0_measurements():
            return {"bag": bag, "status": "infeasible"}

        T = self.T
        if T == 0:
            # 没有倒袋时错种数是确定值，理论上不会落到这里，稳妥处理
            return {"bag": bag, "status": "infeasible"}

        rows, raw_lb, raw_ub = self._raw_constraints()
        A = np.array(rows) if rows else np.zeros((0, T))
        raw_lb = np.array(raw_lb, dtype=float)
        raw_ub = np.array(raw_ub, dtype=float)
        m_con = A.shape[0]

        # 变量排布：[x_1..x_T | y_1..y_T | z_1..z_T]
        # x = 干净分法（该袋最终 0 错种），y = 有错分法（该袋最终 >=1），z = 分歧指示
        nvar = 3 * T
        M = np.array([op.amount for op in self.ops], dtype=float)  # |x-y| <= amount

        blocks, lb_parts, ub_parts = [], [], []
        # 1) x、y 各自满足整单约束
        blocks.append(np.hstack([A, np.zeros_like(A), np.zeros((m_con, T))]))
        lb_parts.append(raw_lb)
        ub_parts.append(raw_ub)
        blocks.append(np.hstack([np.zeros_like(A), A, np.zeros((m_con, T))]))
        lb_parts.append(raw_lb)
        ub_parts.append(raw_ub)

        # 2) 分歧指示：z_k=0 时 x_k=y_k；z_k=1 时自由
        for k in range(T):
            e = np.zeros(nvar)
            e[k] = 1.0
            e[T + k] = -1.0
            e[2 * T + k] = -M[k]
            blocks.append(e.copy())
            lb_parts.append(-np.inf)
            ub_parts.append(0.0)
            e2 = np.zeros(nvar)
            e2[k] = -1.0
            e2[T + k] = 1.0
            e2[2 * T + k] = -M[k]
            blocks.append(e2)
            lb_parts.append(-np.inf)
            ub_parts.append(0.0)

        # 3) 目标袋最终错种数：w = init_wrong[bag] + c·（x 或 y）
        cbag = self._w_coeffs(bag, T)
        rhs0 = -float(self.init_wrong[bag])
        ex = np.zeros(nvar)
        ex[:T] = cbag
        blocks.append(ex.copy())  # 干净：c·x = -init_wrong → 最终 0
        lb_parts.append(rhs0)
        ub_parts.append(rhs0)
        ey = np.zeros(nvar)
        ey[T:2 * T] = cbag
        blocks.append(ey.copy())  # 有错：c·y >= 1 - init_wrong → 最终 >= 1
        lb_parts.append(1.0 - float(self.init_wrong[bag]))
        ub_parts.append(np.inf)

        C = np.vstack(blocks)
        constraints = [
            LinearConstraint(
                C,
                np.concatenate([np.atleast_1d(np.asarray(p, dtype=float)) for p in lb_parts]),
                np.concatenate([np.atleast_1d(np.asarray(p, dtype=float)) for p in ub_parts]),
            )
        ]
        bounds = Bounds(
            np.zeros(nvar),
            np.concatenate([M, M, np.ones(T)]),
        )
        integrality = np.ones(nvar)  # x、y 为整数；z 为 0/1 指示变量（全部整数）
        objective = np.concatenate([np.zeros(2 * T), np.ones(T)])  # 最小化分歧步数
        res = milp(
            c=objective,
            constraints=constraints,
            integrality=integrality,
            bounds=bounds,
        )
        if res.status != 0:
            return {"bag": bag, "status": "infeasible"}

        sol = res.x
        x_vals = [int(round(v)) for v in sol[:T]]
        y_vals = [int(round(v)) for v in sol[T:2 * T]]
        diff_steps = [k + 1 for k in range(T) if x_vals[k] != y_vals[k]]

        def final_wrong(vals):
            return int(self.init_wrong[bag] + round(float(cbag @ np.array(vals))))

        clean_wrong = final_wrong(x_vals)
        dirty_wrong = final_wrong(y_vals)
        assert clean_wrong == 0 and dirty_wrong >= 1
        assert len(diff_steps) == int(round(float(res.fun)))

        return {
            "bag": bag,
            "status": "ambiguous",
            "min_wrong": lo,
            "max_wrong": hi,
            "min_diff_steps": len(diff_steps),
            "diff_steps": diff_steps,
            "steps": [
                {
                    "step": k + 1,
                    "src": self.ops[k].src,
                    "dst": self.ops[k].dst,
                    "amount": self.ops[k].amount,
                    "clean_wrong": x_vals[k],
                    "dirty_wrong": y_vals[k],
                    "different": x_vals[k] != y_vals[k],
                }
                for k in range(T)
            ],
            "clean_final": clean_wrong,
            "dirty_final": dirty_wrong,
        }


def compute_results(model):
    """各袋当前总粒数与错种数范围，按复查优先级排序（下限高者优先，其次上限高者）。"""
    rows = []
    for bag in model.bags:
        lo, hi = model.bag_range(bag)
        rows.append(
            {
                "bag": bag,
                "total": model.total_at(bag, model.T),
                "min_wrong": lo,
                "max_wrong": hi,
                "releasable": hi == 0,
            }
        )
    rows.sort(key=lambda r: (-r["min_wrong"], -r["max_wrong"], r["bag"]))
    for idx, r in enumerate(rows, start=1):
        r["priority"] = idx
    return rows
