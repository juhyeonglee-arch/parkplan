"""마무리 다듬기: 다 만든 안에서 연결 차로(회차로)와 줄 위치를 조금씩 옮기거나 더하고 빼며, 기둥·장애인 구획까지
넣은 최종 점수가 오르는 것만 받아들인다.

앞 단계는 연결 차로 자리를 6m 간격(+ 코어·경사로 옆)으로만 보고, 기둥 없는 대수로 고른다. 그래서
- 1~2m 만 옮기면 기둥 줄과 맞아 구획이 더 들어가는 자리,
- 기둥 없이는 손해지만 기둥을 넣으면 이득인 자리(연결 차로 옆에 구획이 더 붙음)
를 놓친다. 여기서는 상위 몇 안만 1m 간격으로 다시 보고, 매번 실제 도형(engine.realize)으로 센다.
시간이 아니라 계산 횟수로 끊으므로 어느 컴퓨터에서나 결과가 같다.
"""
import copy

import numpy as np
from shapely.geometry import box

from . import engine as E

STEP = 1.0          # 연결 차로를 옮겨 보는 간격 m
REACH = 9.0         # 지금 자리에서 이만큼 안으로만 옮김 m
SHIFTS = (0.1, -0.1, 0.2, -0.2, 0.4, -0.4, 0.7, -0.7, 1.1, -1.1)      # 줄 전체를 미는 거리 m
SLACK = 6           # 기둥 없는 대수가 이보다 더 줄면 보지 않음


def _add_fine(lay):
    """이웃한 두 차로(또는 차로·경사로 앞마당) 사이를 잇는 짧은 연결 차로를 STEP 간격으로 후보에 더함."""
    if getattr(lay, "fine_first", None) is not None:
        return lay.fine_first           # 이미 더함(다듬은 안을 이어서 다듬을 때)
    Y, la = lay.Y, lay.rules.link_aisle
    minx, miny, maxx, maxy = lay.frame.bounds
    xs = [float(x) for x in np.arange(minx, maxx - la + 1e-9, STEP)]
    goods = E._good_intervals(lay.region, [box(x + E.EPS, miny - 1, x + la - E.EPS, maxy + 1) for x in xs], 1, miny - 1, maxy + 1)
    first = lay.fine_first = len(lay.conn)
    for xl, gi in zip(xs, goods):
        xr = xl + la
        for g0, g1 in gi:
            items = []
            for nid, (ai, a0, a1) in enumerate(lay.nodes):
                ya, yb = Y.aisles[ai]
                if ya >= g0 - E.TOL and yb <= g1 + E.TOL and min(a1, xr) - max(a0, xl) >= 0.9 * la:
                    items.append((ya, yb, nid, False))
            for j, ap in enumerate(lay.apron_bufs):
                b = ap.bounds
                if b[2] < xl or b[0] > xr or b[3] < g0 or b[1] > g1:
                    continue
                ys = [b[1], b[3]] + [y for t in items for y in t[:2]]
                if lay.reaches(j, box(xl, max(g0, min(ys)), xr, min(g1, max(ys)))):
                    items.append((max(b[1], g0), min(b[3], g1), lay.ramp_node + j, True))
            items.sort()
            for p, q in zip(items, items[1:]):
                y0, y1 = min(p[0], q[0]), max(p[1], q[1])
                rm = np.nonzero((lay.s_x < xr - E.TOL) & (lay.s_x + lay.s_e > xl + E.TOL) &
                                (lay.s_ya < y1 - E.TOL) & (lay.s_yb > y0 + E.TOL))[0]
                lay.conn.append([dict(contacts=[t[2] for t in (p, q) if not t[3]], ramp=[t[2] for t in (p, q) if t[3]],
                                      y0=y0, y1=y1, rm=rm, xl=xl, xr=xr)])
    return first


def _moves(lay, S, first):
    """연결 차로 하나 빼기 · 가까이로 옮기기 · 하나 더하기. 기둥 없는 대수가 큰 것부터."""
    forced = set(lay.forced)
    free = [k for k in S if k not in forced]
    out = [[x for x in S if x != k] for k in free]
    for k in free:
        rest = [x for x in S if x != k]
        for j in range(first, len(lay.conn)):
            q = lay.conn[j][0]
            if j not in S and any(abs(q["xl"] - p["xl"]) <= REACH and q["y0"] < p["y1"] and q["y1"] > p["y0"] for p in lay.conn[k]):
                out.append(rest + [j])
    out += [S + [j] for j in range(len(lay.conn)) if lay.conn[j] and j not in S]
    base = lay.score(S)[0]
    scored = [(lay.score(T)[0], T) for T in out]
    scored = [t for t in scored if t[0] >= max(0, base - SLACK)]
    scored.sort(key=lambda t: -t[0])
    return [T for _, T in scored]


def _with_rows(Y, rows, aisles):
    Y2 = copy.copy(Y)
    Y2.rows, Y2.aisles = rows, aisles
    return Y2


def _row_variants(Y, rules):
    """줄 위치를 조금 바꾼 배치들: 전체를 함께 밀기, 줄 하나의 종류(일반↔확장형)를 바꾸고 위나 아래를 그만큼 밀기."""
    def moved(lo, hi, dy, skip=None):
        """lo~hi 사이에 온전히 있는 줄·차로만 dy 만큼 민 사본."""
        rows = [dict(r) for r in Y.rows]
        for i, r in enumerate(rows):
            if i != skip and r["ya"] >= lo - E.TOL and r["yb"] <= hi + E.TOL:
                r["ya"] += dy
                r["yb"] += dy
        return rows, [(a + dy, b + dy) if a >= lo - E.TOL and b <= hi + E.TOL else (a, b) for a, b in Y.aisles]

    for dy in SHIFTS:
        yield _with_rows(Y, *moved(-1e9, 1e9, dy))
    if rules.ext_ratio <= 0 or Y.ang != 90:      # 비스듬한 줄은 종류마다 깊이 계산이 달라 밀기만
        return
    for i, r in enumerate(Y.rows):
        d = (rules.stall_l - rules.ext_l) if r["ext"] else (rules.ext_l - rules.stall_l)
        for up in (True, False):
            rows, aisles = moved(r["yb"], 1e9, d, i) if up else moved(-1e9, r["ya"], -d, i)
            rows[i]["ext"] = not r["ext"]
            if up:
                rows[i]["yb"] += d
            else:
                rows[i]["ya"] -= d
            yield _with_rows(Y, rows, aisles)


def _keys(lay, k):
    """연결 차로를 줄 위치와 무관하게 부르는 이름: 가로 자리 + 잇는 차로들."""
    out = []
    for pc in lay.conn[k]:
        out.append((round(pc["xl"], 3), tuple(sorted(lay.nodes[n][0] for n in pc["contacts"])), tuple(sorted(pc["ramp"]))))
    return tuple(sorted(out))


def _rebuild(lay, Y, S):
    """줄 위치를 바꾼 배치에 같은 연결 차로를 옮겨 놓음. 하나라도 못 옮기면 None."""
    lay2 = E.Layout(lay.frame, lay.rules, Y, lay.P, lay.x0, region=lay.base_region, ramp=lay.ramp)
    for a in ("ramp_w", "ramp_L", "ramp_two", "count_only"):
        if hasattr(lay, a):
            setattr(lay2, a, getattr(lay, a))
    lay2.add_pair_connectors()
    first = _add_fine(lay2)
    index = {}
    for k in range(len(lay2.conn)):
        if lay2.conn[k]:
            index.setdefault(_keys(lay2, k), k)
    S2 = []
    for k in S:
        if k in lay.forced:
            continue
        j = index.get(_keys(lay, k))
        if j is None:
            return None
        S2.append(j)
    return lay2, S2 + list(lay2.forced), first


def _sig(lay, S):
    """줄 위치 + 연결 차로 도형. 같은 배치를 다시 세지 않기 위한 표식."""
    rows = tuple((round(r["ya"], 3), round(r["yb"], 3), int(r["ext"])) for r in lay.Y.rows)
    conn = sorted((round(p["xl"], 3), round(p["y0"], 3), round(p["y1"], 3)) for k in S for p in lay.conn[k])
    return hash((rows, tuple(conn)))


def polish(res, floors, budget, rows_first=False):
    """res 를 다듬은 결과(나아지지 않으면 res 그대로). budget = 실제 도형으로 세어 볼 횟수.
    rows_first: 줄 위치를 먼저, 그리고 연결 차로를 고칠 때마다 다시 봄(아니면 연결 차로가 더 안 나아질 때만).
    대지에 따라 어느 쪽이 나은지 달라 search 가 둘 다 해 본다.
    res["tried"]: 이미 세어 본 배치들. 모두 지금 안보다 낫지 않았으므로(점수는 오르기만 함) 이어서 다듬을 때 건너뜀."""
    lay, full = res["layout"], res["rules"]
    if lay.count < 0 or budget <= 0:
        return res
    key = lambda r: (r["rank"][0], r["stats"]["y_ok"]) + tuple(r["rank"][1:])     # Y 간격 기준은 깨지 않음
    S0 = S = list(lay.S)
    best = key(res)
    first = _add_fine(lay)
    used, rows_done = 0, None
    tried = set(res.get("tried", ()))

    def trial(la, T):
        la.apply(T)
        return E.realize(la, floors, full)

    rows_due = rows_first
    while used < budget:
        better = False
        if rows_due:
            rows_due, pick = False, None
            for Y in _row_variants(lay.Y, full):
                if used >= budget:
                    break
                nb = _rebuild(lay, Y, S)
                if nb is None or nb[0].score(nb[1])[0] < max(0, lay.score(S)[0] - SLACK):
                    continue
                g = _sig(*nb[:2])
                if g in tried:
                    continue
                tried.add(g)
                used += 1
                k = key(trial(nb[0], nb[1]))
                if k > best:
                    pick, best = nb, k
            if pick:
                lay, S, first = pick
                rows_due = True
                continue
            rows_done = (id(lay), tuple(S))
        for T in _moves(lay, S, first):
            if used >= budget:
                break
            g = _sig(lay, T)
            if g in tried:
                continue
            tried.add(g)
            used += 1
            k = key(trial(lay, T))
            if k > best:
                S, best, better = T, k, True
                break
        if better:
            rows_due = rows_first
        elif rows_done != (id(lay), tuple(S)):
            rows_due = True
        else:
            break
    lay.apply(S)
    if lay is res["layout"] and S is S0:
        res["tried"] = tried
        return res
    out = E.realize(lay, floors, full)
    out["stats"]["walls"] = res["stats"].get("walls", [])
    out["tried"] = tried
    return out
