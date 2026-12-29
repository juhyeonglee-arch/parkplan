"""줄·차로 쌓기를 동적계획법(DP)으로.

예전 방식은 [주차줄 | 차로 | 주차줄] 모듈을 같은 간격으로 반복해 쌓았다. 그러면 코어가 모듈보다 깊을 때
(예: 코어 13.7m > 두 줄 10.4m) 차로가 코어에 막히고, 대지 끝에서 남는 폭을 쓸 수 없다.

여기서는 y 방향(차로와 수직)을 h(0.1~0.2m) 간격으로 나누고, 아래에서 위로 다음 단위를 고르는
1차원 배낭 문제로 푼다 (Zhang·Li·Yu, CAADRIA 2023 의 '줄 종류 정수 배낭'을 비정형 대지·코어에 맞게 DP 로).
  - D(t1,t2): [줄 t1 (앞이 위) | 차로 | 줄 t2 (앞이 아래)]  양쪽 주차 차로
  - S_up(t):  [줄 t (앞이 위) | 차로]                          한쪽 주차 차로(차로가 위)
  - S_dn(t):  [차로 | 줄 t (앞이 아래)]                         한쪽 주차 차로(차로가 아래)
  - G:        빈 띠 h
  t ∈ {일반, 확장}. 값 = 그 높이에서 대지·코어를 피해 구획이 들어가고, 앞이 차로(막히지 않은 구간)에 닿는 구획 수.
확장형 비율은 라그랑주 승수 λ 로: 점수 = 구획 수 + λ·(확장 − 비율 × 구획 수). λ 를 이분 탐색해 비율을 맞춘다.
기둥은 줄의 차로 쪽 끝에 서므로, 등을 맞댄 줄 사이가 벌어지면 기둥 Y 간격이 넓어진다. span_y_max(9.7m)를 넘는 쌓기는 뺀다.
차로끼리의 연결(세로 연결 차로)은 그 다음 단계(Layout.solve)가 정한다.
"""
import math

import numpy as np
from shapely.geometry import box

from . import engine as E

TOL = 1e-6


def _count(ivs, W):
    return sum(int(math.floor((b - a) / W + 1e-7)) for a, b in ivs)


def _inter(A, B):
    out = []
    i = j = 0
    while i < len(A) and j < len(B):
        lo, hi = max(A[i][0], B[j][0]), min(A[i][1], B[j][1])
        if hi > lo + TOL:
            out.append((lo, hi))
        if A[i][1] < B[j][1]:
            i += 1
        else:
            j += 1
    return out


class DPY:
    """YLayout 과 같은 모양(rows, aisles)을 내는 DP 결과."""

    def __init__(self, frame, rules, ang, rows, aisles, tag):
        self.frame, self.rules, self.ang = frame, rules, ang
        self.mask, self.y0 = tag, 0.0
        self.aisle_w = rules.aisle_for(ang)
        self.rows, self.aisles = rows, aisles

    solve_bands = E.YLayout.solve_bands


def _tables(frame, rules, region, h):
    minx, miny, maxx, maxy = frame.bounds
    lo, hi = minx - 1, maxx + 1
    a = rules.aisle_for(90)
    N = int(math.ceil((maxy - miny) / h)) + 1
    ys = miny + np.arange(N) * h
    depth = {"N": rules.stall_l, "E": rules.ext_l}
    tabs = {}
    for key, d in (("N", depth["N"]), ("E", depth["E"]), ("A", a)):
        boxes = [box(lo, y + E.EPS, hi, y + d - E.EPS) for y in ys]
        g = E._good_intervals(region, boxes, 0, lo, hi)
        if key == "A":
            g = [[iv for iv in gi if iv[1] - iv[0] >= rules.stall_w] for gi in g]
        tabs[key] = g
    return ys, tabs, depth, a


def _stack(seq, ys, depth, na, st, h):
    """고른 단위들을 줄·차로 목록으로."""
    rows, aisles = [], []
    ri = 0
    for i, (kind, t1, t2, H) in seq:
        y = ys[0] + i * h
        if kind in ("D", "U"):
            d = st(depth[t1]) * h
            rows.append(dict(ya=y, yb=y + d, front=+1, aisle=len(aisles), ext=t1 == "E", ri=ri)); ri += 1
            y += d
        aisles.append((y, y + na * h))
        y += na * h
        if kind in ("D", "L"):
            t = t2
            d = st(depth[t]) * h
            rows.append(dict(ya=y, yb=y + d, front=-1, aisle=len(aisles) - 1, ext=t == "E", ri=ri)); ri += 1
    return rows, aisles


def solve(frame, rules, pre, lam, tilt=0.0):
    """아래에서 위로 쌓는 DP. '차로를 건너는 방향 기둥 간격(중심 간) ≤ span_y_max' 를 넘는 쌓기는 만들지 않는다.

    기둥은 줄의 차로 쪽 끝에 서므로, 등을 맞댄 두 줄의 앞 끝 사이(두 줄 깊이 + 빈 띠 − 기둥 깊이)가 간격이 된다.
    그래서 상태에 '마지막 기둥 줄에서 지금 자리까지 거리'(칸 수)를 더한다. −1 = 아직 기둥 없음, FAR = 더는 줄을 못 둠.
    tilt: λ 를 아래에서 위로 이 비율만큼 키움. 같으면 여러 줄이 한꺼번에 확장형으로 바뀌어 비율이 32% → 52% 로 건너뛰는 대지가 있음."""
    ys, T, depth, a, h, memo = pre
    N = len(ys)
    st = lambda d: int(round(d / h))
    na = st(a)
    Wd = {"N": rules.stall_w, "E": rules.ext_w}
    r = rules.ext_ratio
    half = rules.column_inset + rules.column_d / 2          # 줄 앞 끝에서 기둥 중심까지

    def rowval(t, i_row, i_aisle):
        if i_row >= N or i_aisle >= N:
            return 0
        k = (t, i_row, i_aisle)
        if k not in memo:
            memo[k] = _count(_inter(T[t][i_row], T["A"][i_aisle]), Wd[t])
        return memo[k]

    FAR = 10 ** 6
    reach = lambda tail, first: tail < 0 or (tail < FAR and (tail + first) * h - 2 * half <= rules.span_y_max + 1e-6)
    over = na + st(2 * half)                                # 기둥이 차로 건너편에 있을 때(한쪽 주차 차로)
    dmin = min(st(d) for d in depth.values())
    units = []                                              # (종류, t1, t2, 높이, 첫 기둥까지, 마지막 기둥 뒤)
    for t1 in ("N", "E"):
        for t2 in ("N", "E"):
            units.append(("D", t1, t2, st(depth[t1]) + na + st(depth[t2]), st(depth[t1]), st(depth[t2])))
        units.append(("U", t1, None, st(depth[t1]) + na, st(depth[t1]), over))
        units.append(("L", None, t1, na + st(depth[t1]), over, st(depth[t1])))
    best = [dict() for _ in range(N + 1)]                   # best[i][tail] = (값, 앞 자리, 앞 tail, 단위, 구획 수, 확장 수)
    best[0][-1] = (0.0, None, None, None, 0, 0)

    def put(j, tail, rec):
        if tail not in best[j] or rec[0] > best[j][tail][0] + 1e-9:
            best[j][tail] = rec

    for i in range(N + 1):
        for tail, (v0, _, _, _, n0, e0) in list(best[i].items()):
            if i + 1 <= N:
                t_ = tail if tail < 0 or tail >= FAR else tail + 1
                if t_ >= 0 and not reach(t_, dmin):
                    t_ = FAR
                put(i + 1, t_, (v0 - 1e-3 * (1.0 + 2.0 * abs(i - N / 2) / max(N, 1)), i, tail, None, n0, e0))
            for u in units:
                kind, t1, t2, H, first, last = u
                j = i + H
                if j > N or not reach(tail, first):
                    continue
                n = e = 0
                if t1 is not None:
                    k = rowval(t1, i, i + st(depth[t1]))
                    n += k
                    e += k if t1 == "E" else 0
                if t2 is not None:
                    ia = i + (st(depth[t1]) if t1 is not None else 0)
                    k = rowval(t2, ia + na, ia)
                    n += k
                    e += k if t2 == "E" else 0
                if n:
                    put(j, last, (v0 + n + lam * (1 + tilt * i / N) * (e - r * n), i, tail, u, n0 + n, e0 + e))
    tail = max(best[N], key=lambda t: best[N][t][0])
    n_tot, e_tot = best[N][tail][4:]
    seq, j = [], N
    while j > 0:
        _, i, prev, u, _, _ = best[j][tail]
        if u is not None:
            seq.append((i, u[:4]))
        j, tail = i, prev
    seq.reverse()
    return _stack(seq, ys, depth, na, st, h) + (n_tot, e_tot)


def dp_layout(frame, rules, region, fixed_ramp=None, margin=0.03, tag="dp", tilt=0.0):
    """확장형 비율(+여유)을 맞추는 가장 작은 λ 로 DP. 반환 DPY."""
    reg = region
    if fixed_ramp is not None and fixed_ramp.get("aprons"):
        from shapely.ops import unary_union
        reg = region.difference(unary_union(fixed_ramp["aprons"]))
    target = rules.ext_ratio + margin if rules.ext_ratio > 0 else 0

    minx, miny, maxx, maxy = frame.bounds
    h = 0.1 if (maxy - miny) < 90 else 0.2
    pre = _tables(frame, rules, reg, h) + (h, {})          # 마지막은 줄마다 센 구획 수(λ 와 무관)를 기억하는 곳

    def run(lam):
        return solve(frame, rules, pre, lam, tilt)

    rows, aisles, n, e = run(0.0)
    if target > 0 and n >= rules.ext_threshold and e < target * n:
        lo, hi = 0.01, 4.0          # 비율은 λ 0.05~0.2 에서 크게 바뀌므로 배수로 나눠 찾음
        best = run(hi)
        for _ in range(8):
            mid = math.sqrt(lo * hi)
            res = run(mid)
            if res[3] >= target * res[2]:
                hi, best = mid, res
            else:
                lo = mid
        rows, aisles, n, e = best
    return DPY(frame, rules, 90, rows, aisles, tag)
