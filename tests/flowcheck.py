"""일방통행 독립 확인: 차로를 0.5m 칸으로 나눠, 경사로에서 들어와 대고 다시 나갈 수 있는지 칸 단위로 따라가 봄.

프로그램의 oneway.limits(연결점 계산)를 쓰지 않는다. 차로 안에서는 구획이 기운 쪽으로만, 연결 차로·앞마당에서는 양쪽으로 움직인다."""
import numpy as np
import shapely
from shapely.geometry import box
from shapely.ops import unary_union

CELL = 0.5


def _reach(seed, right, left, up, down):
    """seed 에서 시작해 허용된 방향으로만 퍼진 칸. right[i, j]: (i, j) 에서 x+ 로 갈 수 있음."""
    seen = seed.copy()
    while True:
        new = seen.copy()
        new[1:] |= seen[:-1] & right[:-1]
        new[:-1] |= seen[1:] & left[1:]
        new[:, 1:] |= seen[:, :-1] & up[:, :-1]
        new[:, :-1] |= seen[:, 1:] & down[:, 1:]
        if (new == seen).all():
            return seen
        seen = new


def unreachable(res):
    """들어가거나 나갈 수 없는 비스듬한 구획 번호들(B1)."""
    lay = res["layout"]
    minx, miny, maxx, maxy = lay.frame.bounds
    xs, ys = np.arange(minx + CELL / 2, maxx, CELL), np.arange(miny + CELL / 2, maxy, CELL)
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    free = shapely.contains_xy(res["drive"], gx, gy)
    ramp = shapely.contains_xy(unary_union(lay.aprons), gx, gy)
    both = ramp | shapely.contains_xy(unary_union([box(p["xl"], p["y0"], p["xr"], p["y1"]) for k in lay.S for p in lay.conn[k]]), gx, gy)
    d = np.zeros_like(gx)
    for ai, (ya, yb) in enumerate(lay.Y.aisles):
        d[(gy > ya) & (gy < yb)] = 1 if ai % 2 == 0 else -1        # 짝수 차로는 +x 로 기운 구획
    ok = np.zeros_like(free)
    ok[:-1] = free[:-1] & free[1:]
    pair = np.zeros_like(free)
    pair[:-1] = both[:-1] & both[1:]
    right = ok & (pair | (d > 0))                                  # i → i+1
    left = np.zeros_like(free)
    left[1:] = ok[:-1] & (pair[:-1] | (d[:-1] < 0))                # i → i-1
    up, down = np.zeros_like(free), np.zeros_like(free)
    up[:, :-1] = free[:, :-1] & free[:, 1:]
    down[:, 1:] = up[:, :-1]
    come = _reach(ramp & free, right, left, up, down)
    # 나가기: 길을 거꾸로 밟음
    rr, rl = np.zeros_like(free), np.zeros_like(free)
    rr[:-1], rl[1:] = left[1:], right[:-1]
    leave = _reach(ramp & free, rr, rl, up, down)
    bad = []
    rows = lay.Y.rows
    for i, s in enumerate(res["stalls_b1"]):
        if s["row"] >= len(rows):
            continue
        ya, yb = lay.Y.aisles[rows[s["row"]]["aisle"]]
        near = (np.abs(gx - s["poly"].centroid.x) <= s["W"] + 1.0) & (gy > ya) & (gy < yb)
        if not (come & near).any() or not (leave & near).any():
            bad.append(i + 1)
    return bad
