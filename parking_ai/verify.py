"""배치 결과 독립 검증: 엔진이 낸 도형만 보고 법규·겹침을 다시 확인한다.

엔진 내부 계산을 믿지 않고, 최종 도형(구획·기둥·차로·코어·경사로)만으로 다시 센다.
- 구획 크기: 종류별 최소 너비·길이(주차장법 시행규칙 제3조) 이상인지
- 대지 안: 구획이 주차 가능 영역(경계 안 − 코어·장애물·그린 경사로) 안에 있는지
- 겹침: 구획끼리, 구획과 기둥·차로가 겹치지 않는지
- 진입: 구획 앞(짧은 변 하나)이 차로에 닿는지. 비스듬한 구획은 앞에서 차로까지 곧게 나갈 길이 비어 있는지
- 차로 너비: 차로 띠 너비가 주차 각도별 기준 이상인지
- 통행: 경사로 입구에서 폭 3.3m 로 달려 모든 구획 앞까지 갈 수 있는지(길목이 좁거나 끊긴 차로 찾기)
- 비율: 확장형 30%, 장애인 비율, 경형 인정 한도로 법정 대수를 다시 셈
- 이론 상한: 기둥 없는 이상적 직각 모듈(구획 2줄 + 차로 1줄)로 주차 면적을 꽉 채웠을 때 대수
"""
import math

import numpy as np
import shapely
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union

TOL = 0.02          # 길이 허용 오차 m (도형 반올림)
OVL = 0.01          # 겹침 허용 면적 m²


def _sides(poly):
    r = poly.minimum_rotated_rectangle
    xs = list(r.exterior.coords)[:4]
    a = math.dist(xs[0], xs[1])
    b = math.dist(xs[1], xs[2])
    return min(a, b), max(a, b)


def _need(rules, kind):
    return {"N": (rules.stall_w, rules.stall_l), "E": (rules.ext_w, rules.ext_l),
            "C": (rules.compact_w, rules.compact_l), "A": (rules.acc_w, rules.acc_l)}[kind]


def upper_bound(res):
    """이론 상한(층당): 주차 면적 ÷ 이상적 직각 모듈의 대당 면적.
    모듈 = 일반 구획 2줄(5.0m) + 차로 1줄(6.0m), 구획 너비 2.5m → 대당 2.5 × 16 / 2 = 20.0㎡.
    벽·코어·경사로 둘레 손실, 기둥, 연결 차로, 확장형·장애인 구획을 모두 0 으로 본 값이라 실제로는 닿을 수 없다."""
    r = res["rules"]
    per = r.stall_w * (2 * r.stall_l + r.aisle_90) / 2
    return res["stats"]["park_area"] / per, per


def _angled_access(s, i, polys, tree, cols, drive):
    """비스듬한 구획: 앞 변을 나가는 방향으로 밀어 차로까지 가는 길(사다리꼴)이 다른 구획·기둥과 겹치지 않는지."""
    ux, uy = s["into"]
    cs = list(s["poly"].exterior.coords)[:4]
    a, b = sorted(cs, key=lambda p: p[0] * ux + p[1] * uy)[:2]         # 들어가는 방향으로 가장 앞의 두 꼭짓점
    w = math.dist(a, b)
    reach = w * 1.05 + 0.1                                             # 45°일 때 앞 변 뒤쪽 꼭짓점에서 차로까지 = 너비
    sweep = Polygon([a, b, (b[0] - ux * reach, b[1] - uy * reach), (a[0] - ux * reach, a[1] - uy * reach)])
    for p in (a, b):                                                   # 양쪽 모서리에서 곧게 나가면 차로에 닿아야 함
        if not LineString([p, (p[0] - ux * reach, p[1] - uy * reach)]).intersects(drive):
            return False
    path = sweep.difference(drive)                                     # 차로에 닿기 전까지만
    path = max(getattr(path, "geoms", [path]), key=lambda g: g.area) if not path.is_empty else path
    if path.is_empty:
        return True
    if any(j != i and polys[j].intersection(path).area > OVL for j in tree.query(path, predicate="intersects")):
        return False
    return all(c.intersection(path).area <= OVL for c in cols)


def _mouths(res):
    """경사로 입구 변 가운데 점들(프레임 좌표)."""
    lay = res.get("layout")
    if res.get("zone_gate") is not None:                               # 구역 나누기: 합친 안에 적힌 입구
        m = (res.get("ramp") or {}).get("mouth_mid")
        return [m] if m else []
    ramp = getattr(lay, "ramp", None) or {}
    n = len(getattr(lay, "aprons", None) or []) - int(ramp.get("gates") or 0)
    mids = list(ramp.get("mids") or [])
    if not mids and ramp.get("mouth_mid") is not None:
        mids = [ramp["mouth_mid"]]
    return mids[:max(0, n)]


def reach(rules, mouths, sts, drive, width):
    """지름 width 인 원이 경사로 입구 앞에서 차로 안을 굴러 갈 수 없는 구획 번호들과, 막힌 입구 수."""
    if not mouths or not sts:
        return [], 0
    h = width / 2
    # 도형 사이 0.2m 이하 틈은 이어진 바닥으로 봄(작도 틈)
    # 줄일 때는 둥근 모서리(원이 구르는 자리 그대로). 각진 모서리로 줄이면 몇 cm 턱에서도 길이 끊긴 것으로 나옴
    free = drive.buffer(0.1, join_style=2).buffer(-0.1 - h + 0.05)
    parts = [g for g in getattr(free, "geoms", [free]) if not g.is_empty]
    if not parts:
        return list(range(1, len(sts) + 1)), len(mouths)
    near = [set(i for i, g in enumerate(parts) if g.distance(Point(m)) <= h + 0.35) for m in mouths]
    pts = []
    for s in sts:
        ux, uy = s["into"]
        a, b = sorted(list(s["poly"].exterior.coords)[:4], key=lambda p: p[0] * ux + p[1] * uy)[:2]
        pts.append(Point((a[0] + b[0]) / 2, (a[1] + b[1]) / 2))
    dist = np.array([shapely.distance(g, pts) for g in parts])             # 조각 × 구획
    ok = dist <= h + _need(rules, "A")[0] / 2 + 0.3                 # 구획 앞 폭 절반까지 여유
    main = max(range(len(parts)), key=lambda i: int(ok[i].sum()))
    return [int(i) + 1 for i in np.nonzero(~ok[main])[0]], sum(main not in q for q in near)


def check(res, floor=0):
    """한 층 검증. 반환: dict(ok, problems[], counts, legal, ...)"""
    r = res["rules"]
    fr = res["frame"]
    sts = res["stalls_b1"] if floor == 0 else res["stalls"]
    region = fr.region
    probs = []
    polys = np.array([s["poly"] for s in sts], dtype=object)
    n = len(sts)

    # 1. 크기
    for i, s in enumerate(sts):
        w, l = _sides(s["poly"])
        nw, nl = _need(r, s["kind"])
        if w < nw - TOL or l < nl - TOL:
            probs.append(f"구획 {i + 1}({s['kind']}) 크기 {w:.2f}×{l:.2f} < {nw}×{nl}")
        if abs(s["poly"].area - w * l) > 0.05:
            probs.append(f"구획 {i + 1} 직사각형 아님")

    # 2. 대지 안
    if n:
        inside = shapely.covers(region.buffer(TOL), polys)
        for i in np.nonzero(~inside)[0]:
            probs.append(f"구획 {i + 1} 주차 가능 영역 밖")

    # 3. 겹침(구획끼리)
    if n:
        tree = shapely.STRtree(polys)
        a, b = tree.query(polys, predicate="intersects")
        for i, j in zip(a, b):
            if i < j and polys[i].intersection(polys[j]).area > OVL:
                probs.append(f"구획 {i + 1}·{j + 1} 겹침")
    # 기둥·차로와 겹침
    drive = res.get("drive")
    blockers = [("기둥", c) for c in res.get("columns", [])]
    if drive is not None and not drive.is_empty:
        blockers.append(("차로", drive))
    for name, g in blockers:
        if not n:
            break
        hit = shapely.intersects(polys, g)
        for i in np.nonzero(hit)[0]:
            if polys[i].intersection(g).area > OVL:
                probs.append(f"구획 {i + 1}이 {name}와 겹침")

    # 4. 진입: 구획 둘레가 차로에 닿는 길이 ≥ 구획 너비의 절반
    no_access = 0
    lay_ang = res["stats"]["park_angle"]
    if n and drive is not None and not drive.is_empty:
        db = drive.buffer(0.05)
        for i, s in enumerate(sts):
            ux, uy = s["into"]
            if min(abs(ux), abs(uy)) > 1e-3 and lay_ang != 90:
                if not _angled_access(s, i, polys, tree, res.get("columns", []), db):
                    no_access += 1
                    probs.append(f"구획 {i + 1} 앞에서 차로로 나갈 수 없음")
                continue
            touch = s["poly"].exterior.intersection(db).length
            if touch < 0.5 * _need(r, s["kind"])[0]:
                no_access += 1
                probs.append(f"구획 {i + 1} 앞이 차로에 닿지 않음")
            elif lay_ang != 90:                                        # 비스듬한 배치 속 직각 구획: 앞 차로 6m
                cs = list(s["poly"].exterior.coords)[:4]
                a, b = sorted(cs, key=lambda p: p[0] * ux + p[1] * uy)[:2]
                k = r.aisle_90 - 0.05
                lane = Polygon([a, b, (b[0] - ux * k, b[1] - uy * k), (a[0] - ux * k, a[1] - uy * k)])
                if lane.difference(db).area > OVL:
                    probs.append(f"구획 {i + 1}(직각) 앞 차로가 {r.aisle_90:.1f}m 보다 좁음")

    # 4-2. 통행: 경사로 입구 → 구획 앞
    if n and drive is not None and not drive.is_empty:
        far, shut = reach(r, _mouths(res), sts, drive, r.ramp_neck)
        if shut:
            probs.append(f"경사로 입구 {shut}곳에서 차로로 나가는 길목이 {r.ramp_neck:.1f}m 보다 좁음")
        probs += [f"구획 {i} 앞까지 폭 {r.ramp_neck:.1f}m 로 갈 수 없음" for i in far]

    # 5. 차로 너비
    lay = res.get("layout")
    ang = res["stats"]["park_angle"]
    need_a = r.aisle_for(ang)
    aisle_min = None
    if lay is not None and getattr(lay, "Y", None) is not None and lay.Y.aisles:
        aisle_min = min(yb - ya for ya, yb in lay.Y.aisles)
        if aisle_min < need_a - 1e-6:
            probs.append(f"차로 너비 {aisle_min:.2f} < {need_a}")

    # 6. 다시 센 대수와 비율
    cnt = {"N": 0, "E": 0, "C": 0, "A": 0}
    for s in sts:
        cnt[s["kind"]] += 1
    non_c = cnt["N"] + cnt["E"] + cnt["A"]
    phys = non_c + cnt["C"]
    legal = non_c + min(cnt["C"], int(math.floor(r.compact_legal_ratio * phys + 1e-9)))
    return dict(ok=not probs, problems=probs, counts=cnt, physical=phys, legal=legal,
                aisle_min=aisle_min, aisle_need=need_a, no_access=no_access)


def check_all(res):
    """모든 층 검증 + 전체 비율(확장형·장애인)."""
    r = res["rules"]
    floors = res["stats"]["floors"]
    fl = [check(res, 0)] + ([check(res, 1)] * (floors - 1) if floors > 1 else [])
    tot_legal = sum(f["legal"] for f in fl)
    tot_phys = sum(f["physical"] for f in fl)
    ext = sum(f["counts"]["E"] for f in fl)
    acc = sum(f["counts"]["A"] for f in fl)
    probs = [p for f in fl for p in f["problems"]]
    if tot_phys >= r.ext_threshold and ext < r.ext_ratio * tot_phys - 1e-9:
        probs.append(f"확장형 {ext}대 < {r.ext_ratio * 100:.0f}% ({math.ceil(r.ext_ratio * tot_phys)}대)")
    need_acc = math.ceil(r.acc_ratio * tot_legal - 1e-9) if tot_legal >= r.acc_min_total else 0
    if acc < need_acc:
        probs.append(f"장애인 {acc}대 < {need_acc}대")
    ub, per = upper_bound(res)
    return dict(ok=not probs, problems=probs, floors=fl, total_legal=tot_legal, total_physical=tot_phys,
                ext=ext, acc=acc, need_acc=need_acc, upper_bound=ub * floors, ub_per_stall=per,
                ratio=tot_legal / max(ub * floors, 1e-9))
