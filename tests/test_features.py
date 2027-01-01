"""구역별 차로 방향, 일방통행·경사로 검사."""
import math
import os

import pytest
from shapely.geometry import Polygon, box

from conftest import record
from flowcheck import unreachable
from sites import CASES, SHAPES
from parking_ai import critique, export, verify, zones
from parking_ai.engine import search
from parking_ai.rules import Rules


def test_zones_sample(art):
    site, cores, ramps, kw = CASES["sample"]
    r = Rules(effort="normal", circ_weight=1.0, floors=2, **kw)
    fin = search(site, cores, ramps=ramps, rules=r, log=lambda m: None)
    z = zones.search_zones(site, cores, ramps, [], r, base_total=fin[0]["stats"]["total_legal"])
    assert z is not None
    critique.annotate(fin + [z])
    export.plan_png(z, os.path.join(art, "zones_sample.png"), 0)
    # v1.6 기준 220 은 겹친 구획 1개(장애인 구획 바꾼 뒤 남은 구획이 경형과 겹침)를 센 값이었다 — 검증기로 확인.
    # v1.7 에서 겹침을 고친 뒤 실제 대수는 219. 2026-12-16 경형 채우기 기본 끔 → 208.
    v = verify.check_all(z)
    record("zones_sample", total=z["stats"]["total_legal"], baseline=208, problems=len(v["problems"]))
    assert v["ok"], f"검증 실패 {v['problems'][:5]}"
    assert z["stats"]["total_legal"] >= 208


def test_zones_small_zone_ratio():
    """한 구역이 50대 미만이어도 합친 뒤 확장형 30%·장애인 비율을 지켜야 한다(v1.9 까지 30대 < 33대로 모자랐음)."""
    from parking_ai import verify
    site, cores, ramps, kw = CASES["sample"]
    z = zones.search_zones(site, cores, ramps, [], Rules(effort="normal", circ_weight=1.0, floors=1, **kw))
    assert z is not None and z["rank"][0] == 1
    v = verify.check_all(z)
    record("zones_sample_1f", total=z["stats"]["total_legal"], baseline=106, problems=len(v["problems"]))
    assert v["ok"], f"검증 실패 {v['problems'][:5]}"
    assert z["stats"]["total_legal"] >= 106


def test_oneway_big(art):
    site, cores, ramps, _ = CASES["big"]
    got = {}
    for ang in (60, 45):
        for two in (False, True):
            r = Rules(effort="fast", floors=1, park_angles=(ang,), two_entrances=two, zone_search=False)
            b = search(site, cores, ramps=ramps, rules=r, log=lambda m: None)[0]
            got[(ang, two)] = b["stats"]["total_legal"]
            assert b["stats"]["total_legal"] > 0
            v = verify.check_all(b)
            assert v["ok"], v["problems"][:5]
            if two:
                assert len(b["arrows"]) > 0
                assert not unreachable(b)
            export.plan_png(b, os.path.join(art, f"oneway_{ang}_{'일방' if two else '양방'}.png"), 0)
    record("oneway_big", **{f"{a}_{'일방' if t else '양방'}": v for (a, t), v in got.items()})
    # 전에는 '일방 ≤ 양방'을 확인했으나, 일방 차로가 더 좁아(4.5 < 5.5m) 흐름을 맞춰 배치하면 더 많을 수 있다.
    # 대신 모든 구획을 들어갔다 나올 수 있는지 따로 짠 칸 단위 길찾기로 확인하고, v1.9.2 대수보다 줄지 않는지 본다.
    assert got[(60, True)] >= 274
    assert got[(45, True)] >= 229


@pytest.mark.parametrize("ang,two,base", [(60, False, 173), (60, True, 163), (45, False, 160), (45, True, 146)])
def test_angled_accessible(ang, two, base, art):
    """비스듬한 주차도 장애인 구획·확장형 비율을 지키고, 모든 구획이 앞으로 나갈 수 있는지."""
    # v1.9.2 의 양방 기준 175·164 는 6m 가 안 되는 차로를 마주 본 직각 구획(법규 위반)을 센 값이었다 — 검증기로 확인.
    # v1.9.3 에서 그 구획을 놓지 않게 고친 뒤 실제 대수는 173·160.
    site, cores, ramps, kw = CASES["sample"]
    r = Rules(effort="fast", floors=2, park_angles=(ang,), two_entrances=two, zone_search=False, **kw)
    b = search(site, cores, ramps=ramps, rules=r, log=lambda m: None)[0]
    v = verify.check_all(b)
    name = f"angled_{ang}_{'일방' if two else '양방'}"
    record(name, total=b["stats"]["total_legal"], baseline=base, problems=len(v["problems"]))
    export.plan_png(b, os.path.join(art, name + ".png"), 0)
    assert v["ok"], v["problems"][:5]
    assert not [c for c in b["stats"]["checks"] if not c["ok"]]
    assert not two or not unreachable(b)
    assert sum(s["kind"] == "A" for s in b["stalls_b1"]) > 0
    assert b["stats"]["total_legal"] >= base


@pytest.mark.parametrize("name", list(SHAPES))
def test_shapes(name, art):
    """시험 대지와 다른 모양에서도 1안이 법규를 지키고 기둥 Y 간격이 9.7m 이하인지."""
    site, cores, ramps, obst, base = SHAPES[name]
    r = Rules(effort="fast", floors=2, **({} if ramps else dict(ramp_mode="auto")))
    b = search(site, cores, ramps=ramps, obstacles=obst, rules=r, log=lambda m: None)[0]
    v = verify.check_all(b)
    ys = sorted(b["grid"]["ys"])
    record("shape_" + name, total=b["stats"]["total_legal"], baseline=base, problems=len(v["problems"]),
           yspan=f"최대 {max(q - p for p, q in zip(ys, ys[1:])):.1f}m")
    export.plan_png(b, os.path.join(art, f"shape_{name}.png"), 0)
    assert v["ok"], v["problems"][:5]
    assert b["rank"][0] == 1
    assert max(q - p for p, q in zip(ys, ys[1:])) <= 9.71
    assert b["stats"]["total_legal"] >= base


def test_wall_columns(art):
    """벽 옆 줄 앞 거리를 확인 목록에 알리고, 켜면 그 줄 앞에 기둥이 서는지."""
    site, cores, ramps, _, _ = SHAPES["기운 대지"]
    got = {}
    for on in (False, True):
        r = Rules(effort="fast", floors=2, wall_columns=on, zone_search=False)
        b = next(x for x in search(site, cores, ramps=ramps, rules=r, log=lambda m: None) if x["stats"]["walls"])
        v = verify.check_all(b)
        assert v["ok"], v["problems"][:5]
        fronts = [xr if cut.bounds[0] > xl else xl for (xl, xr), cut in zip(b["layout"].wall_x, b["layout"].wall_cuts)]
        near = [c for c in b["columns"] if any(min(abs(c.bounds[0] - f), abs(c.bounds[2] - f)) < 0.01 for f in fronts)]
        got[on] = (len(near), [c["item"] for c in b["stats"]["checks"]])
        export.plan_png(b, os.path.join(art, f"wall_columns_{int(on)}.png"), 0)
    assert got[False][0] == 0 and "벽 옆 줄 앞 거리" in got[False][1]
    assert got[True][0] >= 2 and "벽 옆 줄 앞 거리" not in got[True][1]


def test_verify_neck():
    """검증기: 경사로 앞 길목이 좁거나 끊기면 잡아내는지."""
    site, cores, ramps, kw = CASES["sample"]
    b = search(site, cores, ramps=ramps, rules=Rules(effort="fast", floors=1, **kw), log=lambda m: None)[0]
    assert verify.check(b)["ok"]
    ap = b["layout"].aprons[0]
    x0, y0, x1, y1 = ap.bounds
    wall = ap.buffer(0.3, join_style=2).difference(ap.buffer(-0.3, join_style=2))
    gap = box((x0 + x1) / 2 - 1, y0 - 1, (x0 + x1) / 2 + 1, y1 + 1)      # 입구 앞을 둘러막고 2m 틈만 남김
    cut = dict(b, drive=b["drive"].difference(wall.difference(gap)))
    assert any("길목" in p or "갈 수 없음" in p for p in verify.check(cut)["problems"])


def test_verify_angled_side_lane():
    """검증기: 비스듬한 배치에서 직각 구획이 6m 가 안 되는 차로를 마주 보면 잡아내는지."""
    site, cores, ramps, kw = CASES["sample"]
    r = Rules(effort="live", floors=1, park_angles=(45,), zone_search=False, **kw)
    b = search(site, cores, ramps=ramps, rules=r, log=lambda m: None)[0]
    lay = b["layout"]
    assert verify.check(b)["ok"]
    ya, yb = lay.Y.aisles[len(lay.Y.aisles) // 2]
    xm = next((a0 + a1) / 2 for ai, a0, a1 in lay.nodes if ai == len(lay.Y.aisles) // 2)
    b["drive"] = box(xm - 10, ya, xm + 10, yb)
    b["stalls_b1"] = [dict(kind="N", poly=box(xm, yb, xm + 2.5, yb + 5.0), into=(0.0, 1.0), row=10 ** 6)]
    assert any("보다 좁음" in p for p in verify.check(b)["problems"])


def test_curved_ramp_radius_check():
    site, cores, _, _ = CASES["big"]
    ri, ro = 4.5, 8.2   # 내변 4.5m → 반경 미달이어야 함
    angs = [i * math.pi / 2 / 12 for i in range(13)]
    pts = [(ri * math.cos(a), ri * math.sin(a)) for a in angs] + [(ro * math.cos(a), ro * math.sin(a)) for a in reversed(angs)]
    curve = Polygon([(x + 10, y + 10) for x, y in pts])
    fin = search(site, cores, ramps=[curve], rules=Rules(effort="fast", floors=2, zone_search=False), log=lambda m: None)
    ramp_checks = [c for c in fin[0]["stats"]["checks"] if c.get("ramp")]
    assert ramp_checks
    assert any(not c["ok"] for c in ramp_checks), ramp_checks


def test_polish_unreachable_ramp():
    """경사로가 어느 차로에도 이어지지 않는 대지도 '보통'(다듬기 포함)에서 멈추지 않고 미충족으로 알려 준다."""
    hexa = Polygon([(36 * math.cos(math.pi / 3 * i), 36 * math.sin(math.pi / 3 * i)) for i in range(6)])
    r = search(hexa, [box(-4, -4, 4, 4)], ramps=[box(-30, -3.5, -8, 3.5)], rules=Rules(zone_search=False), log=lambda m: None)[0]
    assert r["rank"][0] == 0


def test_polish_resume_skips_tried():
    """이어서 다듬을 때 이미 세어 본 배치는 건너뛰고, 점수는 내려가지 않는다."""
    from parking_ai import polish
    s, c, rp, _ = CASES["sample"]
    r0 = search(s, c, ramps=rp, rules=Rules(effort="fast", zone_search=False), log=lambda m: None)[0]
    r1 = polish.polish(r0, 2, 15)
    n1 = len(r1["tried"])
    r2 = polish.polish(r1, 2, 15)
    assert n1 == 15 and len(r2["tried"]) == 30
    assert r2["rank"] >= r1["rank"] >= r0["rank"]
