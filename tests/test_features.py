"""구역별 차로 방향, 일방통행·경사로 검사."""
import math
import os

import pytest
from shapely.geometry import Polygon

from conftest import record
from sites import CASES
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
            export.plan_png(b, os.path.join(art, f"oneway_{ang}_{'일방' if two else '양방'}.png"), 0)
    record("oneway_big", **{f"{a}_{'일방' if t else '양방'}": v for (a, t), v in got.items()})
    # 일방통행은 양방향보다 많을 수 없다(경사로로 되돌아 나올 수 없는 구획을 뺌)
    assert got[(60, True)] <= got[(60, False)]
    assert got[(45, True)] <= got[(45, False)]


@pytest.mark.parametrize("ang,two,base", [(60, False, 175), (60, True, 154), (45, False, 164), (45, True, 144)])
def test_angled_accessible(ang, two, base, art):
    """비스듬한 주차도 장애인 구획·확장형 비율을 지키고, 모든 구획이 앞으로 나갈 수 있는지."""
    site, cores, ramps, kw = CASES["sample"]
    r = Rules(effort="fast", floors=2, park_angles=(ang,), two_entrances=two, zone_search=False, **kw)
    b = search(site, cores, ramps=ramps, rules=r, log=lambda m: None)[0]
    v = verify.check_all(b)
    name = f"angled_{ang}_{'일방' if two else '양방'}"
    record(name, total=b["stats"]["total_legal"], baseline=base, problems=len(v["problems"]))
    export.plan_png(b, os.path.join(art, name + ".png"), 0)
    assert v["ok"], v["problems"][:5]
    assert not [c for c in b["stats"]["checks"] if not c["ok"]]
    assert sum(s["kind"] == "A" for s in b["stalls_b1"]) > 0
    assert b["stats"]["total_legal"] >= base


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
