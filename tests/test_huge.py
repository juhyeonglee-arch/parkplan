"""초대형 대지(6.4만㎡, 코어 10, 경사로 3) 속도·대수 시험. RUN_HUGE=1 일 때만."""
import os
import time

import pytest

from conftest import record
from sites import HUGE_CORES, HUGE_RAMP, HUGE_SITE, MID_CORES, MID_RAMP, MID_SITE
from parking_ai import export, verify
from parking_ai.engine import search
from parking_ai.rules import Rules

pytestmark = pytest.mark.skipif(not os.environ.get("RUN_HUGE"), reason="RUN_HUGE=1 일 때만")


def test_huge(art):
    t = time.time()
    res = search(HUGE_SITE, HUGE_CORES, ramps=HUGE_RAMP, rules=Rules(effort="fast", floors=1), log=lambda m: None)
    total = res[0]["stats"]["total_legal"]
    sec = round(time.time() - t, 1)
    export.plan_png(res[0], os.path.join(art, "huge.png"), 0, title=f"huge: {total}대")
    record("huge", total=total, baseline=2410, sec=sec)
    assert total >= 2410  # v1.7 2395 → v1.8 2414
    assert sec < 900


def test_mid(art):
    """3.2만㎡, 2개 층, 기본 설정: 2.25만㎡ 넘는 대지도 마무리 다듬기를 거치는지."""
    t = time.time()
    res = search(MID_SITE, MID_CORES, ramps=MID_RAMP, rules=Rules(effort="normal", floors=2), log=lambda m: None)
    total = res[0]["stats"]["total_legal"]
    v = verify.check_all(res[0])
    export.plan_png(res[0], os.path.join(art, "mid.png"), 0, title=f"mid: {total}대")
    record("mid", total=total, baseline=2440, problems=len(v["problems"]), sec=round(time.time() - t, 1))
    assert v["ok"], v["problems"][:5]
    assert total >= 2440  # 다듬기 없던 v1.8 2384 → v1.9 2450
