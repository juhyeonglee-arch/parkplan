"""대수 회귀 시험: 1층, 보통, 동선 가중치 0. 기준보다 적으면 실패.
대수와 함께, 엔진과 따로 만든 검증기(parking_ai.verify)로 최종 도형을 다시 확인한다:
구획 크기·대지 안·겹침(구획·기둥·차로)·차로 진입·차로 너비·확장형·장애인 비율, 다시 센 법정 대수."""
import os
import time

import pytest

from conftest import record
from sites import BASELINE, BASELINE_V16, CASES
from parking_ai import export, verify
from parking_ai.engine import search
from parking_ai.rules import Rules


@pytest.mark.parametrize("name", list(CASES))
def test_bench(name, art):
    site, cores, ramps, kw = CASES[name]
    t = time.time()
    res = search(site, cores, ramps=ramps, rules=Rules(effort="normal", circ_weight=0, floors=1, **kw), log=lambda m: None)
    total = res[0]["stats"]["total_legal"]
    sec = round(time.time() - t, 1)
    export.plan_png(res[0], os.path.join(art, f"bench_{name}.png"), 0, title=f"{name}: {total}대")
    v = verify.check_all(res[0])
    ygap = [c["have"] for c in res[0]["stats"]["checks"] if c["item"] == "기둥 간격(Y)"]
    record(f"bench_{name}", total=total, baseline=BASELINE[name], v16=BASELINE_V16[name], sec=sec,
           verified=v["total_legal"], upper=round(v["upper_bound"], 1), ratio=round(v["ratio"] * 100, 1),
           problems=len(v["problems"]), yspan=(ygap[0] if ygap else ""))
    assert res[0]["stats"]["y_ok"], f"{name}: 기둥 간격(Y) {ygap} > 9.7m"
    assert v["ok"], f"{name}: 검증 실패 {v['problems'][:5]}"
    assert v["total_legal"] == total, f"{name}: 다시 센 법정 대수 {v['total_legal']} ≠ {total}"
    assert total >= BASELINE[name], f"{name}: {total}대 < 기준 {BASELINE[name]}대"
