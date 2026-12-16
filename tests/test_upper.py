"""상부 구조 기둥 반영(시안): 상부 기둥 고정 입력 · 기둥별 크기 · 충돌 표시 · 안별 대수."""
import os

from conftest import record
from parking_ai import io_input, upper, verify
from parking_ai.rules import Rules


def test_upper_sample(art, tmp_path):
    path = str(tmp_path / "upper.dxf")
    upper.write_sample_dxf(path)
    src = io_input.load(path)
    mapping = {i["name"]: i["role"] for i in src["info"]}
    assert mapping["S-상부기둥"] == "upper_col" and mapping["A-매스"] == "mass"
    site, cores, ramps, obs = io_input.pick(src, mapping)
    mass, cols = io_input.pick_upper(src, mapping)
    assert len(cols) == 16 and len(mass) == 1
    assert {round(c.bounds[2] - c.bounds[0], 1) for c in cols} == {0.8, 0.9}     # 기둥마다 크기 다름
    rep = upper.compare(site, cores, ramps, obs, Rules(effort="normal", circ_weight=0, floors=1), mass, cols,
                        log=lambda m: None)
    upper.figures(os.path.join(art, "upper"), rep, mass, cols)
    tot = {r["name"][:2]: r["total"] for r in rep["rows"]}
    opt = rep["rows"][0]["total"]
    fol = rep["follow"]
    # 상부 그리드를 따른 배치: 검증 통과, 상부 기둥과 겹치는 구획·차로 없음
    v = verify.check_all(fol)
    assert v["ok"], v["problems"][:5]
    fr = fol["frame"]
    for s in fol["stalls_b1"]:
        p = fr.to_world(s["poly"])
        assert all(p.intersection(c).area < 0.01 for c in cols)
    assert all(fr.to_world(fol["drive"]).intersection(c).area < 0.01 for c in cols)
    assert tot["A."] <= opt and tot["C."] <= opt and fol["stats"]["total_legal"] <= opt
    assert any(c["kind"] != "맞음" for c in rep["conflicts"])
    record("upper_sample", opt=opt, a=tot["A."], c=tot["C."], follow=fol["stats"]["total_legal"],
           conflicts=sum(c["kind"] != "맞음" for c in rep["conflicts"]))
