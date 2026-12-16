"""상부 구조(매스 기둥) 반영 — 시안.

실무 흐름: 코어·상부 매스 기둥은 먼저 정해지고, 지하주차장은 그 기둥과 맞춰야 한다.
이 모듈은 상부 기둥(위치·크기를 기둥마다 따로)을 입력받아 네 가지 안을 숫자로 비교한다.

- 주차 최적: 상부 기둥을 무시하고 주차에 가장 좋은 배치(지금 엔진 그대로). 상부 기둥을 겹쳐 충돌을 찾는다.
- 안 A 구획 빼기: 주차 최적 배치에서 상부 기둥이 걸리는 구획만 뺀다. 차로에 걸린 기둥은 차로 너비가 모자라
  그대로 둘 수 없으므로 전이(옮김)가 필요하다고 표시한다.
- 안 B 전이: 충돌하는 상부 기둥을 모두 전이보로 받아 주차 최적 대수를 지킨다. 전이 기둥 수를 낸다.
- 안 C 그리드 조정: 상부 그리드선을 하나씩 조금(기본 ±1.0m) 옮겨 충돌을 줄인다. 기둥 간격은 9.7m 를 넘기지 않는다.
  구조팀에 "어느 줄을 몇 m" 옮겨 달라고 할 근거.
- 상부 그리드 따름: 상부 기둥을 고정 장애물로 넣고 처음부터 다시 배치한다. 매스 아래에는 주차용 기둥을 따로 두지 않는다
  (상부 기둥이 받음). 매스 아래 주차용 기둥을 뺀 자리의 대수 이득은 아직 세지 않는다(보수적인 값).

전이·그리드 조정 여부는 설계자가 정하고, 프로그램은 대수 근거만 낸다.
"""
import math
import os

from shapely import affinity
from shapely.geometry import box
from shapely.strtree import STRtree

SPAN_CAP = 9.7      # 상부 그리드 조정 때 기둥 간격 상한(m) — 구조 스팬 9.7m 수준 유지


def _world_stalls(res):
    fr = res["frame"]
    return [fr.to_world(s["poly"]) for s in res["stalls_b1"]]


def _grid_lines(cols, tol=0.6):
    """기둥 중심을 x, y 로 묶어 그리드선 추정. 반환: (xs, ys, 기둥별 (xi, yi))."""
    cs = [c.centroid for c in cols]

    def cluster(vals):
        order = sorted(range(len(vals)), key=lambda i: vals[i])
        lines, lab = [], [0] * len(vals)
        for i in order:
            if lines and vals[i] - lines[-1][-1] <= tol:
                lines[-1].append(vals[i])
            else:
                lines.append([vals[i]])
            lab[i] = len(lines) - 1
        return [sum(v) / len(v) for v in lines], lab

    xs, lx = cluster([c.x for c in cs])
    ys, ly = cluster([c.y for c in cs])
    return xs, ys, list(zip(lx, ly))


class _Scorer:
    """상부 기둥 한 벌이 주차 배치와 얼마나 부딪히는지."""

    def __init__(self, res):
        fr = res["frame"]
        self.stalls = _world_stalls(res)
        self.tree = STRtree(self.stalls)
        self.drive = fr.to_world(res["drive"])

    def hits(self, col):
        st = [int(i) for i in self.tree.query(col) if self.stalls[i].intersection(col).area > 0.01]
        aisle = self.drive.intersection(col).area > 0.01
        return st, aisle

    def score(self, cols):
        lost, aisle = set(), 0
        for c in cols:
            st, a = self.hits(c)
            lost.update(st)
            aisle += a
        return aisle, lost


def _legal_without(res, drop):
    """구획 일부를 뺀 뒤 법정 대수(검증기로 다시 셈)."""
    from . import verify
    r2 = dict(res)
    r2["stalls_b1"] = [s for i, s in enumerate(res["stalls_b1"]) if i not in drop]
    r2["stalls"] = r2["stalls_b1"]
    v = verify.check_all(r2)
    return v["total_legal"], v["problems"]


def adjust_grid(res, cols, max_shift=1.0, step=0.1, passes=3):
    """상부 그리드선을 하나씩 옮겨(좌표 내림) 차로 충돌 → 잃는 구획 순으로 줄인다."""
    sc = _Scorer(res)
    xs, ys, lab = _grid_lines(cols)
    dx = [0.0] * len(xs)
    dy = [0.0] * len(ys)

    def place(dx_, dy_):
        return [affinity.translate(c, dx_[i], dy_[j]) for c, (i, j) in zip(cols, lab)]

    def cost(dx_, dy_):
        a, lost = sc.score(place(dx_, dy_))
        return a * 1000 + len(lost) + 0.01 * (sum(map(abs, dx_)) + sum(map(abs, dy_)))

    def spans_ok(base, d):
        p = [b + e for b, e in zip(base, d)]
        for k in range(len(p) - 1):
            s0 = base[k + 1] - base[k]
            s1 = p[k + 1] - p[k]
            if s1 <= 1.0 or s1 > max(SPAN_CAP, s0) + 1e-9:
                return False
        return True

    cur = cost(dx, dy)
    n = int(round(max_shift / step))
    cands = [k * step for k in range(-n, n + 1)]
    for _ in range(passes):
        moved = False
        for base, d in ((xs, dx), (ys, dy)):
            for i in range(len(d)):
                keep = d[i]
                best_v, best = cur, keep
                for v in cands:
                    d[i] = v
                    if not spans_ok(base, d):
                        continue
                    c = cost(dx, dy)
                    if c < best_v - 1e-9:
                        best_v, best = c, v
                d[i] = best
                if best != keep:
                    moved = True
                    cur = best_v
        if not moved:
            break
    return dict(xs=xs, ys=ys, dx=[round(v, 2) for v in dx], dy=[round(v, 2) for v in dy], cols=place(dx, dy))


def compare(site, cores, ramps, obstacles, rules, mass, cols, log=print):
    """네 안을 계산. 반환 dict: opt(주차 최적), follow(상부 그리드 따름) 결과와 충돌·안별 대수."""
    from .engine import search
    log("주차 최적 배치(상부 기둥 무시)…")
    opt = search(site, cores, ramps, obstacles, rules, log=lambda m: None)[0]
    log("상부 기둥을 고정 장애물로 넣고 다시 배치…")
    fol = search(site, cores, ramps, list(obstacles) + list(cols), rules, log=lambda m: None)[0]
    # 매스 아래 주차용 기둥은 상부 기둥이 받으므로 뺀다(대수는 그대로 — 보수적)
    fr = fol["frame"]
    under = [m.buffer(0.05) for m in mass]
    keep = [c for c in fol["columns"] if not any(u.contains(fr.to_world(c).centroid) for u in under)]
    fol["columns_removed"] = len(fol["columns"]) - len(keep)
    fol["columns"] = keep

    sc = _Scorer(opt)
    conf = []
    for k, c in enumerate(cols):
        st, aisle = sc.hits(c)
        b = c.bounds
        conf.append(dict(no=k + 1, poly=c, size=f"{b[2] - b[0]:.1f}×{b[3] - b[1]:.1f}", stalls=st, aisle=aisle,
                         kind="차로" if aisle else ("구획" if st else "맞음")))
    opt_n = opt["stats"]["total_legal"]
    lost_a = set(i for c in conf if not c["aisle"] for i in c["stalls"])
    a_n, a_prob = _legal_without(opt, lost_a)
    n_aisle = sum(c["aisle"] for c in conf)
    n_conf = sum(c["kind"] != "맞음" for c in conf)
    log("상부 그리드 조정안 찾기…")
    adj = adjust_grid(opt, cols)
    a2, lost_c = sc.score(adj["cols"])
    c_n, _ = _legal_without(opt, lost_c)
    return dict(opt=opt, follow=fol, conflicts=conf, adjust=adj, lost_a=lost_a, lost_c=lost_c,
                rows=[
                    dict(name="주차 최적(상부 기둥 무시)", total=opt_n, transfer=n_conf, note="상부 기둥과 맞추지 않은 기준값"),
                    dict(name="A. 걸린 구획 빼기", total=a_n, transfer=n_aisle,
                         note=f"구획 {len(lost_a)}면 뺌, 차로에 걸린 {n_aisle}개는 전이 필요"),
                    dict(name="B. 전이보로 옮기기", total=opt_n, transfer=n_conf, note=f"충돌 기둥 {n_conf}개 모두 전이"),
                    dict(name="C. 그리드 조정 요청", total=c_n, transfer=a2,
                         note=f"구획 {len(lost_c)}면 뺌, 남은 차로 충돌 {a2}개"),
                    dict(name="상부 그리드 따라 다시 배치", total=fol["stats"]["total_legal"], transfer=0,
                         note="전이 없음, 매스 아래 주차용 기둥 생략"),
                ])


# ------------------------------------------------------------------ 그림
def _overlay(mass, cols, conflicts=None, lost=None, res=None, moved=None, label=""):
    from .export import BLUE

    def draw(ax, fig, W):
        from matplotlib.patches import Polygon as MPoly
        for m in mass:
            ax.add_patch(MPoly(list(m.exterior.coords), closed=True, fc=BLUE, alpha=0.07, ec="none",
                               zorder=2.5))
            ax.add_patch(MPoly(list(m.exterior.coords), closed=True, fc="none", ec=BLUE, lw=0.9, zorder=2.5))
        if lost and res is not None:
            ws = _world_stalls(res)
            for i in lost:
                ax.add_patch(MPoly(list(ws[i].exterior.coords), closed=True, fc="#d0d0d0", ec="#111", lw=0.7,
                                   hatch="xxxx", zorder=6))
        for k, c in enumerate(cols):
            kind = conflicts[k]["kind"] if conflicts else "맞음"
            ax.add_patch(MPoly(list(c.exterior.coords), closed=True, fc=BLUE, ec="#0d2a73", lw=0.6, zorder=8))
            if kind != "맞음":
                p = c.centroid
                ax.add_patch(__import__("matplotlib.pyplot").pyplot.Circle((p.x, p.y), 1.25, fc="none", ec="#111",
                                                                            lw=1.4 if kind == "차로" else 0.9,
                                                                            ls="-" if kind == "차로" else (0, (2, 1.5)),
                                                                            zorder=9))
                ax.text(p.x + 1.1, p.y + 1.1, str(k + 1), fontsize=6.5, color="#111", fontweight="semibold", zorder=10,
                        bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none"))
        if moved:
            for x0, y0, x1, y1 in moved:
                ax.annotate("", xy=(x1, y1), xytext=(x0, y0), zorder=10,
                            arrowprops=dict(arrowstyle="->", color="#111", lw=0.8))
        fig.text(0.015, 0.058, label, fontsize=7.6, color="#111", va="center")

    return draw


def figures(out, rep, mass, cols):
    from . import export
    os.makedirs(out, exist_ok=True)
    conf = rep["conflicts"]
    rows = {r["name"][:2]: r for r in rep["rows"]}
    opt_n = rep["rows"][0]["total"]
    na = sum(c["kind"] == "차로" for c in conf)
    ns = sum(c["kind"] == "구획" for c in conf)
    paths = []
    p = os.path.join(out, "1_주차최적_충돌.png")
    export.plan_png(rep["opt"], p, 0, title=f"주차 최적 + 상부 기둥 겹쳐 보기 — 충돌 {na + ns}곳",
                    overlay=_overlay(mass, cols, conf, rep["lost_a"], rep["opt"],
                                     label=f"파란 기둥 = 상부 기둥(고정) · 실선 원 = 차로에 걸림 {na}개 · 점선 원 = 구획에 걸림 {ns}개 · "
                                           f"빗금 = 안 A 에서 빠지는 구획 {len(rep['lost_a'])}면 · 옅은 파란 면 = 상부 매스"))
    paths.append(p)
    adj = rep["adjust"]
    xs, ys, lab = _grid_lines(cols)
    mv = []
    for c0, c1 in zip(cols, adj["cols"]):
        a, b = c0.centroid, c1.centroid
        if a.distance(b) > 0.05:
            mv.append((a.x, a.y, b.x, b.y))
    sh = [f"X{i + 1} {v:+.1f}" for i, v in enumerate(adj["dx"]) if v] + [f"Y{j + 1} {v:+.1f}" for j, v in enumerate(adj["dy"]) if v]
    p = os.path.join(out, "2_그리드조정.png")
    export.plan_png(rep["opt"], p, 0, title=f"안 C 그리드 조정 요청 — {rows['C.']['total']}대",
                    overlay=_overlay(mass, adj["cols"], None, rep["lost_c"], rep["opt"], moved=mv,
                                     label="상부 그리드선 옮김(m): " + (", ".join(sh) or "없음") +
                                           f" · 빗금 = 빠지는 구획 {len(rep['lost_c'])}면"))
    paths.append(p)
    p = os.path.join(out, "3_상부그리드_따름.png")
    fol = rep["follow"]
    export.plan_png(fol, p, 0, title=f"상부 그리드 따라 다시 배치 — {fol['stats']['total_legal']}대 (주차 최적 {opt_n}대)",
                    overlay=_overlay(mass, cols, label=f"파란 기둥 = 상부 기둥(고정, 크기 기둥마다 다름) · 매스 아래 주차용 기둥 "
                                                       f"{fol.get('columns_removed', 0)}개 생략"))
    paths.append(p)
    return paths


def table_md(rep):
    opt_n = rep["rows"][0]["total"]
    out = ["| 안 | 법정 대수 | 최적 대비 | 전이 기둥 | 비고 |", "|---|---:|---:|---:|---|"]
    for r in rep["rows"]:
        out.append(f"| {r['name']} | {r['total']} | {r['total'] - opt_n:+d} | {r['transfer']} | {r['note']} |")
    out.append("")
    out.append("| 상부 기둥 | 크기(m) | 충돌 | 걸린 구획 수 |")
    out.append("|---:|---|---|---:|")
    for c in rep["conflicts"]:
        if c["kind"] != "맞음":
            out.append(f"| {c['no']} | {c['size']} | {c['kind']} | {len(c['stalls'])} |")
    return "\n".join(out)


# ------------------------------------------------------------------ 시험용 예시
def sample_upper(cores):
    """예시 대지(examples/예시_대지.dxf 와 같은 좌표)에 올린 가상 상부 매스.
    매스 x 12~44.4, y 12~39, 그리드 8.1 × 9.0m(주차 모듈과 일부러 어긋나게). 외곽 기둥 0.8, 안쪽 0.9m. 코어 자리 기둥은 없음."""
    xs = [12, 20.1, 28.2, 36.3, 44.4]
    ys = [12, 21, 30, 39]
    cols = []
    for i, x in enumerate(xs):
        for j, y in enumerate(ys):
            s = 0.8 if (i in (0, len(xs) - 1) or j in (0, len(ys) - 1)) else 0.9
            c = box(x - s / 2, y - s / 2, x + s / 2, y + s / 2)
            if any(c.intersects(k.buffer(0.3)) for k in cores):
                continue
            cols.append(c)
    mass = [box(xs[0] - 0.4, ys[0] - 0.4, xs[-1] + 0.4, ys[-1] + 0.4)]
    return mass, cols


def write_sample_dxf(path):
    """예시 대지 + 상부 매스·기둥 레이어(mm)."""
    import ezdxf
    from . import io_input
    io_input.write_sample_dxf(path)
    doc = ezdxf.readfile(path)
    for n, c in (("S-상부기둥", 5), ("A-매스", 4)):
        doc.layers.add(n, color=c)
    msp = doc.modelspace()
    cores = [box(20, 20, 28, 30), box(48, 8, 55, 16)]
    mass, cols = sample_upper(cores)
    k = 1000
    for layer, ps in (("A-매스", mass), ("S-상부기둥", cols)):
        for p in ps:
            msp.add_lwpolyline([(x * k, y * k) for x, y in list(p.exterior.coords)[:-1]], close=True,
                               dxfattribs={"layer": layer})
    doc.saveas(path)


def main(argv=None):
    """python -m parking_ai.upper 도면.dxf [--out 폴더] — 도면에 '상부기둥'·'매스' 레이어가 있어야 함."""
    import argparse
    from . import io_input
    from .rules import Rules
    ap = argparse.ArgumentParser(prog="parking_ai.upper")
    ap.add_argument("drawing")
    ap.add_argument("--out")
    ap.add_argument("--floors", type=int, default=1)
    a = ap.parse_args(argv)
    src = io_input.load(a.drawing)
    mapping = {i["name"]: i["role"] for i in src["info"]}
    site, cores, ramps, obs = io_input.pick(src, mapping)
    mass, cols = io_input.pick_upper(src, mapping)
    if not cols:
        raise SystemExit("상부 기둥 레이어(예: S-상부기둥)를 찾지 못했습니다.")
    r = Rules(effort="normal", circ_weight=0, floors=a.floors)
    if not ramps:
        r.ramp_mode = "none"
    rep = compare(site, cores, ramps, obs, r, mass, cols)
    out = a.out or os.path.splitext(a.drawing)[0] + "_상부구조"
    figures(out, rep, mass, cols)
    md = table_md(rep)
    with open(os.path.join(out, "비교표.md"), "w", encoding="utf-8") as f:
        f.write(md + "\n")
    print(md)
    print("저장:", out)


if __name__ == "__main__":
    main()
