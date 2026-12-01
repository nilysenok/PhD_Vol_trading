"""UPR10: регистрация до счёта и автомат лестниц клетки (как `upr8.lad`). Измерение (FEAT, TREES, LEAVES, MIN) идёт от простого к более простому до первого не прошедшего (50);
затем сочетание лучших принятых ступеней разных измерений (C1, C2). Каждая ступень: ряд dev (3 зерна) → (42) против базы → устойчивость → сложность → решение.
Решение клетки пишется один раз (`decisions_<CELL>.json`), ряд не перезаписывается. full / 2022–2025 — только для принятой (просмотр)."""
from __future__ import annotations

import json
from dataclasses import asdict, replace
from pathlib import Path

from models_v2.gl3v.common import reestr
from models_v2.gl3v.stat import core
from models_v2.gl3v.t2s4 import reg

from . import evalr as E, gbm, spec as S

COMBO = ("C1", "C2")
MEASURES = ("features", "leaves", "trees")  # меры сложности (43); время — отдельно, справочно


def dec_path(cell: str) -> Path:
    return S.DOCS / f"decisions_{cell}.json"


def merged(cell: str, ks) -> gbm.LCfg:
    up: dict = {}
    for k in ks:
        up.update(S.CAND[cell][k][2])
    return replace(S.BASE[cell], **up)


def params_sha(obj) -> str:
    return reg.sha_obj(asdict(obj) if hasattr(obj, "__dataclass_fields__") else obj)


def ids_of(cell: str) -> list:
    return list(S.CAND[cell]) + list(COMBO)


def register_cell(cell: str) -> list:
    """Регистрация всех ступеней и двух мест под сочетания ДО расчёта (карточка записана; sha карточки — в примечании). Повтор — отказ реестра (дубль пары)."""
    if not S.CARD.exists():
        raise SystemExit("карточка UPR10_CARD.md не записана — регистрация до карточки запрещена")
    h, code, csha, out = S.cell_h(cell), S.code_sha(), S.card_sha()[:16], []
    for k in ids_of(cell):
        obj = merged(cell, [k]) if k in S.CAND[cell] else {"cell": cell, "rule": "сочетание лучших принятых ступеней разных измерений"}
        reestr.register(S.rid(cell, k), S.TEAM, S.CYCLE, "dev", code, params_sha(obj), f"UPR10 {cell} {k}; КЛ базы без изменений ({S.KL[cell]}); карточка {csha}", h=h)
        out.append(S.rid(cell, k))
    return out


def registered(cell: str, k: str) -> bool:
    return any(r["kind"] == "reg" and r["id"] == S.rid(cell, k) and r.get("h") == str(S.cell_h(cell)) for r in reestr.read())


def need_registered(cell: str, k: str) -> None:
    if not registered(cell, k):
        raise SystemExit(f"{S.rid(cell, k)} не зарегистрирована до счёта")


def _paths(cell: str, k: str, stage: str, cfg) -> list:
    return [S.series_path(cell, k, stage, s) for s in cfg.seeds]


def compute_boost(cell: str, k: str, cfg, stage: str) -> list:
    """Ряды по зёрнам (dev | full). Готовый ряд не перезаписывается: при повторе читается."""
    ps = _paths(cell, k, stage, cfg)
    if not all(p.exists() for p in ps):
        gbm.compute(cfg, ps, stage, {"id": S.rid(cell, k), "stage": stage, "code_sha": S.code_sha()})
    return ps


def cand_dev(cell: str, k: str, ks: list) -> dict:
    cfg = merged(cell, ks)
    files = compute_boost(cell, k, cfg, "dev")
    fin = E.cand_frames(files, cell)
    return {"cfg": cfg, "fin": fin, "cx": E.meta_complexity(files[0].with_suffix(".json")), "files": files}


def base_cx(cell: str) -> dict:
    """Сложность и время базы: пересчёт базы (побитно равен её ряду, тест вложения) с замером."""
    files = compute_boost(cell, "B", S.BASE[cell], "dev")
    return {**E.meta_complexity(files[0].with_suffix(".json")), "kl": S.KL[cell]}


def one_step(cell: str, k: str, ks: list, base_fin: list, bcx: dict) -> dict:
    h = S.cell_h(cell)
    need_registered(cell, k)
    r = cand_dev(cell, k, ks)
    cb = E.compare(r["fin"], base_fin, h)
    new = {m: v for m, v in r["cx"].items() if m in bcx and m != "kl"}
    cuts = E.cut_pct({m: v for m, v in new.items() if m in MEASURES}, {m: bcx[m] for m in new if m in MEASURES})
    v = E.verdict(cb, None, cuts)
    rec = {"id": S.rid(cell, k), "steps": ks, "cfg": asdict(r["cfg"]), "kl": S.KL[cell], "cx": r["cx"], "base_cx": bcx, "cuts_pct": cuts, "vs_base": cb, "vs_exact": None, "verdict": v,
           "m17_dev": cb["m17_cand"]}
    reestr.record(S.rid(cell, k), cb["m17_cand"], h=h)
    return rec


def steps_cut(steps: list, cell: str, k: str) -> float:
    return sum(next(x for x in steps if x["id"] == S.rid(cell, k))["cuts_pct"].values())


def run_cell(cell: str) -> dict:
    """Лестница клетки до первого не прошедшего в каждом измерении, затем сочетания."""
    if dec_path(cell).exists():
        raise SystemExit(f"решение {cell} уже записано: {dec_path(cell)}")
    h = S.cell_h(cell)
    base_fin = E.ref_frames(cell, "base")
    bcx, steps, best = base_cx(cell), [], {}
    for dim in S.DIMS.get(cell, ()):
        for k in S.ladder(cell, dim):
            rec = one_step(cell, k, [k], base_fin, bcx)
            rec["dim"] = dim
            steps.append(rec)
            if not rec["verdict"]["accepted"]:
                break
            best[dim] = k
    picks = list(best.values())
    if len(picks) >= 2:
        top2 = sorted(picks, key=lambda k: -steps_cut(steps, cell, k))[:2]
        tries = [("C1", picks)] + ([("C2", top2)] if len(picks) > 2 else [])
        for cid, ks in tries:
            rec = one_step(cell, cid, ks, base_fin, bcx)
            rec["dim"] = "COMBO"
            steps.append(rec)
            if rec["verdict"]["accepted"]:
                break
    acc = [s for s in steps if s["verdict"]["accepted"]]
    win = max(acc, key=lambda s: sum(s["cuts_pct"].values())) if acc else None
    other = {n: E.compare(base_fin, E.ref_frames(cell, n), h) for n in E.REFS[cell] if n != "base"}  # база (потери 3 зёрен) против рекомендованной (геом. среднее зёрен): справочно
    out = {"cell": cell, "h": h, "base_vs_other": other, "base": asdict(S.BASE[cell]), "base_cx": bcx, "steps": steps, "winner": win["id"] if win else None,
           "code_sha": S.code_sha(), "card_sha": S.card_sha(), "ref_files": E.ref_files(cell)}
    S.DOCS.mkdir(parents=True, exist_ok=True)
    dec_path(cell).write_text(json.dumps(out, indent=1, sort_keys=True, default=str, ensure_ascii=False))
    return out


def full_cell(cell: str) -> dict:
    """full и 2022–2025 для победителя (просмотр): М17, потеря, DM p по 2022–2025 отдельной строкой, кризис 2022-02…03. Ряды full — 2017–2025 целиком (матрица full), пишутся с суффиксом `.full.`."""
    d = json.loads(dec_path(cell).read_text())
    if d.get("full"):
        raise SystemExit("full уже записан")
    if not d["winner"]:
        d["full"] = None
    else:
        k, h = d["winner"].split(".")[-1], S.cell_h(cell)
        st = next(s for s in d["steps"] if s["id"] == d["winner"])
        cfg = merged(cell, st["steps"])
        base = E.ref_frames(cell, "base", "full")
        files = compute_boost(cell, k, cfg, "full")
        fin = E.cand_frames(files, cell)
        L = core.pair_losses(fin, base, h, "full")
        d["full"] = E.compare_full(fin, base, h) | {"add": E.compare_add(L, h)}
        for stage in ("dev", "full"):  # геометрическое среднее зёрен — ряд версии для читателей (как F3 / F2f)
            ps = _paths(cell, k, stage, cfg)
            if not S.av_path(cell, k, stage).exists():
                gbm.write_av(ps, S.av_path(cell, k, stage))
    dec_path(cell).write_text(json.dumps(d, indent=1, sort_keys=True, default=str, ensure_ascii=False))
    return d
