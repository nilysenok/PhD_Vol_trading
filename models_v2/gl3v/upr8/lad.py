"""UPR8: регистрация до счёта и автомат лестниц клетки. Измерение (RV, DAILY, GRP, FEAT, LEAVES, TREES, BINS) идёт от простого к более простому до первого не прошедшего (50);
затем сочетание лучших принятых ступеней разных семей (K_m). Каждая ступень: ряд dev → КЛ на собственном ряде (24) → (42) против базы (и точной) → устойчивость → сложность → решение.
Решение клетки пишется один раз (`decisions_<CELL>.json`), ряд не перезаписывается. full / 2022–2025 — только для принятых (просмотр, 71)."""
from __future__ import annotations

import json
import time
from dataclasses import asdict, replace
from pathlib import Path

import pandas as pd

from models_v2.gl3v.common import reestr
from models_v2.gl3v.stat import core
from models_v2.gl3v.t2s4 import sel, reg

from . import evalr as E, gbm, harj, spec as S

COMBO = ("C1", "C2")
MEASURES = ("params", "features", "leaves", "trees")  # меры сложности (43), по которым считается сокращение; время — отдельно, справочно


def dec_path(cell: str) -> Path:
    return S.DOCS / f"decisions_{cell}.json"


def merged(cell: str, ks) -> object:
    up: dict = {}
    for k in ks:
        up.update(S.CAND[cell][k][2])
    return replace(S.BASE[cell], **up)


def params_sha(obj) -> str:
    return reg.sha_obj(asdict(obj) if hasattr(obj, "__dataclass_fields__") else obj)


def ids_of(cell: str) -> list:
    return list(S.CAND[cell]) + (list(COMBO) if S.CAND[cell] else [])


def register_cell(cell: str) -> list:
    """Регистрация всех ступеней и двух мест под сочетания ДО расчёта (карточка записана; sha карточки — в примечании)."""
    if not S.CARD.exists():
        raise SystemExit("карточка UPR8_CARD.md не записана — регистрация до карточки запрещена")
    h, code, csha, out = S.cell_h(cell), S.code_sha(), S.card_sha()[:16], []
    for k in ids_of(cell):
        obj = merged(cell, [k]) if k in S.CAND[cell] else {"cell": cell, "rule": "сочетание лучших принятых ступеней разных семей"}
        reestr.register(S.rid(cell, k), S.TEAM, S.CYCLE, "dev", code, params_sha(obj), f"UPR8 {cell} {k}; КЛ по (24) на собственном ряде: {','.join(E.KLS_HJ if S.CELLS[cell][0] == 'harj' else sel.VARIANTS)}; карточка {csha}", h=h)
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
    """Ряды по зёрнам (dev | add). Готовый ряд не перезаписывается: при повторе читается."""
    kind, years = S.CELLS[cell][0], (S.DEV_YEARS if stage == "dev" else S.ADD_YEARS)
    ps = _paths(cell, k, stage, cfg)
    if not all(p.exists() for p in ps):
        gbm.compute(kind, cfg, ps, years, {"id": S.rid(cell, k), "stage": stage, "code_sha": S.code_sha()})
    return ps


def raws_of(cell: str, files: list) -> list:
    return sel.raw_frames([[p] if not isinstance(p, list) else p for p in files], S.cell_h(cell))


def cand_dev(cell: str, k: str, ks: list) -> dict:
    """Расчёт dev ступени/сочетания: (спецификация, кадры с КЛ, КЛ, строки КЛ, меры сложности, время)."""
    kind, h = S.CELLS[cell][0], S.cell_h(cell)
    cfg = merged(cell, ks)
    label = S.rid(cell, k)
    if kind == "harj":
        t0 = time.perf_counter()
        raw = harj.series_of(cfg, "dev")
        wall = time.perf_counter() - t0
        pick, rows, fin = E.kl_of_cand(cell, [raw], label)
        return {"cfg": cfg, "fin": fin, "kl": pick, "cal_rows": rows, "cx": {**E.spec_complexity(cfg, pick), "wall_sec": wall}, "raw": [raw]}
    files = compute_boost(cell, k, cfg, "dev")
    raws = raws_of(cell, files)
    pick, rows, fin = E.kl_of_cand(cell, raws, label)
    cx = E.meta_complexity(files[0].with_suffix(".json"))
    return {"cfg": cfg, "fin": fin, "kl": pick, "cal_rows": rows, "cx": cx, "raw": raws, "files": files}


def base_cx(cell: str) -> dict:
    """Сложность и время базы: HAR-J — спецификация и время хода dev; бустинги — пересчёт базы (побитно равен её ряду, тесты) с замером."""
    kind = S.CELLS[cell][0]
    kl = {"HJ1": "KL0", "HJ5": "KL1", "HJ22": "KL0", "XG1": "KL1", "XG5": "KL1", "XG22": "KL0", "LG5": "KL1"}[cell]
    if kind == "harj":
        t0 = time.perf_counter()
        harj.series_of(S.BASE[cell], "dev")
        return {**E.spec_complexity(S.BASE[cell], kl), "wall_sec": time.perf_counter() - t0, "kl": kl}
    files = compute_boost(cell, "B", S.BASE[cell], "dev")
    return {**E.meta_complexity(files[0].with_suffix(".json")), "kl": kl}


def one_step(cell: str, k: str, ks: list, base_fin: list, exact_fin: list | None, bcx: dict) -> dict:
    h = S.cell_h(cell)
    need_registered(cell, k)
    r = cand_dev(cell, k, ks)
    cb = E.compare(r["fin"], base_fin, h)
    ce = E.compare(r["fin"], exact_fin, h) if exact_fin is not None else None
    new = {m: v for m, v in r["cx"].items() if m in bcx and m != "kl"}
    cuts = E.cut_pct({m: v for m, v in new.items() if m in MEASURES}, {m: bcx[m] for m in new if m in MEASURES})
    v = E.verdict(cb, ce, cuts)
    rec = {"id": S.rid(cell, k), "steps": ks, "cfg": asdict(r["cfg"]), "kl": r["kl"], "cal_rows": r["cal_rows"], "cx": r["cx"], "base_cx": bcx, "cuts_pct": cuts,
           "vs_base": cb, "vs_exact": ce, "verdict": v, "m17_dev": cb["m17_cand"]}
    reestr.record(S.rid(cell, k), cb["m17_cand"], h=h)
    return rec


def run_cell(cell: str) -> dict:
    """Лестница клетки до первого не прошедшего в каждом измерении, затем сочетания."""
    if dec_path(cell).exists():
        raise SystemExit(f"решение {cell} уже записано: {dec_path(cell)}")
    h = S.cell_h(cell)
    base_fin = E.ref_frames(cell, "base")
    exact_fin = E.ref_frames(cell, "exact") if "exact" in E.REFS[cell] else None
    bcx, steps, best = base_cx(cell), [], {}
    for dim in S.DIMS.get(cell, ()):
        for k in S.ladder(cell, dim):
            rec = one_step(cell, k, [k], base_fin, exact_fin, bcx)
            rec["dim"] = dim
            steps.append(rec)
            if not rec["verdict"]["accepted"]:
                break
            best[dim] = k
    fam: dict = {}
    for d, k in best.items():
        f = S.FAMILY.get(d, d)
        if f not in fam or list(S.CAND[cell]).index(k) > list(S.CAND[cell]).index(fam[f]):
            fam[f] = k
    picks = list(fam.values())
    if len(picks) >= 2:
        top2 = sorted(picks, key=lambda k: -steps_cut(steps, cell, k))[:2]
        tries = [("C1", picks)] + ([("C2", top2)] if len(picks) > 2 else [])
        for cid, ks in tries:
            rec = one_step(cell, cid, ks, base_fin, exact_fin, bcx)
            rec["dim"] = "COMBO"
            steps.append(rec)
            if rec["verdict"]["accepted"]:
                break
    acc = [s for s in steps if s["verdict"]["accepted"]]
    win = max(acc, key=lambda s: sum(s["cuts_pct"].values())) if acc else None
    other = {n: E.compare(base_fin, E.ref_frames(cell, n), h) for n in E.REFS[cell] if n != "base"}  # база против точной / рекомендованной: устойчивость текущей версии (справочно)
    out = {"cell": cell, "h": h, "base_vs_other": other, "base": S.BASE[cell] and asdict(S.BASE[cell]), "base_cx": bcx, "steps": steps, "winner": win["id"] if win else None,
           "code_sha": S.code_sha(), "card_sha": S.card_sha(), "ref_files": E.ref_files(cell)}
    S.DOCS.mkdir(parents=True, exist_ok=True)
    dec_path(cell).write_text(json.dumps(out, indent=1, sort_keys=True, default=str, ensure_ascii=False))
    return out


def steps_cut(steps: list, cell: str, k: str) -> float:
    """Суммарное сокращение мер ступени k (для выбора двух сильнейших в C2)."""
    return sum(next(x for x in steps if x["id"] == S.rid(cell, k))["cuts_pct"].values())


def full_cell(cell: str) -> dict:
    """full и 2022–2025 для победителя (просмотр, 71): М17, потеря, DM p по 2022–2025 отдельной строкой, кризис 2022-02…03."""
    d = json.loads(dec_path(cell).read_text())
    if d.get("full"):
        raise SystemExit("full уже записан")
    if not d["winner"]:
        d["full"] = None
    else:
        k, h = d["winner"].split(".")[-1], S.cell_h(cell)
        st = next(s for s in d["steps"] if s["id"] == d["winner"])
        ks = st["steps"]
        cfg = merged(cell, ks)
        base = E.ref_frames(cell, "base", "full")
        if S.CELLS[cell][0] == "harj":
            raw = harj.series_of(cfg, "full")
            fin = E.kl_of_full(cell, raw, st["kl"])
        else:
            dev_files, add_files = _paths(cell, k, "dev", cfg), compute_boost(cell, k, cfg, "add")
            raws = sel.raw_frames([[a, b] for a, b in zip(dev_files, add_files)], h)
            fin = sel.final_frames(raws, st["kl"], d["winner"], h)
        L = core.pair_losses(fin, base, h, "full")
        d["full"] = E.compare_full(fin, base, h) | {"add": E.compare_add(L, h)}
    dec_path(cell).write_text(json.dumps(d, indent=1, sort_keys=True, default=str, ensure_ascii=False))
    return d
