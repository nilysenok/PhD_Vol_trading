"""UPR9: регистрация до счёта и лестница измерения клетки (глубина XGBoost h1 поверх I120). Ступень: ряд dev → КЛ на собственном ряде (24), (37) → (42) против текущей простой и точной → устойчивость → сложность → решение.
Лестница идёт до первого не прошедшего (50). Решение клетки пишется один раз (`decisions_<CELL>.json`), ряд не перезаписывается; full и 2022–2025 — только для принятой (просмотр, 71).
Справочная строка XG22 (`ref_rows`): ряд прежнего цикла T2S5.D2 сравнивается с текущей простой L6 по тому же правилу, без нового обучения и без регистрации (не кандидат)."""
from __future__ import annotations

import json
from dataclasses import asdict, replace
from pathlib import Path

from models_v2.gl3v.common import reestr
from models_v2.gl3v.stat import core
from models_v2.gl3v.t2s4 import sel, reg
from models_v2.gl3v.upr8 import gbm

from . import evalr as E, spec as S

MEASURES = ("params", "features", "leaves", "trees")


def dec_path(cell: str) -> Path:
    return S.DOCS / f"decisions_{cell}.json"


def ref_path() -> Path:
    return S.DOCS / "decisions_REF22.json"


def merged(cell: str, ks):
    up: dict = {}
    for k in ks:
        up.update(S.CAND[cell][k][2])
    return replace(S.BASE[cell], **up)


def params_sha(obj) -> str:
    return reg.sha_obj(asdict(obj) if hasattr(obj, "__dataclass_fields__") else obj)


def ids_of(cell: str) -> list:
    return list(S.CAND[cell])


def register_cell(cell: str) -> list:
    """Регистрация всех ступеней клетки ДО расчёта (карточка записана; её sha — в примечании). Сочетаний нет: ось одна."""
    if not S.CARD.exists():
        raise SystemExit("карточка UPR9_CARD.md не записана — регистрация до карточки запрещена")
    h, code, csha, out = S.cell_h(cell), S.code_sha(), S.card_sha()[:16], []
    for k in ids_of(cell):
        reestr.register(S.rid(cell, k), S.TEAM, S.CYCLE, "dev", code, params_sha(merged(cell, [k])), f"UPR9 {cell} {k}; КЛ по (24) на собственном ряде: {','.join(sel.VARIANTS)}; карточка {csha}", h=h)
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
    years = S.DEV_YEARS if stage == "dev" else S.ADD_YEARS
    ps = _paths(cell, k, stage, cfg)
    if not all(p.exists() for p in ps):
        gbm.compute("xgb", cfg, ps, years, {"id": S.rid(cell, k), "stage": stage, "code_sha": S.code_sha()})
    return ps


def cand_dev(cell: str, k: str, ks: list) -> dict:
    cfg = merged(cell, ks)
    label = S.rid(cell, k)
    files = compute_boost(cell, k, cfg, "dev")
    raws = sel.raw_frames([[p] for p in files], S.cell_h(cell))
    pick, rows, fin = E.kl_of_cand(cell, raws, label)
    return {"cfg": cfg, "fin": fin, "kl": pick, "cal_rows": rows, "cx": E.meta_complexity(files[0].with_suffix(".json")), "raw": raws, "files": files}


def base_cx(cell: str) -> dict:
    """Сложность и время текущей простой: пересчёт её спецификации в этом листе (побитно равен ряду UPR8, тест) с замером в тех же условиях, что у кандидатов."""
    files = compute_boost(cell, "B", S.BASE[cell], "dev")
    return {**E.meta_complexity(files[0].with_suffix(".json")), "kl": E.upr8_step(cell)["kl"]}


def one_step(cell: str, k: str, ks: list, base_fin: list, exact_fin: list, bcx: dict) -> dict:
    h = S.cell_h(cell)
    need_registered(cell, k)
    r = cand_dev(cell, k, ks)
    cb, ce = E.compare(r["fin"], base_fin, h), E.compare(r["fin"], exact_fin, h)
    new = {m: v for m, v in r["cx"].items() if m in bcx and m != "kl"}
    cuts = E.cut_pct({m: v for m, v in new.items() if m in MEASURES}, {m: bcx[m] for m in new if m in MEASURES})
    rec = {"id": S.rid(cell, k), "steps": ks, "cfg": asdict(r["cfg"]), "kl": r["kl"], "cal_rows": r["cal_rows"], "cx": r["cx"], "base_cx": bcx, "cuts_pct": cuts,
           "vs_base": cb, "vs_exact": ce, "verdict": E.verdict(cb, ce, cuts), "m17_dev": cb["m17_cand"]}
    reestr.record(S.rid(cell, k), cb["m17_cand"], h=h)
    return rec


def run_cell(cell: str) -> dict:
    """Лестница клетки до первого не прошедшего в каждом измерении; решение — принятая ступень с наибольшим суммарным сокращением, иначе база сохраняется (Ж-315 п. 5)."""
    if dec_path(cell).exists():
        raise SystemExit(f"решение {cell} уже записано: {dec_path(cell)}")
    h = S.cell_h(cell)
    base_fin, exact_fin = E.ref_frames(cell, "base"), E.ref_frames(cell, "exact")
    bcx, steps = base_cx(cell), []
    for dim in S.DIMS[cell]:
        for k in S.ladder(cell, dim):
            rec = one_step(cell, k, [k], base_fin, exact_fin, bcx)
            rec["dim"] = dim
            steps.append(rec)
            if not rec["verdict"]["accepted"]:
                break
    acc = [s for s in steps if s["verdict"]["accepted"]]
    win = max(acc, key=lambda s: sum(s["cuts_pct"].values())) if acc else None
    out = {"cell": cell, "h": h, "base_id": S.BASE_ID[cell], "base_vs_exact": E.compare(base_fin, exact_fin, h), "base": asdict(S.BASE[cell]), "base_cx": bcx, "steps": steps,
           "winner": win["id"] if win else None, "code_sha": S.code_sha(), "card_sha": S.card_sha(), "ref_files": E.ref_files(cell)}
    S.DOCS.mkdir(parents=True, exist_ok=True)
    dec_path(cell).write_text(json.dumps(out, indent=1, sort_keys=True, default=str, ensure_ascii=False))
    return out


def full_cell(cell: str) -> dict:
    """full и 2022–2025 для победителя (просмотр, 71): М17, потеря против текущей простой и против точной, DM p по 2022–2025, кризис 2022-02…03."""
    d = json.loads(dec_path(cell).read_text())
    if d.get("full"):
        raise SystemExit("full уже записан")
    if not d["winner"]:
        d["full"] = None
    else:
        k, h = d["winner"].split(".")[-1], S.cell_h(cell)
        st = next(s for s in d["steps"] if s["id"] == d["winner"])
        cfg = merged(cell, st["steps"])
        dev_files, add_files = _paths(cell, k, "dev", cfg), compute_boost(cell, k, cfg, "add")
        fin = sel.final_frames(sel.raw_frames([[a, b] for a, b in zip(dev_files, add_files)], h), st["kl"], d["winner"], h)
        L = core.pair_losses(fin, E.ref_frames(cell, "base", "full"), h, "full")
        Lx = core.pair_losses(fin, E.ref_frames(cell, "exact", "full"), h, "full")
        d["full"] = E.E8.compare_full(fin, E.ref_frames(cell, "base", "full"), h) | {"add": E.E8.compare_add(L, h), "exact": E.E8.compare_full(fin, E.ref_frames(cell, "exact", "full"), h) | {"add": E.E8.compare_add(Lx, h)}}
    dec_path(cell).write_text(json.dumps(d, indent=1, sort_keys=True, default=str, ensure_ascii=False))
    return d


def ref_rows() -> dict:
    """Справочная строка XG22: прежний ряд T2S5.D2 (глубина 2, 3 зерна, dev) против L6 и против точной Kc по правилу карточки. Нового обучения нет, регистрации нет (не кандидат); запись один раз."""
    if ref_path().exists():
        raise SystemExit(f"справочная строка уже записана: {ref_path()}")
    label, root, pat = S.REF22
    files, h = [root / pat.format(s=s) for s in S.SEEDS], 22
    raws = sel.raw_frames([[p] for p in files], h)
    pick, rows, fin = E.kl_of_cand("XG22", raws, label)
    base_fin, exact_fin = E.ref_frames("XG22", "base"), E.ref_frames("XG22", "exact")
    b = E.upr8_step("XG22")
    bcx = {**b["cx"], "kl": b["kl"]}
    cx = E.ref_cx([f.with_suffix(".json") for f in files], bcx["features"])
    cuts = E.cut_pct({m: v for m, v in cx.items() if m in MEASURES}, {m: bcx[m] for m in cx if m in MEASURES})
    cb, ce = E.compare(fin, base_fin, h), E.compare(fin, exact_fin, h)
    out = {"id": label, "cell": "XG22", "kl": pick, "cal_rows": rows, "cx": cx, "base_cx": bcx, "cuts_pct": cuts, "vs_base": cb, "vs_exact": ce, "verdict": E.verdict(cb, ce, cuts),
           "files": [str(f) for f in files], "code_sha": S.code_sha(), "card_sha": S.card_sha()}
    S.DOCS.mkdir(parents=True, exist_ok=True)
    ref_path().write_text(json.dumps(out, indent=1, sort_keys=True, default=str, ensure_ascii=False))
    return out
