"""UPR11: регистрация до счёта, счёт dev всех ступеней клетки, сочетания, выбор по dev и ворота full (толкование (138)). Реестр — только дописывается (`S.registry()`), N по своим строкам `UPR11.*`.
Решение клетки пишется в `decisions_<CELL>.json`: фаза dev (`run_cell`) и фаза выбора с full (`choose_cell`), каждая один раз. Ряд ступени не перезаписывается."""
from __future__ import annotations

import json
import time
from dataclasses import asdict
from pathlib import Path

import pandas as pd

from models_v2.gl3v.common import reestr
from models_v2.gl3v.stat import core
from models_v2.gl3v.t1s2 import s2_calc as C2
from models_v2.gl3v.t2s4 import reg
from models_v2.gl3v.upr8 import evalr as E

from . import gates, harj, spec as S

DEV_END = pd.Timestamp("2021-12-31")


def dec_path(cell: str) -> Path:
    return S.DOCS / f"decisions_{cell}.json"


def params_sha(obj) -> str:
    return reg.sha_obj(asdict(obj) if hasattr(obj, "__dataclass_fields__") else obj)


def need_jump_cand(cfg) -> None:
    """Скачки обязательны в каждой ступени: ступень без них не регистрируется (толкование (138), Ж-323)."""
    harj.need_jump(cfg)


def register_cell(cell: str) -> list:
    """Регистрация всех ступеней и двух мест под сочетания ДО расчёта; sha карточки — в примечании. Ступень без скачков — отказ до первой записи."""
    if not S.CARD.exists():
        raise SystemExit("карточка UPR11_CARD.md не записана — регистрация до карточки запрещена")
    h, code, csha, out = S.cell_h(cell), S.code_sha(), S.card_sha()[:16], []
    cfgs = {k: S.cfg_of(cell, [k]) for k in S.CAND[cell]}
    for cfg in cfgs.values():
        need_jump_cand(cfg)  # до первой записи: частичной регистрации не бывает
    for k in S.ids_of(cell):
        obj = cfgs[k] if k in cfgs else {"cell": cell, "rule": "сочетание лучших допущенных ступеней разных осей"}
        reestr.register(S.rid(cell, k), S.TEAM, S.CYCLE, "dev", code, params_sha(obj), f"UPR11 {cell} {k}; КЛ: {'KL0 (σ̂²/2 внутри)' if k in cfgs and cfgs[k].sig else 'правило (24)'}; карточка {csha}", path=S.registry(), h=h)
        out.append(S.rid(cell, k))
    return out


def registered(cell: str, k: str) -> bool:
    return any(r["kind"] == "reg" and r["id"] == S.rid(cell, k) and r.get("h") == str(S.cell_h(cell)) for r in reestr.read(S.registry()))


def need_registered(cell: str, k: str) -> None:
    if not registered(cell, k):
        raise SystemExit(f"{S.rid(cell, k)} не зарегистрирована до счёта")


def kl_pick(raw: pd.DataFrame, h: int, kls: tuple) -> tuple:
    """(КЛ, строки правила (24), итоговый кадр) на СОБСТВЕННОМ ряде кандидата (37); только dev."""
    if pd.to_datetime(raw["tp"]).max() > DEV_END:
        raise ValueError("выбор КЛ — только на dev (t⁺ ≤ 31.12.2021)")
    return C2.select(raw, h, kls)


def compare_dev(fin: list, ref: list, h: int) -> dict:
    """Кандидат против базы на dev: М17, потеря (точечно), справочно — граница 90 %, бумаги, годы, кризис."""
    L = core.pair_losses(fin, ref, h, "dev")
    core.require_years(L, "dev")
    d = core.dm_m17([], [], h, "dev", L=L)
    r = E.ni(L, h)
    return {"loss_pct": -d["rel_pct"], "m17_cand": d["m17_a"], "m17_ref": d["m17_b"], "upper90_pct": r["upper90_pct"], "stab": E.stability(L), "crisis": E.crisis(L), "n_rows": len(L)}


def compare_full(fin: list, ref: list, h: int) -> dict:
    return E.compare_full(fin, ref, h)


def base_info(cell: str) -> dict:
    """Сложность и время базы (ход dev); М17 dev и full базы — из сохранённых рядов."""
    h, sp, kl = S.cell_h(cell), S.BASE[cell], S.BASE_KL[cell]
    t0 = time.perf_counter()
    harj.series_of(sp, "dev")
    wall = time.perf_counter() - t0
    from models_v2.gl3v.common import fix_h_s2 as S2  # noqa: PLC0415
    from models_v2.gl3v.stat import series as sser  # noqa: PLC0415
    m17 = {st: S2._checks([f], h, "KL0")[st]["M17"] for st, f in (("dev", E.ref_frames(cell, "base")[0]), ("full", E.ref_frames(cell, "base", "full")[0]))}
    return {"cfg": asdict(sp), "cx": S.complexity(sp, kl), "wall_sec": wall, "m17": m17, "kl": kl, "files": E.ref_files(cell)}


def cand_dev(cell: str, k: str, ks: list, base_fin: list, bcx: dict) -> dict:
    """Расчёт dev ступени / сочетания: ряд → КЛ на собственном ряде → сравнение с базой → ворота (1), (3)."""
    h, cfg, label = S.cell_h(cell), S.cfg_of(cell, ks), S.rid(cell, k)
    need_jump_cand(cfg)
    t0 = time.perf_counter()
    raw = harj.series_of(cfg, "dev")
    wall = time.perf_counter() - t0
    pick, rows, fin = kl_pick(raw, h, S.kls_of(cfg))
    cx = S.complexity(cfg, pick)
    cmp = compare_dev([fin], base_fin, h)
    cuts = gates.cuts_pct(cx, bcx)
    v = gates.verdict_dev(cmp["loss_pct"], cuts)
    return {"id": label, "steps": ks, "axis": S.axis_of(cell, ks[0]) if len(ks) == 1 else "COMBO", "cfg": asdict(cfg), "kl": pick, "cal_rows": rows, "cx": cx, "wall_sec": wall,
            "vs_base": cmp, "cuts_pct": cuts, "verdict": v, "m17_dev": cmp["m17_cand"]}


def _one(cell: str, k: str, ks: list, base_fin: list, bcx: dict) -> dict:
    need_registered(cell, k)
    rec = cand_dev(cell, k, ks, base_fin, bcx)
    reestr.record(S.rid(cell, k), rec["m17_dev"], S.registry(), h=S.cell_h(cell))
    return rec


def best_per_axis(cell: str, steps: list) -> dict:
    """Лучшая допущенная ступень каждой оси сочетания (по ключу выбора)."""
    best: dict = {}
    for s in steps:
        ax = s["axis"]
        if ax in S.COMBO_AXES[cell] and s["verdict"]["passed"] and (ax not in best or gates.rank_key(s) < gates.rank_key(best[ax])):
            best[ax] = s
    return best


def run_cell(cell: str) -> dict:
    """Фаза dev: все ступени клетки (независимо, без остановки на первой не прошедшей), затем сочетания допущенных из разных осей. Выбор и full — `choose_cell`."""
    if dec_path(cell).exists():
        raise SystemExit(f"решение {cell} уже записано: {dec_path(cell)}")
    h = S.cell_h(cell)
    base_fin = E.ref_frames(cell, "base")
    b = base_info(cell)
    bcx, steps = b["cx"], []
    for k in S.CAND[cell]:
        steps.append(_one(cell, k, [k], base_fin, bcx))
    best = best_per_axis(cell, steps)
    if len(best) >= 2:
        order = sorted(best.values(), key=gates.rank_key)
        tries = [("C1", [s["steps"][0] for s in order])] + ([("C2", [s["steps"][0] for s in order[:2]])] if len(order) > 2 else [])
        for cid, ks in tries:
            rec = _one(cell, cid, ks, base_fin, bcx)
            steps.append(rec)
            if rec["verdict"]["passed"]:
                break
    out = {"cell": cell, "h": h, "base": b, "target": S.TARGET[cell], "steps": steps, "code_sha": S.code_sha(), "card_sha": S.card_sha()}
    S.DOCS.mkdir(parents=True, exist_ok=True)
    dec_path(cell).write_text(json.dumps(out, indent=1, sort_keys=True, default=str, ensure_ascii=False))
    return out


def full_of_factory(cell: str, d: dict, store: dict):
    """full_of(c): ряд full ступени с КЛ, выбранной на dev; сравнение с базой full; детали — в `store`."""
    h = S.cell_h(cell)
    base_full = E.ref_frames(cell, "base", "full")

    def full_of(c: dict) -> float:
        cfg = S.cfg_of(cell, c["steps"])
        raw = harj.series_of(cfg, "full")
        fin = E.kl_of_full(cell, raw, c["kl"])
        L = core.pair_losses(fin, base_full, h, "full")
        store[c["id"]] = compare_full(fin, base_full, h) | {"add": E.compare_add(L, h)}
        return store[c["id"]]["m17_cand"]

    return full_of


def choose_cell(cell: str) -> dict:
    """Фаза выбора: допущенные по dev ступени упорядочены ключом `gates.rank_key`; full считается у первой, ворота (2) решают принять или перейти к следующей."""
    d = json.loads(dec_path(cell).read_text())
    if "choice" in d:
        raise SystemExit("выбор уже записан")
    store: dict = {}
    d["choice"] = gates.choose(d["steps"], full_of_factory(cell, d, store), S.TARGET[cell])
    d["full"] = store
    dec_path(cell).write_text(json.dumps(d, indent=1, sort_keys=True, default=str, ensure_ascii=False))
    return d
