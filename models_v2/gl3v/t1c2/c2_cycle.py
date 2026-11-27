"""T1 цикл 2: фаза А (по одному к базе), Б (цепочка от B0), В (диагностики) на dev. Правило выбора — разд. 4 карточки цикла 1,
без изменений (t1.rules). Все ряды — через c2_runner (регистрация до расчёта)."""
from __future__ import annotations

import hashlib
import json

import numpy as np
import pandas as pd

from models_v2.gl3v.common import evalq
from models_v2.gl3v.t1 import engine, rules
from models_v2.gl3v.t1c2 import c2_engine, c2_runner as R, c2_spec as S

DOCS = engine.ROOT / "docs/otchety/gl3v/T1/C2"
ROLES = {"K0": "ref", "B0": "ref", "K1m": "diag", "B0m": "diag", "K6x0": "diag", "D-K3c-B0": "diag"}


def role_of(suffix: str) -> str:
    return ROLES.get(suffix, "control" if suffix.startswith("C-") else "select")


def all_items() -> dict:
    """Полные id фазы А → (cfg, role): ровно перечень карточки 3.4 (27 id)."""
    return {S.PFX + S.sid(k): (c, role_of(k)) for k, c in S.phase_a_cfgs().items()}


def frames_a(h: int) -> dict:
    """Ряды фазы А для h в формате evalq (вариант → date, ticker, rv, f); K4-EW — исправленные ряды (id с w)."""
    return {k: R.ev(S.sid(k), c, h, role_of(k)) for k, c in S.phase_a_cfgs().items()}


def stale_delta(h: int, k: int, fa: dict) -> float:
    """C-К4: Δ окна Rk, кончающегося на 2 года раньше T_end, против B0 на общих датах (шаги с непустым окном)."""
    s = fa[f"C-K4-R{k}"]
    b = fa["B0"][fa["B0"]["date"].isin(set(s["date"]))]
    return rules.metrics(rules.losses({"B": b, "S": s}), "B", "S", h)["delta"]


def ctrl_deltas(L: pd.DataFrame, fa: dict, h: int) -> dict:
    """Δ контролей против B0 (положительное — контроль «помогает») по вариантам ступеней."""
    out = {"K7a": rules.metrics(L, "B0", "C-K3a-PIT", h)["delta"]}
    out.update({f"K4-R{k}": stale_delta(h, k, fa) for k in (1, 2, 3, 5)})
    out.update({f"K6{v}": rules.metrics(L, "B0", f"C-K6{v}-sh", h)["delta"] for v in "aecd"})
    return out


def pick(tab: pd.DataFrame, stage: str):
    """Из прошедших — самый простой в пределах 0,5 п.п. от лучшего Δ (порядок простоты карточки цикла 2)."""
    ok = tab[tab["accepted"]]
    if ok.empty:
        return None
    cand = set(ok[ok["delta"] >= ok["delta"].max() - 0.5]["variant"])
    return next(v for v in S.SIMPLE[stage] if v in cand)


def stage_a(h: int, fa: dict) -> tuple:
    """Таблицы ступеней и принятые K_i* для h. Возвращает (таблица, chosen, L, ctrl)."""
    L = rules.losses({k: v for k, v in fa.items() if not k.startswith("C-K4-R")})
    cd = ctrl_deltas(L, fa, h)
    m1 = rules.metrics(L, "K0", "K1r", h)
    tabs = [pd.DataFrame([{"stage": "K1", "variant": "K1r", "h": h, "base": "K0", **{k: v for k, v in m1.items() if k != "year_delta"},
                           "accepted": True, "note": "безусловно [В]"}])]
    chosen = {"K1": "K1r"}
    for st in ("K7", "K4", "K6"):
        names = list(S.STAGES[st])
        t = rules.stage_table(st, L, "B0", names, h, cd)
        tabs.append(t)
        chosen[st] = pick(t, st)
    return pd.concat(tabs, ignore_index=True), chosen, L, cd


def phase_b(h: int, chosen: dict, cd: dict, fa: dict) -> tuple:
    """Цепочка от B0: ступень остаётся по условиям 1, 2, 3, 6 и DM p ≤ 0,10 (без Холма). Возвращает (таблица, on, кадр FINAL2, id)."""
    on, prev, rows = {}, ("B0", fa["B0"]), []
    known = {c2_engine.params_sha(c): k for k, c in S.phase_a_cfgs().items()}
    for st in S.ORDER[1:]:
        v = chosen.get(st)
        if v is None:
            rows.append({"h": h, "stage": st, "variant": None, "kept": False, "reason": "не принята фазой А"})
            continue
        trial = {**on, st: v}
        cfg = S.compose(trial)
        sfx = known.get(c2_engine.params_sha(cfg)) or "CH-" + "+".join(trial.values())
        fr = fa[sfx] if sfx in fa else R.ev(sfx, cfg, h, "select")
        L = rules.losses({"B": prev[1], "A": fr})
        m = rules.metrics(L, "B", "A", h)
        keep, why = rules.chain_keep(st, m, rules.conditions(m, m["p1"], cd.get(v), None))
        rows.append({"h": h, "stage": st, "variant": v, "kept": keep, "reason": why, "delta_vs_prev": m["delta"], "better_years": m["better_years"],
                     "worst_pct": m["worst_pct"], "ticker_better": m["ticker_better"], "p1": m["p1"], "series": sfx})
        if keep:
            on, prev = trial, (sfx, fr)
    rows.append({"h": h, "stage": "FINAL2", "variant": json.dumps(on), "kept": True, "reason": "итог цепочки (пусто = B0)", "series": prev[0]})
    return pd.DataFrame(rows), on, prev[1], prev[0]


def diag_f2(h: int, on: dict, f2: pd.DataFrame, fa: dict) -> dict:
    """К3c и PIT-константа над F2 ≠ B0 (регистрируются до расчёта; для F2 = B0 — ряды B0)."""
    if not on:
        return {"D-K3c-F2": fa["D-K3c-B0"], "C-K3a-PIT-F2": fa["C-K3a-PIT"], "F2": fa["B0"]}
    cfg, tag = S.compose(on), "+".join(on.values())  # id кодирует состав F2; регистрация пары — в run, до её расчёта
    return {"D-K3c-F2": R.ev(f"D-K3c-F2-{tag}", {**cfg, "k3": "c"}, h, "diag"), "C-K3a-PIT-F2": R.ev(f"C-K3a-PIT-F2-{tag}", {**cfg, "k3": "c2016"}, h, "diag"),
            "F2": f2}


def sha8(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:8]


def table_years(L: pd.DataFrame, names: list, h: int) -> pd.DataFrame:
    by = evalq.by_year(L, names).T
    by.insert(0, "D1", evalq.d1(L, names))
    by.insert(0, "h", h)
    return by.rename_axis("series").reset_index()
