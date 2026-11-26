"""T1: фазы А (по одному к К0/К2) и Б (цепочка) цикла 1 на dev. Все ряды — через runner.run (регистрация до расчёта)."""
from __future__ import annotations

import json

import pandas as pd

from models_v2.gl3v.common import evalq
from models_v2.gl3v.t1 import engine, perm, rules, runner, spec

DOCS = engine.ROOT / "docs/otchety/gl3v/T1/C1"
H3 = runner.H3
P = spec.PFX


def ev(id: str, cfg: dict, h: int, role: str = "select") -> pd.DataFrame:
    return engine.for_eval(runner.run(P + id, cfg, h, "dev", role))


def stale_cfgs() -> dict:
    return {f"C-K4-R{k}": ({"window": k, "stale": True}, "K4") for k in (1, 2, 3, 5)}


def phase_a_frames(h: int) -> dict:
    """Все ряды фазы А для горизонта h (опорные К0, К2; варианты; контроли)."""
    fr = {"K0": ev("K0", {}, h, "select"), "K2": ev("K2", spec.STAGES["K2"]["K2"][0], h)}
    for st, d in spec.STAGES.items():
        for n, (cfg, _) in d.items():
            if n not in fr:
                fr[n] = ev(n, cfg, h)
    for n, (cfg, _, _) in spec.CTRL.items():
        fr[n] = ev(n, cfg, h, "control")
    return fr


def stale_delta(h: int, k: int, base: pd.DataFrame) -> float:
    """C-К4: Δ окна Rk, кончающегося на 2 года раньше T_end, против К0 на общих датах (шаги с непустым окном)."""
    s = ev(f"C-K4-R{k}", {"window": k, "stale": True}, h, "control")
    b = base[base["date"].isin(set(s["date"]))]
    L = rules.losses({"K0": b, "S": s})
    return rules.metrics(L, "K0", "S", h)["delta"]


def ctrl_deltas(L: pd.DataFrame, h: int, base: pd.DataFrame) -> dict:
    """Δ контролей против К0 (положительное — контроль «помогает»); привязка к вариантам ступени."""
    d = {n: rules.metrics(L, "K0", n, h)["delta"] for n in spec.CTRL}
    d.update({f"C-K4-R{k}": stale_delta(h, k, base) for k in (1, 2, 3, 5)})
    out = {}
    for n in spec.STAGES["K3"]:
        out[n] = d["C-K3a"]
    for n in spec.STAGES["K6"]:
        out[n] = d["C-K6b"]
    out["K2"] = d["C-K2"]
    out["K5a"] = perm.run("C-K5a-fe", h)["delta_perm_vs_k0"]  # Δ от случайной перестановки меток бумаг (ожидаемо < 0)
    out["K5c"] = perm.run("C-K5a-eb", h)["delta_perm_vs_k0"]
    for k in (1, 2, 3, 5):
        out[f"K4-R{k}"] = d[f"C-K4-R{k}"]
    return out


def phase_a(h: int) -> tuple:
    """Таблицы ступеней по правилу разд. 4 для h; выбор K_i*. Возвращает (таблица, принятые, L)."""
    fr = phase_a_frames(h)
    L = rules.losses(fr)
    cd = ctrl_deltas(L, h, fr["K0"])
    tabs, chosen = [], {}
    for st, d in spec.STAGES.items():
        if st == "K1":
            m = rules.metrics(L, "K0", "K1", h)
            tabs.append(pd.DataFrame([{"stage": st, "variant": "K1", "h": h, "base": "K0", **{k: v for k, v in m.items() if k != "year_delta"},
                                       "accepted": True, "note": "безусловно [В]"}]))
            chosen[st] = "K1"
            continue
        for base in ("K0", "K2"):
            names = [n for n, (_, b) in d.items() if b == base]
            if not names:
                continue
            t = rules.stage_table(st, L, base, names, h, cd)
            tabs.append(t)
            if st == "K2":
                m = rules.metrics(L, "K0", "K2", h)
                keep, why = rules.chain_keep("K2", m, {})
                chosen[st] = "K2" if keep else None
                t["accepted"], t["note"] = keep, why
            elif base == "K0":
                chosen[st] = rules.pick(t, st)
            else:
                chosen["K4f"] = rules.pick(t, st)
    return pd.concat(tabs, ignore_index=True), chosen, L


def chain_cfg(on: dict) -> dict:
    return spec.compose(on)


def phase_b(h: int, chosen: dict, cd: dict) -> pd.DataFrame:
    """Цепочка К1→…→К6 с принятыми K_i*: ступень остаётся по условиям 1,2,3,6 и DM p ≤ 0,10 (без Холма)."""
    on, prev, rows, n = {}, ("C0", {}), [], 0
    frames = {"C0": ev("K0", {}, h)}
    for st in spec.ORDER:
        v = chosen.get(st) or (chosen.get("K4f") if st == "K4" else None)
        if v is None:
            rows.append({"h": h, "stage": st, "variant": None, "kept": False, "reason": "не принята фазой А"})
            continue
        trial = {**on, st: v}
        n += 1
        name = f"C{n}"
        frames[name] = ev(f"CH-{name}-{'+'.join(trial.values())}", chain_cfg(trial), h)
        L = rules.losses({"B": frames[prev[0]], "A": frames[name]})
        m = rules.metrics(L, "B", "A", h)
        c = rules.conditions(m, m["p1"], cd.get(v), None)
        keep, why = rules.chain_keep(st, m, c)
        rows.append({"h": h, "stage": st, "variant": v, "kept": keep, "reason": why, "delta_vs_prev": m["delta"],
                     "better_years": m["better_years"], "worst_pct": m["worst_pct"], "ticker_better": m["ticker_better"],
                     "p1": m["p1"], "chain": name})
        if keep:
            on, prev = trial, (name, on)
        else:
            n -= 0
    rows.append({"h": h, "stage": "FINAL", "variant": json.dumps(on), "kept": True, "reason": "итог цепочки"})
    return pd.DataFrame(rows)
