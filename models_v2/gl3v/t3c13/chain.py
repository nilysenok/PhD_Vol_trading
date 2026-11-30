"""T3C13: решения ступеней L1, L2. Каждая — R2 против основы (`T3c3.NOES` без калибровки = F3), три парных зерна, КЛ по (24) на собственном ряде (КЛ1…КЛ6b, как у основы).
Ступени независимы (не накопление). Решение пишется один раз в `C13_DECISIONS.json`; регистрация раньше расчёта и раньше решения; выбор — только dev, full — оценка принятых (70).
"""
from __future__ import annotations

from models_v2.gl3v.kal import evalu
from models_v2.gl3v.t2s4 import reg, sel
from models_v2.gl3v.t3c12 import cal
from models_v2.gl3v.t3c13 import spec as S

KEYS = sel.KEYS


def load() -> list:
    return reg.load_decisions(S.DECISIONS)


def dec(k: str) -> dict | None:
    return next((r for r in load() if r["id"] == k), None)


def accepted_ids() -> list:
    return [r["id"] for r in load() if r["accepted"]]


def status(k: str) -> str:
    d = dec(k)
    return "к счёту" if d is None else ("принята" if d["accepted"] else "не принята")


def read(scope: str = "dev", k: str | None = None, perm: bool = False) -> list:
    """Кадры теста по зёрнам (со столбцом tp): ряд ступени k или, без k, основа."""
    fs = S.base_files(scope) if k is None else S.files(k, scope, S.SEEDS, perm)
    return sel.raw_frames([[f] for f in fs], S.H)


def calibrated(raw: list, v: str, label: str) -> list:
    return raw if v == "KL0" else sel.calibrated(raw, v, label, S.H)


def final_frames(raw: list, kl: str, label: str) -> list:
    return [d[KEYS] for d in calibrated(raw, kl, label)]


def rows_dev(raw: list, label: str) -> tuple:
    """(строки по вариантам на dev, выбранный) — правило (24) на самом ряде; кадры позже 31.12.2021 — отказ (КЛ по full запрещена)."""
    cal.assert_dev(raw)
    rows = [{"variant": v} | evalu.check(evalu.pair_L(raw, calibrated(raw, v, label)), S.H, "dev") for v in S.OLD22]
    for r in rows:
        r["accepted"] = evalu.accepted(r)
    pick = cal.choose({r["variant"]: r for r in rows}, S.OLD22)
    for r in rows:
        r["selected"] = r["variant"] == pick
    return rows, pick


def decide(k: str) -> dict:
    """Решение ступени k: ряды dev и регистрация обязаны быть до этого; запись один раз."""
    if status(k) != "к счёту":
        raise SystemExit(f"{k}: решение недопустимо (состояние: {status(k)}) — ничего не записано")
    need = [S.label(k)] + [f"{S.label(k)}.{v}" for v in S.cals(k)]
    miss = [i for i in need if i not in reg.have(S.H)]
    if miss or not all(p.exists() for p in S.files(k, "dev")):
        raise SystemExit(f"{k}: не зарегистрировано {miss} или нет ряда — ничего не записано")
    raw, base = read("dev", k), read("dev")
    rows, pick = rows_dev(raw, S.label(k))
    cand = final_frames(raw, pick, S.label(k))
    base_fin = [d[KEYS] for d in base]
    m, ok = cal.r2(base_fin, cand, S.H)
    d = {"id": k, "h": S.H, "cfg": S.cfg_of(k).__dict__, "pick": pick, "cal_rows": rows, "r2": m, "accepted": ok, "dev": sel.m17_pair(raw, cand, S.H, "dev"),
         "base_dev": sel.m17_pair(base, base_fin, S.H, "dev"), "series_sha": reg.sha_files(S.files(k, "dev")), "base_sha": reg.sha_files(S.base_files("dev"))}
    reg.save_decision(S.DECISIONS, d)
    return d


def models(k: str, scope: str = "dev") -> list:
    import json
    return [dict(m, seed=s) for s in S.SEEDS if S.meta_path(k, scope, s).exists() for m in json.loads(S.meta_path(k, scope, s).read_text())["steps"]]
