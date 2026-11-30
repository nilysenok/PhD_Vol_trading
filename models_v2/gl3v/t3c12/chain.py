"""T3C12: решения ступеней. Каждая ступень — R2 против основы (h22: `T3c3.NOES` без калибровки = F3; h1: `T3c2.RG4` с K1p в ряду), три парных зерна, КЛ ступени по (24) на её ряде.
Ступени независимы (не накопление). Состав ступеней h1 — правило карточки (разд. 3), по решениям h22: K1 — если эффект D1 dev у K22 > 0; F1 — если эффект F22 > 0; G1i, G1g, G1m — если эффект F22 ≤ 0.
Решение пишется один раз в `C12_DECISIONS.json`. Регистрация обязана быть раньше расчёта и раньше решения. Выбор — только dev; full — оценка принятых (70).
"""
from __future__ import annotations

from models_v2.gl3v.t2s4 import reg, sel
from models_v2.gl3v.t3c12 import cal, spec as S

SRC = ("K22", "F22")


def load() -> list:
    return reg.load_decisions(S.DECISIONS)


def dec(k: str) -> dict | None:
    return next((r for r in load() if r["id"] == k), None)


def accepted_ids() -> list:
    return [r["id"] for r in load() if r["accepted"]]


def gain(k: str) -> float | None:
    d = dec(k)
    return None if d is None else float(d["r2"]["gain_pct"])


def h1_runs(k: str) -> bool | None:
    """Правило карточки для ступеней h1: None — решения h22 ещё нет; True/False — ступень запускается или нет. Знак — эффект D1 dev, принята ли ступень h22, не важно."""
    src = {"K1": "K22", "F1": "F22", "G1i": "F22", "G1g": "F22", "G1m": "F22"}[k]
    g = gain(src)
    if g is None:
        return None
    return g > 0 if k in ("K1", "F1") else g <= 0


def cfg_of(k: str) -> S.Cfg:
    return S.cfg_of(k)


def status(k: str) -> str:
    """«принята» | «не принята» | «к счёту» | «ждёт решения K22, F22» | «не запускается (правило карточки)»."""
    d = dec(k)
    if d is not None:
        return "принята" if d["accepted"] else "не принята"
    if S.STAGES[k][0] == 1:
        r = h1_runs(k)
        if r is None:
            return "ждёт решения K22, F22"
        if not r:
            return "не запускается (правило карточки)"
    return "к счёту"


def base_raw(h: int) -> list:
    return sel.raw_frames([[f] for f in S.base_files(h)], h)


def raw_of(k: str, scope: str = "dev") -> tuple:
    h = S.STAGES[k][0]
    return cal.read(S.files(k, scope), S.es_files(k, scope) if (h == 1 and S.own_series(k)) else None, h)


def fin_of(k: str, scope: str = "dev") -> list:
    raw, es = raw_of(k, scope)
    return cal.final_frames(raw, es, dec(k)["pick"], S.label(k), S.STAGES[k][0])


def base_fin(h: int) -> list:
    """Кадры основы: h22 — NOES без калибровки (КЛ0, действующая точная F3 — геометрическое среднее тех же зёрен); h1 — RG4 с K1p в ряду."""
    return [d[cal.KEYS] for d in base_raw(h)]


def decide(k: str) -> dict:
    """Решение ступени k: состояние «к счёту», регистрация пар и готовый ряд dev; запись один раз."""
    st = status(k)
    if st != "к счёту":
        raise SystemExit(f"{k}: решение недопустимо (состояние: {st}) — ничего не записано")
    cfg, h = cfg_of(k), S.STAGES[k][0]
    need = [S.label(k)] + [f"{S.label(k)}.{v}" for v in S.cals(k)]
    miss = [i for i in need if i not in reg.have(h)]
    fs = S.files(k, "dev") + (S.es_files(k, "dev") if (h == 1 and S.own_series(k)) else [])
    if miss or not all(p.exists() for p in fs):
        raise SystemExit(f"{k}: не зарегистрировано {miss} или нет ряда — ничего не записано")
    raw, es = raw_of(k)
    rows, pick = cal.rows_dev(raw, es, S.label(k), k)
    cand = cal.final_frames(raw, es, pick, S.label(k), h)
    base = base_fin(h)
    m, ok = cal.r2(base, cand, h)
    d = {"id": k, "h": h, "cfg": cfg.__dict__, "pick": pick, "cal_rows": rows, "r2": m, "accepted": ok, "dev": sel.m17_pair(raw, cand, h, "dev"),
         "base_dev": sel.m17_pair(base_raw(h), base, h, "dev"), "series_sha": reg.sha_files(S.files(k, "dev", cfg.seeds)), "base_sha": reg.sha_files(S.base_files(h))}
    reg.save_decision(S.DECISIONS, d)
    return d


def models(k: str, scope: str = "dev") -> list:
    """Сведения о моделях ряда: по записи на (зерно, шаг); у K22 своих моделей нет."""
    import json
    if not S.own_series(k):
        return []
    return [dict(m, seed=s) for s in S.SEEDS if S.meta_path(k, scope, s).exists() for m in json.loads(S.meta_path(k, scope, s).read_text())["steps"]]
