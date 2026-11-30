"""T3C14: решения ступеней. Каждая — R2 против основы (`T3c2.RG4` с K1p в ряду), три парных зерна, КЛ ступени по (24) на её собственном ряде; ступени независимы (не накопление).
Состав ступеней (карточка, разд. 3): F23, F15, G5, G22 — безусловно; G522 — если эффект D1 dev (`r2.gain_pct`) > 0 и у G5, и у G22 (принята ступень или нет — не важно);
TR — ровно один вариант: родитель — ступень с наибольшим `gain_pct` среди решённых F23, F15, G5, G22, G522, если он > 0 (ничья — по порядку списка); иначе TR не запускается.
Решение пишется один раз в `C14_DECISIONS.json`; регистрация раньше расчёта и раньше решения. Выбор — только dev; full — оценка принятых (70).
"""
from __future__ import annotations

import json

from models_v2.gl3v.t2s4 import reg, sel
from models_v2.gl3v.t3c14 import cal, spec as S

NOT_RUN = "не запускается (правило карточки)"


def load() -> list:
    return reg.load_decisions(S.DECISIONS)


def dec(k: str) -> dict | None:
    return next((r for r in load() if r["id"] == k), None)


def accepted_ids() -> list:
    return [r["id"] for r in load() if r["accepted"]]


def gain(k: str) -> float | None:
    d = dec(k)
    return None if d is None else float(d["r2"]["gain_pct"])


def g522_runs() -> bool | None:
    """None — решений G5, G22 ещё нет; иначе запускается ли G522 (оба эффекта > 0)."""
    a, b = gain("G5"), gain("G22")
    return None if a is None or b is None else (a > 0 and b > 0)


def parent() -> str | None:
    """Родитель TR: ступень с наибольшим эффектом среди решённых источников, если он > 0; иначе None. Ничья — первая в порядке `SOURCES`."""
    g = {k: gain(k) for k in S.SOURCES if gain(k) is not None}
    if not g:
        return None
    best = max(g, key=lambda k: (g[k], -S.SOURCES.index(k)))
    return best if g[best] > 0 else None


def _resolved(k: str) -> bool:
    return dec(k) is not None or (k == "G522" and g522_runs() is False)


def status(k: str) -> str:
    """«принята» | «не принята» | «к счёту» | «ждёт решения …» | «не запускается (правило карточки)»."""
    d = dec(k)
    if d is not None:
        return "принята" if d["accepted"] else "не принята"
    if k in S.FIRST:
        return "к счёту"
    if k == "G522":
        r = g522_runs()
        return "ждёт решения G5, G22" if r is None else ("к счёту" if r else NOT_RUN)
    if not all(_resolved(s) for s in S.SOURCES):
        return "ждёт решения F23, F15, G5, G22, G522"
    return "к счёту" if parent() == S.STAGES[k][3] else NOT_RUN


def base_raw() -> list:
    return sel.raw_frames([[f] for f in S.base_files()], S.H)


def base_fin() -> list:
    """Кадры основы: `T3c2.RG4` с K1p в ряду (= F2f на dev)."""
    return [d[cal.KEYS] for d in base_raw()]


def raw_of(k: str, scope: str = "dev", perm: bool = False) -> tuple:
    return cal.read(S.files(k, scope, S.SEEDS, perm), S.es_files(k, scope, S.SEEDS, perm), S.H)


def fin_of(k: str, scope: str = "dev") -> list:
    raw, es = raw_of(k, scope)
    return cal.final_frames(raw, es, dec(k)["pick"], S.label(k), S.H)


def decide(k: str) -> dict:
    """Решение ступени k: состояние «к счёту», регистрация пар и готовый ряд dev; запись один раз."""
    st = status(k)
    if st != "к счёту":
        raise SystemExit(f"{k}: решение недопустимо (состояние: {st}) — ничего не записано")
    cfg = S.cfg_of(k)
    need = [S.label(k)] + [f"{S.label(k)}.{v}" for v in S.CALS]
    miss = [i for i in need if i not in reg.have(S.H)]
    if miss or not all(p.exists() for p in S.files(k, "dev") + S.es_files(k, "dev")):
        raise SystemExit(f"{k}: не зарегистрировано {miss} или нет ряда — ничего не записано")
    raw, es = raw_of(k)
    rows, pick = cal.rows_dev(raw, es, S.label(k))
    cand = cal.final_frames(raw, es, pick, S.label(k), S.H)
    base = base_fin()
    m, ok = cal.r2(base, cand, S.H)
    d = {"id": k, "h": S.H, "cfg": cfg.__dict__, "pick": pick, "cal_rows": rows, "r2": m, "accepted": ok, "dev": sel.m17_pair(raw, cand, S.H, "dev"),
         "base_dev": sel.m17_pair(base_raw(), base, S.H, "dev"), "series_sha": reg.sha_files(S.files(k, "dev")), "base_sha": reg.sha_files(S.base_files("dev"))}
    p = S.STAGES[k][3]
    if p:  # справочно (не решение): TR против своего родителя
        d["parent"], d["vs_parent"] = p, cal.r2(fin_of(p), cand, S.H)[0]
    reg.save_decision(S.DECISIONS, d)
    return d


def models(k: str, scope: str = "dev") -> list:
    """Сведения о моделях ряда: по записи на (зерно, шаг)."""
    return [dict(m, seed=s) for s in S.SEEDS if S.meta_path(k, scope, s).exists() for m in json.loads(S.meta_path(k, scope, s).read_text())["steps"]]
