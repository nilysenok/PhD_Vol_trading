"""T3C11: решения ступеней. Каждая ступень — R2 против основы (h22: `T3c3.NOES` со своей КЛ по (24); h1: `T3c2.RG4` с K1p в ряду), три парных зерна, КЛ ступени по (24) на её ряде.
Ступени независимы (не накопление); TX1 (h1) — год Y−1 в обучении + источник: из решённых E1, Q1, EQ1 те, у которых эффект D1 dev > 0, берётся с наименьшим М17 dev (правило карточки, разд. 3);
если таких нет — TX1 не запускается. Решение пишется один раз в `C11_DECISIONS.json`. Регистрация обязана быть раньше расчёта и раньше решения. Выбор — только dev; full — оценка принятых (70).
"""
from __future__ import annotations

from models_v2.gl3v.t2s4 import reg, sel
from models_v2.gl3v.t3c11 import cal, spec as S

SRC = ("E1", "Q1", "EQ1")


def load() -> list:
    return reg.load_decisions(S.DECISIONS)


def dec(k: str) -> dict | None:
    return next((r for r in load() if r["id"] == k), None)


def accepted_ids() -> list:
    return [r["id"] for r in load() if r["accepted"]]


def tx1_source() -> str | None:
    """Источник TX1 по правилу карточки: среди решённых E1, Q1, EQ1 с эффектом D1 dev > 0 — наименьший М17 dev; ничья — первая по порядку E1, Q1, EQ1; нет такой — None."""
    ds = [dec(k) for k in SRC]
    if any(d is None for d in ds):
        raise SystemExit("TX1: источники E1, Q1, EQ1 ещё не решены — ничего не записано")
    ok = [d for d in ds if d["r2"]["gain_pct"] > 0]
    return min(ok, key=lambda d: d["dev"]["M17"])["id"] if ok else None


def cfg_of(k: str) -> S.Cfg:
    if k != "TX1":
        return S.cfg_of(k)
    src = tx1_source()
    if src is None:
        raise SystemExit("TX1: правило карточки не оставило источника — ступень не запускается")
    c = S.cfg_of(src)
    return S.cfg_of("TX1", ew=c.ew, ql=c.ql)


def status(k: str) -> str:
    """«принята» | «не принята» | «к счёту» | «ждёт решения E1, Q1, EQ1» | «не запускается (правило карточки)»."""
    d = dec(k)
    if d is not None:
        return "принята" if d["accepted"] else "не принята"
    if k == "TX1":
        if any(dec(x) is None for x in SRC):
            return "ждёт решения E1, Q1, EQ1"
        if tx1_source() is None:
            return "не запускается (правило карточки)"
    return "к счёту"


def base_raw(h: int) -> list:
    return sel.raw_frames([[f] for f in S.base_files(h)], h)


def raw_of(k: str, scope: str = "dev") -> tuple:
    h = S.STAGES[k][0]
    return cal.read(S.files(k, scope), S.es_files(k, scope) if h == 1 else None, h)


def fin_of(k: str, scope: str = "dev") -> list:
    raw, es = raw_of(k, scope)
    return cal.final_frames(raw, es, dec(k)["pick"], S.label(k), S.STAGES[k][0])


def base_fin(h: int, pick: str | None = None) -> tuple:
    """(кадры основы с КЛ, выбранная КЛ, строки КЛ или None): h22 — КЛ NOES по (24) на её ряде; h1 — K1p в ряду, КЛ не выбирается."""
    raw = base_raw(h)
    if h == 1:
        return [d[cal.KEYS] for d in raw], "K1p (в ряду)", None
    rows, p = cal.rows_dev(raw, None, S.BASE[h][0], h) if pick is None else (None, pick)
    return cal.final_frames(raw, None, p, S.BASE[h][0], h), p, rows


def decide(k: str) -> dict:
    """Решение ступени k: состояние «к счёту», регистрация пар и готовый ряд dev; запись один раз."""
    st = status(k)
    if st != "к счёту":
        raise SystemExit(f"{k}: решение недопустимо (состояние: {st}) — ничего не записано")
    cfg, h = cfg_of(k), S.STAGES[k][0]
    need = [S.label(k)] + [f"{S.label(k)}.{v}" for v in S.CALS[h]]
    miss = [i for i in need if i not in reg.have(h)]
    if miss or not all(p.exists() for p in S.files(k, "dev") + (S.es_files(k, "dev") if h == 1 else [])):
        raise SystemExit(f"{k}: не зарегистрировано {miss} или нет ряда — ничего не записано")
    raw, es = raw_of(k)
    rows, pick = cal.rows_dev(raw, es, S.label(k), h)
    cand = cal.final_frames(raw, es, pick, S.label(k), h)
    base, bpick, brows = base_fin(h)
    m, ok = cal.r2(base, cand, h)
    braw = base_raw(h)
    d = {"id": k, "h": h, "cfg": cfg.__dict__, "pick": pick, "cal_rows": rows, "base_pick": bpick, "base_cal_rows": brows, "r2": m, "accepted": ok,
         "dev": sel.m17_pair(raw, cand, h, "dev"), "base_dev": sel.m17_pair(braw, base, h, "dev"), "series_sha": reg.sha_files(S.files(k, "dev", cfg.seeds)),
         "base_sha": reg.sha_files(S.base_files(h))}
    if k == "TX1":
        d["source"] = tx1_source()
    reg.save_decision(S.DECISIONS, d)
    return d


def models(k: str, scope: str = "dev") -> list:
    """Сведения о моделях ряда: по записи на (зерно, шаг)."""
    import json
    return [dict(m, seed=s) for s in S.SEEDS if S.meta_path(k, scope, s).exists() for m in json.loads(S.meta_path(k, scope, s).read_text())["steps"]]
