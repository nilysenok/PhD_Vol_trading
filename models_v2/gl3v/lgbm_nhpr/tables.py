"""Длинные таблицы приложения (csv) из таблиц потерь: по годам, по бумагам, сводная «два периода × два чтения». Расчёт — `calc`; ключи — `data.load`."""
from __future__ import annotations

import pandas as pd

from . import calc, spec

READ = ("A", "B")


def _models(M: dict, code: str) -> tuple:
    h = spec.FULL[code][2]
    return M[("full", code, "new")], M[("full", f"h{h}", "harj")], M[("full", code, "old")]


def godam(M: dict) -> pd.DataFrame:
    """version, role, year ('2017'…'2025', '2026'), reading, new, harj, old."""
    out = []
    for code, (label, role, _) in spec.FULL.items():
        new, hj, old = _models(M, code)
        for r in READ:
            a, b, c = calc.by_year(new, r), calc.by_year(hj, r), calc.by_year(old, r)
            out += [{"version": code, "label": label, "role": role, "year": str(y), "reading": r, "new": a[y], "harj": b[y], "old": c[y]} for y in a]
    return pd.DataFrame(out)


def bumagam(M: dict) -> pd.DataFrame:
    """version, role, period (два периода full и 'тест 2019'), reading, ticker, new, harj, old (у теста 2019 old пусто — рядов прежних версий нет)."""
    out = []
    for code, (label, role, _) in spec.FULL.items():
        new, hj, old = _models(M, code)
        for p in list(spec.PERIODS)[:2]:
            for r in READ:
                cols = [calc.per_ticker(L, *spec.PERIODS[p][:1], r, spec.PERIODS[p][1]) for L in (new, hj, old)]
                out += _long(code, label, role, p, r, cols)
    for code, (label, role, h) in spec.T19.items():
        new, hj = M[("t19", code, "new")], M[("t19", f"h{h}", "harj")]
        cols = [calc.per_ticker(L, (2019,), "A", spec.B_FULL) for L in (new, hj)] + [None]
        out += _long(code, label, role, "тест 2019", "A", cols)
    return pd.DataFrame(out)


def _long(code, label, role, period, reading, cols) -> list:
    new, hj, old = cols
    return [{"version": code, "label": label, "role": role, "period": period, "reading": reading, "ticker": t, "new": new[t], "harj": hj[t],
             "old": float("nan") if old is None else old[t]} for t in new.index]


def dva(M: dict) -> pd.DataFrame:
    """Сводная: version, label, role, window (три периода full | 'тест 2019'), reading, m17, known (записанное или NaN), n_rows."""
    out = []
    for code, (label, role, _) in spec.FULL.items():
        for p in spec.PERIODS:
            for r in READ:
                L = M[("full", code, "new")]
                out.append({"version": code, "label": label, "role": role, "window": p, "reading": r, "m17": calc.period(L, p, r),
                            "known": spec.KNOWN_NEW.get((code, p, r), float("nan")), "n_rows": calc.n_rows(L, *spec.PERIODS[p][:1], r, spec.PERIODS[p][1])})
    for code, (label, role, _) in spec.T19.items():
        L = M[("t19", code, "new")]
        for r in READ:
            out.append({"version": code, "label": label, "role": role, "window": "тест 2019", "reading": r, "m17": calc.t19(L, r),
                        "known": spec.KNOWN_T19[code], "n_rows": calc.n_rows(L, (2019,), r, spec.B_FULL)})
    return pd.DataFrame(out)


def refuse_if_bad(d: pd.DataFrame, M: dict) -> None:
    """Числа сводной, HAR-J и прежних версий равны записанным до шести знаков (допуск `spec.TOL`)."""
    bad = [f"{r.version} {r.window} {r.reading}: {r.m17:.6f} ≠ {r.known:.6f}" for r in d.itertuples() if r.known == r.known and abs(r.m17 - r.known) > spec.TOL]
    for (h, p, rd), v in spec.KNOWN_HARJ.items():
        got = calc.period(M[("full", f"h{h}", "harj")], p, rd)
        if abs(got - v) > spec.TOL:
            bad.append(f"HAR-J h{h} {p} {rd}: {got:.6f} ≠ {v:.6f}")
    for (code, rd), v in spec.KNOWN_OLD.items():
        got = calc.period(M[("full", code, "old")], "2017–2025", rd)
        if abs(got - v) > spec.TOL:
            bad.append(f"прежняя {code} {rd}: {got:.6f} ≠ {v:.6f}")
    for h, v in spec.KNOWN_HARJ_T19.items():
        got = calc.t19(M[("t19", f"h{h}", "harj")])
        if abs(got - v) > spec.TOL:
            bad.append(f"HAR-J т2019 h{h}: {got:.6f} ≠ {v:.6f}")
    if bad:
        raise ValueError("число не равно записанному: " + "; ".join(bad))
