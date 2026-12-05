"""Проверка сдвига внешних рядов (Д1, `.claude/rules/dannye.md`): корреляция признака ряда на сессии d с рыночной ln RV сессии d + s, s = −2, −1, 0, +1 (s = +1 — будущее).

Признак ряда (после объявленного сдвига) проходит, если максимум корреляции не на s = +1. Проверяются уровень и приращение (разность соседних сессий); ряд проходит, если оба. Для рядов со сдвигом 1
дополнительно печатается строка «сырой» (сдвиг 0) — она показывает, что без сдвига максимум приходится на будущее. Только dev (даты ≤ 31.12.2021). Файлов не пишет (запись — `outputs`).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.lgbm_h22v import vneshnie as V

SHIFTS = (-2, -1, 0, 1)
# ряд → признак для проверки (уровень): имя формы и функция от таблиц ряда (индекс — сессии календаря после сдвига)
FORMS = {
    "RVI": ("ln RVI", lambda g, c: np.log(g("RVI", "close"))),
    "IMOEX": ("ln(High/Low) IMOEX", lambda g, c: np.log(g("IMOEX", "high") / g("IMOEX", "low"))),
    "RTSI": ("|Δ ln RTSI|", lambda g, c: np.log(g("RTSI", "close")).diff().abs()),
    "USD_CB": ("|Δ ln USD ЦБ|", lambda g, c: np.log(g("USD_CB", "rub_per_usd")).diff().abs()),
    "USD_BIRZH": ("|Δ ln USD биржевой|", lambda g, c: np.log(g("USD_BIRZH", "close")).diff().abs()),
    "VIX": ("ln VIX", lambda g, c: np.log(g("VIX", "value"))),
    "OVX": ("ln OVX", lambda g, c: np.log(g("OVX", "value"))),
    "VXEEM": ("ln VXEEM", lambda g, c: np.log(g("VXEEM", "value"))),
    "BRENT": ("ln Brent", lambda g, c: np.log(g("BRENT", "value"))),
}


def corr_row(x: pd.Series, m: pd.Series) -> dict:
    """{s: корреляция Пирсона x(d) с m(d + s)} по парам, где оба значения есть; плюс число пар и s максимума."""
    out, n = {}, {}
    for s in SHIFTS:
        d = pd.concat([x, m.shift(-s)], axis=1).dropna()
        out[s], n[s] = (float(np.corrcoef(d.iloc[:, 0], d.iloc[:, 1])[0, 1]) if len(d) > 30 else float("nan")), len(d)
    best = max(SHIFTS, key=lambda s: -np.inf if np.isnan(out[s]) else abs(out[s]))  # максимум модуля: знак связи у рядов разный (Brent — отрицательный)
    return {**{f"s{s:+d}": out[s] for s in SHIFTS}, "n": n[0], "argmax": best}


def check(x: pd.Series, m: pd.Series, name: str, form: str, lag: int, tag: str) -> list:
    """Две строки (уровень, приращение) для признака x (индекс — сессии)."""
    rows = []
    for kind, xx, mm in (("уровень", x, m), ("приращение", x.diff(), m.diff())):
        r = corr_row(xx, mm)
        rows.append({"ряд": name, "признак": form, "вид": kind, "сдвиг_сессий": lag, "строка": tag, **r, "вердикт": "пройден" if r["argmax"] <= 0 else "НЕ пройден (максимум на будущем)"})
    return rows


def table(mkt: pd.Series) -> pd.DataFrame:
    """Таблица SDVIG: объявленный сдвиг для всех рядов, «сырой» для рядов со сдвигом 1, премия RVI (производный признак)."""
    cal, rows = mkt.index, []
    for name, (form, fn) in FORMS.items():
        for lag, tag in ((V.SERIES[name][3], "объявленный"),) + (((0, "сырой (справка)"),) if V.SERIES[name][3] == 1 else ()):
            cache = {}

            def g(nm, col, lag=lag, cache=cache):
                if (nm, col) not in cache:
                    cache[nm, col] = V.on_calendar(V.read_ext(nm)[col], cal, lag)[0]
                return cache[nm, col]
            x = fn(g, cal).astype(float)
            rows += check(x, mkt, name, form, lag, tag)
    F, _ = V.features(mkt)
    rows += check(F["prem"], mkt, "RVI", "премия RVI к реализованной за 22 сессии", 0, "объявленный")
    return pd.DataFrame(rows)


def passed(T: pd.DataFrame) -> dict:
    """{ряд: прошёл (оба вида при объявленном сдвиге)}; премия RVI — отдельным ключом «RVI.prem»."""
    d = T[T["строка"] == "объявленный"]
    out = {nm: bool((g["вердикт"] == "пройден").all()) for nm, g in d[d["признак"] != "премия RVI к реализованной за 22 сессии"].groupby("ряд")}
    out["RVI.prem"] = bool((d[d["признак"].str.startswith("премия")]["вердикт"] == "пройден").all())
    return out
