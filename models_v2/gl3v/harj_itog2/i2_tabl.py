"""HARJ-ITOG2: таблицы 17 тикеров, QLIKE по годам, тест 2019 и сравнения (`TIKERY.csv`, `GODA.csv`, `T2019.csv`, `SVOD.csv`). Вход — кадры рядов движка: Zf[h] — full, Zd[h] — dev, Zt[h] — отдельный прогон 2019 (2018 и 2019)."""
from __future__ import annotations

import pandas as pd

from models_v2.gl3v.harj_itog import it_tabl as IT

from . import i2_metr as M, i2_spec as S


def tikery(Zf: dict, Zd: dict) -> pd.DataFrame:
    """17 бумаг × 3 горизонта, QLIKE dev и full, внизу строка М17 (среднее по 17) — те же столбцы, что у образца."""
    cols = {}
    for h in S.HORIZONS:
        cols[f"h{h}_dev"], cols[f"h{h}_full"] = M.per_ticker(Zd[h], "dev"), M.per_ticker(Zf[h], "full")
    t = pd.DataFrame(cols)
    t.loc["М17"] = t.mean()
    t.index.name = "бумага"
    return t.reset_index()


def goda(Zf: dict) -> pd.DataFrame:
    """По годам 2017–2025 в двух усреднениях (по бумагам — М17 года; по годам — пул строк года) рядом с целями таблицы 3.2; итоги: М17 full, среднее девяти годовых, D1 (функция образца)."""
    return IT.goda({("sel", h, "full"): Zf[h] for h in S.HORIZONS})


def t2019(Zt: dict, Zf: dict) -> pd.DataFrame:
    """Тест 2019 отдельным прогоном (обучение 2014–2017, 2018 — валидация): по бумагам и М17, рядом цель и коридор ±5 %; строки 2019 года общего ряда full — справочно (НЕ тест по определению)."""
    rows = []
    for h in S.HORIZONS:
        sep, val, com = (M.per_ticker(Zt[h], years=[S.TEST_YEAR]), M.per_ticker(Zt[h], years=[S.VAL_YEAR]), M.per_ticker(Zf[h], years=[S.TEST_YEAR]))
        for t in S.TICKERS:
            rows.append({"h": h, "бумага": t, "QLIKE_2019_отдельный_прогон": sep[t], "QLIKE_2018_валидация": val[t], "QLIKE_2019_строки_общего_ряда_справочно": com[t]})
        lo, hi = S.CORRIDOR_2019[h]
        q = float(sep.mean())
        rows.append({"h": h, "бумага": "М17", "цель_2019": S.TEST_GOAL[h], "коридор_2019": f"{lo:.3f}–{hi:.3f}", "QLIKE_2019_отдельный_прогон": q, "QLIKE_2018_валидация": float(val.mean()),
                     "QLIKE_2019_строки_общего_ряда_справочно": float(com.mean()), "отклонение_от_цели_%": 100.0 * (q / S.TEST_GOAL[h] - 1.0), "в_коридоре": lo <= q <= hi,
                     "разность_с_общим_рядом_%": 100.0 * (q / float(com.mean()) - 1.0)})
    return pd.DataFrame(rows)


def _row(name: str, vid: str, F: dict, T: dict, src: str, tsrc: str) -> dict:
    dv = S.deviations(F, T)
    return {"версия": name, "id": vid, **{f"full_h{h}": F[h] for h in S.HORIZONS}, **{f"тест2019_h{h}": T[h] for h in S.HORIZONS}, "тест_2019_это": tsrc,
            **{f"откл_full_h{h}_%": dv[("F", h)] for h in S.HORIZONS}, **{f"откл_тест2019_h{h}_%": dv[("T", h)] for h in S.HORIZONS}, "D_%": S.dist(F, T), "источник_чисел": src}


def svod(F: dict, T: dict) -> pd.DataFrame:
    """Базовая K11.Jl15 (пересчёт) и отдельные строки сравнения — числа ВЗЯТЫ из файлов образца и круга 6, не пересчитывались (в таблице устойчивости они пересчитаны движком и сверены): K5.k1-N-W6, K5.k1-W6, формула 2.6 (K3.S1), точные версии."""
    sv = pd.read_csv(S.ITOG_DOCS / "SVOD.csv", comment="#")
    k6 = pd.read_csv(S.ROOT / "docs/plany/harj/POD/K6/STUPENI.csv")
    k6 = k6[k6["id"] == "K5.k1-W6"].iloc[0]
    sep, com = "отдельный прогон", "строка 2019 общего ряда full (справочно; отдельный прогон не делался)"
    rows = [_row("базовая HAR-J (решение владельца 04.12.2026)", S.SEL_ID, F, T, "пересчёт движком `harj_pod` (POD/K11)", sep)]
    rows.append(_row("K5.k1-N-W6 (прежняя базовая; корень, один скачок, непересекающиеся окна) — строка сравнения", "K5.k1-N-W6", *_from_svod(sv, "K5.k1-N-W6", "2019_отдельный_прогон"), "ITOG/SVOD.csv", sep))
    rows.append(_row("K5.k1-W6 (корень, один скачок, пересекающиеся окна, 6 лет)", "K5.k1-W6", {h: float(k6[f"full_h{h}"]) for h in S.HORIZONS}, {h: float(k6[f"test2019_h{h}"]) for h in S.HORIZONS}, "POD/K6/STUPENI.csv", sep))
    rows.append(_row("формула 2.6 по тикерам (логарифмы, пять скачков)", "K3.S1", *_from_svod(sv, "K3.S1", "2019_отдельный_прогон"), "ITOG/SVOD.csv", sep))
    ex = sv[sv["версия"] == "точная версия"].set_index("h")
    rows.append(_row("точная версия (T1-FULL-FINAL+КЛ1 / T1c10.E1+КЛ1 / UPR8.HJ22.N1)", "по горизонтам: " + " / ".join(ex["id"]), {h: float(ex.loc[h, "М17_full"]) for h in S.HORIZONS},
                     {h: float(ex.loc[h, "2019_строки_ряда_full"]) for h in S.HORIZONS}, "ITOG/SVOD.csv", com))
    return pd.DataFrame(rows)


def _from_svod(sv: pd.DataFrame, vid: str, col: str) -> tuple:
    d = sv[sv["id"] == vid].set_index("h")
    return {h: float(d.loc[h, "М17_full"]) for h in S.HORIZONS}, {h: float(d.loc[h, col]) for h in S.HORIZONS}
