"""HARJ-CENTR: три версии рядом — базовая K11.Jl15, кандидат по правилу и вторая клетка с планкой 1 (не счётный модуль; считать новых клеток нечего). Источники чисел:
кандидат и вторая клетка — `K<N>/STUPENI.csv` (до 2025, тест 2019, чтение Б), `K<N>/PERIOD_B.csv` (до 03.02.2026 и январь–февраль 2026, команда `--period-b`) и их ряды full 2017–2025 (среднее девяти годовых);
базовая — `ITOG2/PERIOD_CHISLA.csv` и `ITOG2/PERIOD_GODA.csv` (только чтение). Определение одно: среднее девяти годовых М17 — функция проекта `pd_metr.m17_years` по годам 2017–2025; D — `ct_metr.dist`.
Буква «Б» — только чтение Б (чат XGBoost); базовая в подписях — «баз.», кандидат — «канд.», вторая клетка — «2-я»."""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.harj_pod import pd_metr as PM

from . import ct_metr as M, ct_sosedi as N, ct_spec as S, ct_vybor as V

H = S.HORIZONS
YEARS = tuple(range(2017, 2026))
ITOG2 = S.DOCS.parent / "ITOG2"
SECOND = "K15.L6250.J1-5-6-8-10-12.W62.U125"  # вторая клетка с планкой 1: карточка круга 16, раздел «Правило» (найдена кругом 15, кандидатом по правилу не становится)
SHORT = (("баз.", S.BASE_ID), ("канд.", None), ("2-я", SECOND))
READINGS = (("чтение А, до 2025", "A"), ("чтение А, до 03.02.2026", "B"), ("среднее по годам (9 лет)", "G"), ("чтение Б (оба периода)", "CB"))


def rule_candidate() -> str:
    """Кандидат по правилу: выбор по клеткам кругов отбора 12–14 (`ct_vybor.for_circle`)."""
    df = N.load_circles()
    return V.for_circle(V.BEZ_VYBORA[0], df, N.computed(df))["kand"]["id"]


def mean9(fr: pd.DataFrame) -> float:
    """Среднее девяти годовых М17 (2017–2025, год по дате прогноза); 2026 в среднее не входит."""
    return float(np.mean([PM.m17_years(fr, [y]) for y in YEARS]))


def _csv(path) -> pd.DataFrame:
    return pd.read_csv(path, comment="#")


def base() -> dict:
    c, g = _csv(ITOG2 / "PERIOD_CHISLA.csv"), _csv(ITOG2 / "PERIOD_GODA.csv")
    f, t = c[c["число"] == "full"].set_index("h"), c[c["число"] == "тест 2019"].set_index("h")
    j = g[g["строка"] == "янв–фев 2026"].set_index("h")
    return {"id": S.BASE_ID, "key": S.BASE_KEY, "krug": 11, "A": {h: float(f.loc[h, "до_2025"]) for h in H}, "T": {h: float(t.loc[h, "до_2025"]) for h in H}, "B": {h: float(f.loc[h, "до_03.02.2026"]) for h in H},
            "G": {h: float(f.loc[h, "среднее_по_годам_9"]) for h in H}, "CB": {h: float(f.loc[h, "чтение_Б"]) for h in H}, "jf": {h: (int(j.loc[h, "дат"]), int(j.loc[h, "строк"]), int(j.loc[h, "замен"]), float(j.loc[h, "М17"])) for h in H}}


def cell(cid: str) -> dict:
    n = int(cid[1:].split(".")[0])
    st, pb = pd.read_csv(S.docs(n) / "STUPENI.csv", dtype={"lagi": str}), pd.read_csv(S.docs(n) / "PERIOD_B.csv")
    r, p = st[st["id"] == cid], pb[pb["id"] == cid].set_index("h")
    if r.empty or len(p) != len(H):
        S.die(f"{cid}: нет строки в K{n}/STUPENI.csv или трёх строк в K{n}/PERIOD_B.csv (команда --period-b)")
    r = r.iloc[0]
    full = {h: pd.read_parquet(S.out(n) / f"{cid}.h{h}.full.parquet") for h in H}
    if any(pd.to_datetime(d["date"]).dt.year.max() > 2025 for d in full.values()):
        S.die(f"{cid}: в ряду full есть год позже 2025")
    return {"id": cid, "key": N.key_of_row(r), "krug": n, "A": {h: float(r[f"full_h{h}"]) for h in H}, "T": {h: float(r[f"test2019_h{h}"]) for h in H}, "B": {h: float(p.loc[h, "m17_2017_03022026"]) for h in H},
            "G": {h: mean9(full[h]) for h in H}, "CB": {h: float(r[f"full_B_h{h}"]) for h in H}, "jf": {h: (None, int(p.loc[h, "strok_2026"]), int(p.loc[h, "zamen_2026"]), float(p.loc[h, "m17_yanvar_fevral_2026"])) for h in H}}


def versions() -> list:
    """[(подпись, данные версии)] в порядке: базовая, кандидат, вторая клетка."""
    cand = rule_candidate()
    out = []
    for lab, cid in SHORT:
        out.append((lab, base() if cid == S.BASE_ID else cell(cid or cand)))
    b = out[0][1]["jf"]
    for lab, v in out[1:]:
        if any(v["jf"][h][1] != b[h][1] for h in H):
            S.die(f"{v['id']}: число строк января–февраля 2026 не равно базовой (панель одна)")
        v["jf"] = {h: (b[h][0],) + v["jf"][h][1:] for h in H}  # число дат — по базовой (та же панель)
    return out


def deviations(v: dict, reading: str) -> dict:
    """{('F', h) | ('T', h): отклонение, %} для чтения: A (до 2025), B (до 03.02.2026), G (среднее девяти годовых), CB (чтение Б)."""
    return M.deviations(v[reading], v["T"])


def dist(v: dict, reading: str) -> float:
    return M.dist(v[reading], v["T"])


def plank_d(d: float):
    """Планка по D одной (как в `ITOG2/PERIOD_D.csv`): 2 — D ≤ 1 %, 1 — D ≤ 1,5 %, 0 — D ≤ 2 %; иначе None; граница включается."""
    ok = [b for b, lim in M.BANDS.items() if d <= lim + M.EPS_BAND]
    return max(ok) if ok else None


def neighbors(v: dict) -> dict:
    """Соседи версии по посчитанным клеткам кругов ≥ 12 и базовой: {'vsego', 'poschitano', 'v2', 'v3', ...} (`ct_sosedi.summary`)."""
    return N.summary(N.rows_of(v["key"], N.computed(N.load_circles())))
