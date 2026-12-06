"""HARJ-ITOG2: тексты сборки по версии (`i2_versiya`): таблица чисел в чтении Б, расшифровка имени и README каталога `ryady/` (схема как у базовой — `docs/plany/harj/ITOG2/ryady/README.md`; sha256 всех файлов списком «файл — sha256» в блоке кода;
примеры чтения и контрольные М17 — из таблиц этой же сборки; правило суммы рядов из `STUPENI.csv` объяснено и сверено, если клетка есть в `CENTR/K{круг}/STUPENI.csv`). Первая строка и оговорки `ITOG.md` — `i2_vers_nachalo` (из модуля, не из файла).
Таблицы — не шире 60 знаков (`i2_md`)."""
from __future__ import annotations

import hashlib
import re

import numpy as np
import pandas as pd

from . import i2_md as MD, i2_metr as M, i2_ryady as X, i2_spec as S, i2_tekst5 as T5, i2_vers_info as VI


def chtenie_b(tabs: dict) -> str:
    """Шесть чисел в чтении Б (чат XGBoost: без строк с датой цели позже 31.12.2025) и отклонения; у теста 2019 оба чтения равны."""
    c = tabs["PERIOD_CHISLA.csv"]
    name = [f"h{h} {k}".replace("тест 2019", "т2019") for h, k in zip(c["h"], c["число"])]
    v = pd.DataFrame({"число": name, "цель": [f"{x:.3f}" for x in c["цель"]], "чтение Б": [f"{x:.6f}" for x in c["чтение_Б"]], "откл., %": [T5.pc(x) for x in c["откл_чтение_Б_%"]]})
    return MD.md(v)


def decode(vid: str) -> str:
    m = re.fullmatch(r"K\d+\.L(\d+)\.J(\d+(?:-\d+)*)\.W(\d+)\.U(\d+)", vid)
    if not m:
        return f"версия `{vid}`"
    lags = ", ".join(m[2].split("-")) if m[2] != "0" else "лагов нет"
    return f"версия `{vid}`: степень формы {int(m[1]) / 1e4:g}; J_t и лаги {lags}; окно оценки {m[3]} мес.; порог фильтра {int(m[4]) / 100:g}"


def series_sha(fr: pd.DataFrame) -> str:
    """Сумма ряда движка из `STUPENI.csv` (столбцы `sha_full_h*`; правило `harj_centr/ct_dvizhok.py: series_sha`): sha256 по столбцам бумага, дата, прогноз `f` (побитно), признак замены — в порядке (бумага, дата)."""
    d = fr.sort_values(["ticker", "date"], kind="stable").reset_index(drop=True)
    hh = hashlib.sha256()
    hh.update("\n".join(d["ticker"].astype(str)).encode())
    hh.update(pd.to_datetime(d["date"]).to_numpy("datetime64[ns]").tobytes())
    hh.update(np.ascontiguousarray(d["f"].to_numpy(dtype=float)).tobytes())
    hh.update(d["repl"].to_numpy(dtype=np.uint8).tobytes())
    return hh.hexdigest()


def origin(vid: str, Zraw: dict) -> str:
    """Откуда ряды и как сверены с движком: клетка есть в `CENTR/K{круг}/STUPENI.csv` — правило суммы и результат сверки по горизонтам; иначе — без сверки."""
    row, n = VI.stupeni(vid), VI.round_of(vid)
    if row is None:
        return "Ряды версии получены вне этого пакета; сверки с `STUPENI.csv` нет (клетки нет в `CENTR/`)."
    ok = {h: series_sha(Zraw[h]) == row[f"sha_full_h{h}"] for h in S.HORIZONS}
    res = ", ".join(f"h{h} — {'совпала' if v else 'НЕ совпала'}" for h, v in ok.items())
    return (f"Ряды получены движком `harj_centr` (карточка `docs/plany/harj/CENTR/K{n}/KARTOCHKA.md`). Сверка с движком: в `CENTR/K{n}/STUPENI.csv` у клетки записаны суммы рядов `sha_full_h1`, `sha_full_h5`, `sha_full_h22` — "
            f"это **не sha256 файла**, а sha256 по столбцам `ticker`, `date`, `f` (побитно) и `repl` ряда движка в порядке (бумага, дата) (`harj_centr/ct_dvizhok.py`, `series_sha`); с суммами файлов из списка ниже они не совпадают, и это нормально. "
            f"Сумма по правилу, посчитанная по файлам full этой версии, сверена с записью в `STUPENI.csv`: {res}.")


def intro(vid: str) -> str:
    role = VI.role(vid)
    lab = {"кандидат": "кандидат, не базовая (базовая HAR-J — K11.Jl15 до решения владельца)", "вторая клетка": "вторая клетка, не кандидат по правилу и не базовая (базовая HAR-J — K11.Jl15 до решения владельца)",
           "версия": "версия, не базовая (базовая HAR-J — K11.Jl15 до решения владельца)", "базовая": "копия рядов базовой"}[role]
    return f"Статус: разработка; **{lab}**; отложенная выборка (с 02.03.2026) не открывалась."


def readme(vid: str, Zf: dict, Zt: dict, shas: dict, tabs: dict, rdir: str, Zraw: dict) -> str:
    """README каталога `ryady/` (`rdir` — путь каталога в примерах): схема, строки и замены, происхождение и сверка рядов, примеры чтения с контрольными числами, sha256 всех файлов; `Zraw` — ряды full как в каталоге рядов."""
    fr, ft = {h: X.frame(Zf[h]) for h in S.HORIZONS}, {h: X.frame_t(Zt[h]) for h in S.HORIZONS}
    c = tabs["PERIOD_CHISLA.csv"]
    ca, cb = c[c["число"] == "full"].set_index("h"), c[c["число"] == "тест 2019"].set_index("h")
    n = ", ".join(f"h{h} {len(fr[h])} (замен {int(fr[h]['repl'].sum())})" for h in S.HORIZONS)
    nt = ", ".join(f"h{h} {len(ft[h])} (val2018 {int((ft[h]['rol'] == 'val2018').sum())}, test2019 {int((ft[h]['rol'] == 'test2019').sum())}; замен {int(ft[h]['repl'].sum())})" for h in S.HORIZONS)
    qa = "; ".join(f"h{h} = {ca.loc[h, 'до_2025']:.6f}" for h in S.HORIZONS)
    qb = "; ".join(f"h{h} = {ca.loc[h, 'чтение_Б']:.6f}" for h in S.HORIZONS)
    qt = "; ".join(f"h{h} = {cb.loc[h, 'до_2025']:.6f}" for h in S.HORIZONS)
    p, ex = f"{rdir}/HARJ_{vid}", M.m17(fr[22])
    return f"""# Ряды прогнозов и потери HAR-J, {decode(vid)}

{intro(vid)} Прогнозы 2026 года (якорь 2026, дата цели не позже 03.02.2026) — отдельный каталог `../ryady_2026/` (там свой `README.md` с sha256).

{origin(vid, Zraw)}

## Файлы

- `HARJ_{vid}_h{{1,5,22}}.parquet` и `.csv` — full (даты прогноза 2017–2025, год по дате прогноза). Строк: {n}.
- `HARJ_{vid}_T2019_h{{1,5,22}}.parquet` и `.csv` — отдельный прогон теста 2019 (обучение 2014–2017, цель ≤ 31.12.2017; 2018 — валидация, 2019 — тест). Строк: {nt}.
- `HARJ_{vid}_POTERI_full_h{{1,5,22}}.*` и `HARJ_{vid}_POTERI_T2019_h{{1,5,22}}.*` — дневные потери QLIKE (full и тест 2019 — разными файлами).

Схема — как у базовой (`docs/plany/harj/ITOG2/ryady/README.md`): столбцы рядов `ticker, date, tp, f, rv, step, repl` (тест 2019 — плюс `rol`); `repl` — прогноз заменён фильтром; в файлах потерь добавлены `loss` (QLIKE = r − ln r − 1, r = rv / f; пусто при rv ≤ 0), `god` (год даты прогноза), `v_m17` (строка входит в М17, чтение А), `tp_le_2025` (дата цели не позже 31.12.2025, чтение Б), у теста — `rol`. Строки rv ≤ 0 остаются в файле. Доля замен — замены / все строки ряда.

## Самопроверка

М17 (среднее по 17 бумагам среднего QLIKE бумаги), чтение А, 2017–2025: {qa}. Чтение Б (без строк с датой цели после 31.12.2025): {qb}. Тест 2019: {qt}.

```python
import pandas as pd
d = pd.read_parquet("{p}_POTERI_full_h22.parquet")
A = d[d["v_m17"]].groupby("ticker")["loss"].mean().mean()                      # чтение А: {ca.loc[22, 'до_2025']:.6f}
B = d[d["v_m17"] & d["tp_le_2025"]].groupby("ticker")["loss"].mean().mean()   # чтение Б: {ca.loc[22, 'чтение_Б']:.6f}
t = pd.read_parquet("{p}_POTERI_T2019_h22.parquet")
T = t[t["v_m17"]].groupby("ticker")["loss"].mean().mean()                      # тест 2019: {cb.loc[22, 'до_2025']:.6f}
```

Ряд d_t для теста Дибольда — Мариано собирается по двум файлам потерь так же, как у базовой (общие строки окна М17, вес строки 1 / (17 · n бумаги)); готовая таблица теста против базовой — `../DM_S_BAZOVOJ.csv`, `../ITOG.md`, раздел «Отличие от базовой».

Контроль М17 по ряду прогнозов `{p}_h22.parquet` (функции проекта): {ex:.6f}.

## sha256

Контрольные суммы (файл — сумма):

{X.sha_list(shas, lambda f: True)}
"""
