"""HARJ-ITOG: ряды прогнозов выбранной версии для чатов гибрида и стратегий (пункт 7): `docs/plany/harj/ITOG/ryady/HARJ_K5.k1-N-W6_h{1,5,22}.parquet|csv` + README.md.
Столбцы: ticker, date, tp, f, rv, step, repl — как у рядов проекта (без n_train). Окно full проекта: 2017–2025 по ГОДУ ДАТЫ ПРОГНОЗА."""
from __future__ import annotations

import hashlib

import pandas as pd

from . import it_metr as M, it_spec as S

COLS = ["ticker", "date", "tp", "f", "rv", "step", "repl"]


def name(h: int, ext: str) -> str:
    return f"HARJ_{S.SEL_ID}_h{h}.{ext}"  # HARJ_K5.k1-N-W6_h1.parquet


def frame(fr: pd.DataFrame) -> pd.DataFrame:
    d = fr[COLS].copy()
    d["date"], d["tp"] = pd.to_datetime(d["date"]), pd.to_datetime(d["tp"])
    return d.sort_values(["ticker", "date"], kind="stable").reset_index(drop=True)


def write(Z: dict, folder=None) -> dict:
    """Пишет parquet и csv; возвращает {имя файла: sha256}."""
    folder = folder or S.RYADY
    folder.mkdir(parents=True, exist_ok=True)
    out = {}
    for h in S.HORIZONS:
        d = frame(Z[("sel", h, "full")])
        d.to_parquet(folder / name(h, "parquet"), index=False)
        d.to_csv(folder / name(h, "csv"), index=False, date_format="%Y-%m-%d")
        out |= {n: sha(folder / n) for n in (name(h, "parquet"), name(h, "csv"))}
    return out


def sha(path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_csv(path) -> pd.DataFrame:
    return pd.read_csv(path, parse_dates=["date", "tp"], float_precision="round_trip")


def m17_self(d: pd.DataFrame) -> float:
    """М17 full из выгруженного файла: функции проекта, окно по году даты прогноза."""
    return M.m17_of(d, "full")


def tp_2026(d: pd.DataFrame) -> int:
    """Строк с датой цели в 2026 году (даты прогноза ≤ 2025; цель закрыта в январе 2026)."""
    return int((d["tp"].dt.year >= 2026).sum())


def readme(Z: dict, shas: dict) -> str:
    q = {h: M.m17_of(frame(Z[("sel", h, "full")]), "full") for h in S.HORIZONS}
    n = {h: len(frame(Z[("sel", h, "full")])) for h in S.HORIZONS}
    k = {h: tp_2026(frame(Z[("sel", h, "full")])) for h in S.HORIZONS}
    sh = "\n".join(f"| `{f}` | `{v}` |" for f, v in sorted(shas.items()))
    selfm = "; ".join(f"h{h} = {q[h]:.6f}" for h in S.HORIZONS)
    return f"""# Ряды прогнозов HAR-J `{S.SEL_ID}` (full, 2017–2025)

Спецификация: HAR-J в корневой форме, оценка по каждому тикеру отдельно (17 регрессий на горизонт и год), один скачок, непересекающиеся окна компонент, скользящее окно оценки 6 лет, фильтр корневой формы. Статус: разработка (выбор по dev, `docs/plany/harj/K5/VYBOR.md`); выборка 2026 не открывалась.

## Файлы

`HARJ_{S.SEL_ID}_h{{1,5,22}}.parquet` и `.csv` (одни и те же данные; csv — полная точность `repr`, даты `ГГГГ-ММ-ДД`). Строк: h1 {n[1]}, h5 {n[5]}, h22 {n[22]}.

| столбец | смысл |
|---|---|
| `ticker` | бумага (17 тикеров MOEX) |
| `date` | дата прогноза t (информация до закрытия дня t включительно) |
| `tp` | дата цели t⁺ — день t+h (h-й торговый день после t) |
| `f` | прогноз RV дня t+h в тех же единицах, что `rv` (дневная RV как в панели проекта, не σ и не годовая); после фильтра |
| `rv` | факт RV дня t+h; строки `rv` ≤ 0 в метрике исключаются функциями проекта |
| `step` | якорь оценки: год, на котором оценена модель (= год даты прогноза) |
| `repl` | `True` — прогноз заменён фильтром на среднее цели обучения бумаги и якоря (границы — min и max цели обучения; ŷ ≤ 0 и не конечный ŷ тоже замена) |

## Правило обучения

Модель года Y учится на парах бумаги с датой t ≤ 31.12.(Y−2), датой цели раньше 01.01.Y, без дефектных пар (круг 2); окно — 6 лет (даты строго позже 31.12.(Y−2) минус 6 лет); не меньше 250 пар на бумагу. Прогноз года Y — одна оценка на весь год. Признаки: корни RV дня, среднего t−1…t−4, среднего t−5…t−21 (непересекающиеся окна) и корень скачка; форма — корень, F = ŷ².

## Фильтр

Прогноз вне [min, max] корня цели обучения бумаги и якоря (или не конечный) заменяется средним той цели; замен на full: см. столбец `repl` (h1 {int(Z[('sel', 1, 'full')]['repl'].sum())}, h5 {int(Z[('sel', 5, 'full')]['repl'].sum())}, h22 {int(Z[('sel', 22, 'full')]['repl'].sum())}). Без фильтра результат другой — `ITOG.md`, раздел 4; фильтр — часть спецификации, ряды выложены с ним.

## Строки с датой цели в 2026 году

Окно full проекта — по году ДАТЫ ПРОГНОЗА (2017–2025), поэтому в ряды входят последние дни декабря 2025 года, цель которых закрыта в январе 2026: их `tp` в 2026 (строк: h1 {k[1]}, h5 {k[5]}, h22 {k[22]}); `rv` в них — уже наблюдённая цель. Для расчёта без этих строк — отбор `tp <= '2025-12-31'`; в метрике проекта они остаются.

## Самопроверка

М17 full (среднее по 17 бумагам среднего QLIKE бумаги за 2017–2025; QLIKE = r − ln r − 1, r = rv/f): {selfm}. Читать ряд и сверять:

```python
import pandas as pd
from models_v2.gl3v.harj_h1 import metr
d = pd.read_parquet("docs/plany/harj/ITOG/ryady/HARJ_{S.SEL_ID}_h22.parquet")
print(metr.m17_of(d[["date", "ticker", "rv", "f", "tp"]], "full"))  # 0.866690…
```

## sha256

| файл | sha256 |
|---|---|
{sh}
"""
