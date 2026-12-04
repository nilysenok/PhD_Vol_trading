"""HARJ-ITOG2: ряды прогнозов версии K11.Jl15 для чатов гибрида и стратегий: `docs/plany/harj/ITOG2/ryady/HARJ_K11.Jl15_h{1,5,22}.parquet|csv` + README.md. Столбцы и формат — как у `docs/plany/harj/ITOG/ryady/`
(ticker, date, tp, f, rv, step, repl): потребитель заменяет файл без правки кода; признак замены фильтром — столбец `repl`. Окно full проекта: 2017–2025 по ГОДУ ДАТЫ ПРОГНОЗА.
Ряды отдельного прогона 2019 (2018 и 2019 одной оценкой, все столбцы движка) — `data/regen/gl3v/HARJ/ITOG2/K11.Jl15.T2019_h{h}.parquet`, как у образца."""
from __future__ import annotations

import hashlib

import pandas as pd

from . import i2_metr as M, i2_spec as S

COLS = ["ticker", "date", "tp", "f", "rv", "step", "repl"]


def name(h: int, ext: str) -> str:
    return f"HARJ_{S.SEL_ID}_h{h}.{ext}"


def frame(fr: pd.DataFrame) -> pd.DataFrame:
    d = fr[COLS].copy()
    d["date"], d["tp"] = pd.to_datetime(d["date"]), pd.to_datetime(d["tp"])
    return d.sort_values(["ticker", "date"], kind="stable").reset_index(drop=True)


def write(Zf: dict, folder=None) -> dict:
    """Пишет parquet и csv (csv — полная точность, даты ГГГГ-ММ-ДД); возвращает {имя файла: sha256}."""
    folder = folder or S.RYADY
    folder.mkdir(parents=True, exist_ok=True)
    out = {}
    for h in S.HORIZONS:
        d = frame(Zf[h])
        d.to_parquet(folder / name(h, "parquet"), index=False)
        d.to_csv(folder / name(h, "csv"), index=False, date_format="%Y-%m-%d")
        out |= {n: sha(folder / n) for n in (name(h, "parquet"), name(h, "csv"))}
    return out


def sha(path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_csv(path) -> pd.DataFrame:
    return pd.read_csv(path, parse_dates=["date", "tp"], float_precision="round_trip")


def csv_m17(h: int):
    """М17 full из выгруженного csv (функции проекта); None — файла нет."""
    p = S.RYADY / name(h, "csv")
    return M.m17(read_csv(p)) if p.exists() else None


def tp_2026(d: pd.DataFrame) -> int:
    """Строк с датой цели в 2026 году (даты прогноза ≤ 2025; цель закрыта в январе 2026)."""
    return int((d["tp"].dt.year >= 2026).sum())


def readme(Zf: dict, shas: dict, lam: float, ncoef: int) -> str:
    fr = {h: frame(Zf[h]) for h in S.HORIZONS}
    q = "; ".join(f"h{h} = {M.m17(fr[h]):.6f}" for h in S.HORIZONS)
    n = ", ".join(f"h{h} {len(fr[h])}" for h in S.HORIZONS)
    k = ", ".join(f"h{h} {tp_2026(fr[h])}" for h in S.HORIZONS)
    rp = ", ".join(f"h{h} {int(fr[h]['repl'].sum())}" for h in S.HORIZONS)
    sh = "\n".join(f"| `{f}` | `{v}` |" for f, v in sorted(shas.items()))
    return f"""# Ряды прогнозов HAR-J `{S.SEL_ID}` (full, 2017–2025)

Спецификация: HAR-J, оценка по каждому тикеру отдельно (17 регрессий на горизонт и год, {ncoef} параметров на тикер), степень формы λ = {lam:g} (RV^λ на цели и на всех регрессорах; F = ŷ^(1/λ) после фильтра), скачки J_t и лаги 1 и 5, пересекающиеся окна компонент RV (день, 5 и 22 дня, кончаются днём t), скользящее окно оценки 5,5 года, переоценка раз в год (правило `diss`), фильтр карточки круга 3 (`docs/plany/harj/FILTR/PRAVILO_FILTRA.md`). Статус: разработка; отложенная выборка 2026 не открывалась.

## Файлы

`HARJ_{S.SEL_ID}_h{{1,5,22}}.parquet` и `.csv` (одни и те же данные; csv — полная точность `repr`, даты `ГГГГ-ММ-ДД`). Строк: {n}. **Замена файла образца без правки кода:** набор и порядок столбцов, типы и имена столбцов такие же, как у `docs/plany/harj/ITOG/ryady/HARJ_K5.k1-N-W6_h{{1,5,22}}.*`; меняется только имя версии в имени файла.

| столбец | смысл |
|---|---|
| `ticker` | бумага (17 тикеров MOEX) |
| `date` | дата прогноза t (информация до закрытия дня t включительно) |
| `tp` | дата цели t⁺ — день t+h (h-й торговый день после t) |
| `f` | прогноз RV дня t+h в тех же единицах, что `rv` (дневная RV как в панели проекта, не σ и не годовая); после фильтра |
| `rv` | факт RV дня t+h; строки `rv` ≤ 0 в метрике исключаются функциями проекта |
| `step` | якорь оценки: год, на котором оценена модель (= год даты прогноза) |
| `repl` | **признак замены фильтром:** `True` — прогноз заменён на среднее цели обучения бумаги и якоря (границы — min и max цели обучения в шкале формы; ŷ ≤ 0 и не конечный ŷ тоже замена) |

## Правило обучения

Модель года Y учится на парах бумаги с датой раньше 01.01.(Y−1) (то есть t ≤ 31.12.(Y−2)), датой цели раньше 01.01.Y, без дефектных пар; окно — 5,5 года назад от этой границы; не меньше 250 пар на бумагу. Прогноз года Y — одна оценка на весь год.

## Фильтр

Прогноз ŷ в шкале формы вне [min, max] цели обучения бумаги и якоря (или не конечный) заменяется средним этой цели; F = (среднее)^(1/λ). Замен на full: {rp} (столбец `repl`). Без фильтра результат другой — `ITOG.md`, раздел 5; фильтр — часть версии, ряды выложены с ним. Число full на h1 задают замены 2022 года.

## Строки с датой цели в 2026 году

Окно full проекта — по году ДАТЫ ПРОГНОЗА (2017–2025), поэтому в ряды входят последние дни декабря 2025 года, цель которых закрыта в январе 2026: их `tp` в 2026 (строк: {k}); `rv` в них — уже наблюдённая цель. Для расчёта без этих строк — отбор `tp <= '2025-12-31'`; в метрике проекта они остаются.

## Отдельный прогон теста 2019

В этой папке — только full. Тест 2019 по определению диссертации (обучение 2014–2017, валидация 2018, тест 2019) — отдельные ряды `data/regen/gl3v/HARJ/ITOG2/{S.SEL_ID}.T2019_h{{1,5,22}}.parquet` (столбцы движка; строки 2018 — валидация, 2019 — тест); строки 2019 из full — справочно, это другая оценка.

## Самопроверка

М17 full (среднее по 17 бумагам среднего QLIKE бумаги за 2017–2025; QLIKE = r − ln r − 1, r = rv/f): {q}. Читать ряд и сверять:

```python
import pandas as pd
from models_v2.gl3v.harj_h1 import metr
d = pd.read_parquet("docs/plany/harj/ITOG2/ryady/HARJ_{S.SEL_ID}_h22.parquet")
print(metr.m17_of(d[["date", "ticker", "rv", "f", "tp"]], "full"))  # {M.m17(fr[22]):.6f}
```

## sha256

| файл | sha256 |
|---|---|
{sh}
"""
