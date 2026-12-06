"""HARJ-ITOG2: ряды прогнозов версии K11.Jl15 для чатов гибрида и стратегий: `docs/plany/harj/ITOG2/ryady/HARJ_K11.Jl15_h{1,5,22}.parquet|csv` + README.md. Столбцы и формат — как у `docs/plany/harj/ITOG/ryady/`
(ticker, date, tp, f, rv, step, repl): потребитель заменяет файл без правки кода; признак замены фильтром — столбец `repl`. Окно full проекта: 2017–2025 по ГОДУ ДАТЫ ПРОГНОЗА.
Ряды отдельного прогона 2019 (2018 и 2019 одной оценкой, все столбцы движка) — `data/regen/gl3v/HARJ/ITOG2/K11.Jl15.T2019_h{h}.parquet`, как у образца."""
from __future__ import annotations

import hashlib

import pandas as pd

from . import i2_metr as M, i2_spec as S

COLS = ["ticker", "date", "tp", "f", "rv", "step", "repl"]


def name(h: int, ext: str, vid: str = None) -> str:
    return f"HARJ_{vid or S.SEL_ID}_h{h}.{ext}"


def frame(fr: pd.DataFrame) -> pd.DataFrame:
    d = fr[COLS].copy()
    d["date"], d["tp"] = pd.to_datetime(d["date"]), pd.to_datetime(d["tp"])
    return d.sort_values(["ticker", "date"], kind="stable").reset_index(drop=True)


COLS_T = COLS + ["rol"]
ROL = {S.VAL_YEAR: "val2018", S.TEST_YEAR: "test2019"}


def name_t(h: int, ext: str, vid: str = None) -> str:
    return f"HARJ_{vid or S.SEL_ID}_T2019_h{h}.{ext}"


def is_p(fname: str) -> bool:
    """Файл дневных потерь (`HARJ_*_POTERI_*`, `i2_poteri`) — не ряд прогнозов."""
    return "_POTERI_" in fname


def is_t(fname: str) -> bool:
    return "_T2019_" in fname and not is_p(fname)


def frame_t(fr: pd.DataFrame) -> pd.DataFrame:
    """Ряд отдельного прогона: столбцы full + `rol` (год даты прогноза: 2018 — val2018, 2019 — test2019, как в `M.m17(years=[...])`); `step` = 2019 — единственный якорь (обучение t ≤ 31.12.2017, цель ≤ 31.12.2017)."""
    d = frame(fr.assign(step=S.TEST_YEAR))
    d["step"] = d["step"].astype("int64")
    d["rol"] = d["date"].dt.year.map(ROL)
    assert d["rol"].notna().all(), "в ряду отдельного прогона есть даты не 2018 и не 2019"
    return d[COLS_T]


def write_t(Zt: dict, folder=None, vid: str = None) -> dict:
    """Пишет шесть файлов отдельного прогона (parquet и csv); возвращает {имя файла: sha256}; `vid` — версия (по умолчанию базовая)."""
    folder = folder or S.RYADY
    folder.mkdir(parents=True, exist_ok=True)
    out = {}
    for h in S.HORIZONS:
        d = frame_t(Zt[h])
        d.to_parquet(folder / name_t(h, "parquet", vid), index=False)
        d.to_csv(folder / name_t(h, "csv", vid), index=False, date_format="%Y-%m-%d")
        out |= {n: sha(folder / n) for n in (name_t(h, "parquet", vid), name_t(h, "csv", vid))}
    return out


def write(Zf: dict, folder=None, vid: str = None) -> dict:
    """Пишет parquet и csv (csv — полная точность, даты ГГГГ-ММ-ДД); возвращает {имя файла: sha256}; `vid` — версия (по умолчанию базовая)."""
    folder = folder or S.RYADY
    folder.mkdir(parents=True, exist_ok=True)
    out = {}
    for h in S.HORIZONS:
        d = frame(Zf[h])
        d.to_parquet(folder / name(h, "parquet", vid), index=False)
        d.to_csv(folder / name(h, "csv", vid), index=False, date_format="%Y-%m-%d")
        out |= {n: sha(folder / n) for n in (name(h, "parquet", vid), name(h, "csv", vid))}
    return out


def sha(path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_csv(path) -> pd.DataFrame:
    return pd.read_csv(path, parse_dates=["date", "tp"], float_precision="round_trip")


def csv_m17(h: int):
    """М17 full из выгруженного csv (функции проекта); None — файла нет."""
    p = S.RYADY / name(h, "csv")
    return M.m17(read_csv(p)) if p.exists() else None


def sha_list(shas: dict, pick) -> str:
    """Список «файл — sha256» в блоке кода (не таблица: строка длиннее 60 знаков допустима) для файлов, отобранных `pick`."""
    return "```\n" + "\n".join(f"{f} — {v}" for f, v in sorted(shas.items()) if pick(f)) + "\n```"


def tp_2026(d: pd.DataFrame) -> int:
    """Строк с датой цели в 2026 году (даты прогноза ≤ 2025; цель закрыта в январе 2026)."""
    return int((d["tp"].dt.year >= 2026).sum())


def section_t(Zt: dict, shas: dict) -> str:
    """Раздел README про ряды отдельного прогона теста 2019 (числа — из рядов, sha — из файлов)."""
    fr = {h: frame_t(Zt[h]) for h in S.HORIZONS}
    cnt = ", ".join(f"h{h} {len(fr[h])} (val2018 {int((fr[h]['rol'] == 'val2018').sum())}, test2019 {int((fr[h]['rol'] == 'test2019').sum())})" for h in S.HORIZONS)
    q = {r: "; ".join(f"h{h} = {M.m17(fr[h][fr[h]['rol'] == r], years=[y]):.6f}" for h in S.HORIZONS) for y, r in ROL.items()}
    sh = sha_list(shas, is_t)
    return f"""## Отдельный прогон теста 2019 (ряды для сравнения с бустингами)

Файлы `HARJ_{S.SEL_ID}_T2019_h{{1,5,22}}.parquet` и `.csv` (одни и те же данные) — прогнозы той же версии `{S.SEL_ID}`, но **отдельной оценкой**: модель по каждому тикеру учится один раз на парах с датой 2014–2017 и датой цели ≤ 31.12.2017 (окно 5,5 года от 31.12.2017 назад, без дефектных пар, ≥ 250 пар на бумагу), фильтр тот же; прогнозы 2018 года — валидация, 2019 — тест. Это НЕ строки 2018–2019 рядов full: там модель каждого года переоценивается скользящим окном (модель 2019 учится и на парах с целью в 2018), здесь оценка одна и ни одна пара с целью позже 2017 в обучение не входит (на h пар на бумагу меньше, чем у модели 2019 ряда full, — отсюда разность двух оценок). Даты прогнозов в файлах — 2018–2019, даты целей доходят до начала 2020 года (последние дни 2019 года); отложенная выборка (с 02.03.2026) не открывалась.

Столбцы, типы и порядок — как у рядов full (`ticker, date, tp, f, rv, step, repl`) плюс `rol` (строка): `val2018` — год даты прогноза 2018, `test2019` — 2019 (год по дате прогноза, как в таблицах итога; у строк января 2019 цель может быть в 2019, у конца 2019 — в начале 2020). `step` = 2019 у всех строк — единственный якорь оценки (в терминах full — модель года 2019, учится на t ≤ 31.12.2017; у строк 2018 года это тоже она, не «год даты»). Строк: {cnt}. Строки `rv` ≤ 0 в метрике исключаются функциями проекта, как у full.

Как получить числа теста 2019 (таблицы 3.1, 3.3, 3.5 — М17 по строкам `test2019`) и валидации 2018:

```python
import pandas as pd
from models_v2.gl3v.harj_itog.it_metr import m17_of
d = pd.read_parquet("docs/plany/harj/ITOG2/ryady/HARJ_{S.SEL_ID}_T2019_h22.parquet")
print(m17_of(d[d["rol"] == "test2019"], "full", years=[2019]), m17_of(d[d["rol"] == "val2018"], "full", years=[2018]))  # h22: {M.m17(fr[22][fr[22]['rol'] == 'test2019'], years=[S.TEST_YEAR]):.6f} {M.m17(fr[22][fr[22]['rol'] == 'val2018'], years=[S.VAL_YEAR]):.6f}
```

Ожидаемые М17: тест 2019 — {q['test2019']}; валидация 2018 — {q['val2018']}.

Контрольные суммы sha256 (файл — сумма):

{sh}

"""


def h1_repl_text(d: pd.DataFrame) -> str:
    """Замены на h1 по годам даты прогноза: число в 2022 году и вне него (2024, 2025 — отдельно); числа — из ряда."""
    y, z = d["date"].dt.year, d["repl"]
    tot, y22 = int(z.sum()), int(z[y == 2022].sum())
    rest = ", ".join(f"{k} — {int(z[y == k].sum())}" for k in (2024, 2025))
    return f"Замен на h1 всего {tot}: в 2022 году {y22}, вне него {tot - y22} (из них {rest}); замены 2022 года (прогноз выше максимума) число full на h1 поднимают, замены 2024–2025 годов (ŷ ниже минимума или ≤ 0) — опускают."


def readme(Zf: dict, Zt: dict, shas: dict, lam: float, ncoef: int, extra: str = "") -> str:
    """README рядов; `extra` — раздел про файлы дневных потерь (`i2_poteri_tekst`), вставляется перед самопроверкой."""
    fr = {h: frame(Zf[h]) for h in S.HORIZONS}
    q = "; ".join(f"h{h} = {M.m17(fr[h]):.6f}" for h in S.HORIZONS)
    n = ", ".join(f"h{h} {len(fr[h])}" for h in S.HORIZONS)
    k = ", ".join(f"h{h} {tp_2026(fr[h])}" for h in S.HORIZONS)
    rp = ", ".join(f"h{h} {int(fr[h]['repl'].sum())}" for h in S.HORIZONS)
    sh = sha_list(shas, lambda f: not is_t(f) and not is_p(f))
    return f"""# Ряды прогнозов и потери HAR-J `{S.SEL_ID}` (full 2017–2025, тест 2019, дневные потери QLIKE)

Спецификация: HAR-J, оценка по каждому тикеру отдельно (17 регрессий на горизонт и год, {ncoef} параметров на тикер), степень формы λ = {lam:g} (RV^λ на цели и на всех регрессорах; F = ŷ^(1/λ) после фильтра), скачки J_t и лаги 1 и 5, пересекающиеся окна компонент RV (день, 5 и 22 дня, кончаются днём t), скользящее окно оценки 5,5 года, переоценка раз в год (правило `diss`), фильтр карточки круга 3 (`docs/plany/harj/FILTR/PRAVILO_FILTRA.md`). Статус: разработка; отложенная выборка (с 02.03.2026) не открывалась. Ряды января–февраля 2026 — отдельный каталог `../ryady_2026/` (там свой `README.md` с sha256).

## Файлы

`HARJ_{S.SEL_ID}_h{{1,5,22}}.parquet` и `.csv` (одни и те же данные; csv — полная точность `repr`, даты `ГГГГ-ММ-ДД`). Строк: {n}. **Замена файла образца без правки кода:** набор и порядок столбцов, типы и имена столбцов такие же, как у `docs/plany/harj/ITOG/ryady/HARJ_K5.k1-N-W6_h{{1,5,22}}.*`; меняется только имя версии в имени файла.

Столбцы (имя — смысл):

- `ticker` — бумага (17 тикеров MOEX);
- `date` — дата прогноза t (информация до закрытия дня t включительно);
- `tp` — дата цели t⁺ — день t+h (h-й торговый день после t);
- `f` — прогноз RV дня t+h в тех же единицах, что `rv` (дневная RV как в панели проекта, не σ и не годовая); после фильтра;
- `rv` — факт RV дня t+h; строки `rv` ≤ 0 в метрике исключаются функциями проекта;
- `step` — год прогнозов: модель этого года оценена по данным до конца Y−2 (год даты прогноза = `step`);
- `repl` — **признак замены фильтром:** `True` — прогноз заменён на среднее цели обучения бумаги и якоря (границы — min и max цели обучения в шкале формы; ŷ ≤ 0 и не конечный ŷ тоже замена).

## Правило обучения

Модель года Y учится на парах бумаги с датой раньше 01.01.(Y−1) (то есть t ≤ 31.12.(Y−2)), датой цели раньше 01.01.Y, без дефектных пар; окно — 5,5 года назад от этой границы; не меньше 250 пар на бумагу. Прогноз года Y — одна оценка на весь год.

## Фильтр

Прогноз ŷ в шкале формы вне [min, max] цели обучения бумаги и якоря (или не конечный) заменяется средним этой цели; F = (среднее)^(1/λ). Замен на full: {rp} (столбец `repl`). Без фильтра результат другой — `ITOG.md`, раздел 5; фильтр — часть версии, ряды выложены с ним. {h1_repl_text(fr[1])}

## Строки с датой цели в 2026 году

Окно full проекта — по году ДАТЫ ПРОГНОЗА (2017–2025), поэтому в ряды входят последние дни декабря 2025 года, цель которых закрыта в январе 2026: их `tp` в 2026 (строк: {k}); `rv` в них — уже наблюдённая цель. Для расчёта без этих строк — отбор `tp <= '2025-12-31'`; в метрике проекта они остаются.

## Тест 2019 и ряды full

Файлы `HARJ_{S.SEL_ID}_h*` выше — только full. Тест 2019 по определению диссертации (обучение 2014–2017, валидация 2018, тест 2019) — отдельный прогон: раздел ниже и файлы `HARJ_{S.SEL_ID}_T2019_h*`; полные столбцы движка — `data/regen/gl3v/HARJ/ITOG2/{S.SEL_ID}.T2019_h{{1,5,22}}.parquet`. Строки 2019 из full — справочно, это другая оценка.

{section_t(Zt, shas)}{extra}## Самопроверка

М17 full (среднее по 17 бумагам среднего QLIKE бумаги за 2017–2025; QLIKE = r − ln r − 1, r = rv/f): {q}. Читать ряд и сверять:

```python
import pandas as pd
from models_v2.gl3v.harj_h1 import metr
d = pd.read_parquet("docs/plany/harj/ITOG2/ryady/HARJ_{S.SEL_ID}_h22.parquet")
print(metr.m17_of(d[["date", "ticker", "rv", "f", "tp"]], "full"))  # {M.m17(fr[22]):.6f}
```

## sha256

Контрольные суммы (файл — сумма):

{sh}
"""
