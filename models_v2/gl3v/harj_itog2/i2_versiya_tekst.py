"""HARJ-ITOG2: тексты сборки по версии (`i2_versiya`): начало `ITOG.md` (первая строка и оговорка из файла `{ID}.ITOG_NACHALO.md` каталога рядов — если он есть), таблица чисел в чтении Б и README каталога `ryady/`
(схема как у базовой — `docs/plany/harj/ITOG2/ryady/README.md`; sha256 всех файлов списком «файл — sha256» в блоке кода; примеры чтения и контрольные М17 из таблиц этой же сборки). Таблицы — не шире 60 знаков (`i2_md`)."""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

from . import i2_md as MD, i2_metr as M, i2_ryady as X, i2_spec as S, i2_tekst5 as T5

NACHALO = "{vid}.ITOG_NACHALO.md"


def nachalo(vid: str, folder: Path) -> str:
    """Текст перед заголовком `ITOG.md` (первая строка — пометка версии); нет файла — пусто."""
    p = folder / NACHALO.format(vid=vid)
    return p.read_text(encoding="utf-8").rstrip("\n") + "\n\n" if p.exists() else ""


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


def readme(vid: str, Zf: dict, Zt: dict, shas: dict, tabs: dict, rdir: str) -> str:
    """README каталога `ryady/` (`rdir` — путь каталога в примерах): схема, строки и замены, примеры чтения с контрольными числами, sha256 всех файлов."""
    fr, ft = {h: X.frame(Zf[h]) for h in S.HORIZONS}, {h: X.frame_t(Zt[h]) for h in S.HORIZONS}
    c = tabs["PERIOD_CHISLA.csv"]
    ca, cb = c[c["число"] == "full"].set_index("h"), c[c["число"] == "тест 2019"].set_index("h")
    n = ", ".join(f"h{h} {len(fr[h])} (замен {int(fr[h]['repl'].sum())})" for h in S.HORIZONS)
    nt = ", ".join(f"h{h} {len(ft[h])} (val2018 {int((ft[h]['rol'] == 'val2018').sum())}, test2019 {int((ft[h]['rol'] == 'test2019').sum())}; замен {int(ft[h]['repl'].sum())})" for h in S.HORIZONS)
    qa = "; ".join(f"h{h} = {ca.loc[h, 'до_2025']:.6f}" for h in S.HORIZONS)
    qb = "; ".join(f"h{h} = {ca.loc[h, 'чтение_Б']:.6f}" for h in S.HORIZONS)
    qt = "; ".join(f"h{h} = {cb.loc[h, 'до_2025']:.6f}" for h in S.HORIZONS)
    p, ex = f"{rdir}/HARJ_{vid}", M.m17(fr[22])
    return f"""# Ряды прогнозов HAR-J, {decode(vid)}

Статус: разработка; **кандидат, не базовая** (базовая HAR-J — K11.Jl15 до решения владельца); отложенная выборка (с 02.03.2026) не открывалась. Ряды получены движком `harj_centr` (карточки `docs/plany/harj/CENTR/K14/`, копии рядов с проверкой sha рядов по `K14/STUPENI.csv` — команда `harj_centr --ryady`); прогнозы 2026 года — якорь 2026 по правилу `g3_god2026.py`, дата цели не позже 03.02.2026.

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

Ряд d_t для теста Дибольда — Мариано собирается по двум файлам потерь так же, как у базовой (общие строки окна М17, вес строки 1 / (17 · n бумаги)); ряд full h22: М17 по ряду прогнозов `{p}_h22.parquet` — {ex:.6f}.

## sha256

Контрольные суммы (файл — сумма):

{X.sha_list(shas, lambda f: True)}
"""
