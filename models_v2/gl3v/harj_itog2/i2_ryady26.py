"""HARJ-ITOG2: ряды января–февраля 2026 в git — каталог `ryady_2026/` рядом с `ryady/` пакета (базовая: `docs/plany/harj/ITOG2/ryady_2026/`; версия: `КАТАЛОГ_ВЫХОДА/ryady_2026/`). Прогнозы якоря 2026: дата прогноза — 2026 год, дата цели не позже 03.02.2026;
три горизонта, parquet и csv (столбцы `ticker, date, tp, f, rv, step, repl`, как у рядов full), `README.md` с sha256 списком «файл — sha256» в блоке кода. Каталог отдельный: число файлов в `ryady/` тесты фиксируют (24).
Охрана: дата прогноза или цели позже 03.02.2026 — отказ (`i2_period.PeriodError`) до записи. Без этих рядов период до 03.02.2026 не посчитать."""
from __future__ import annotations

import tempfile
from pathlib import Path

import pandas as pd

from . import i2_metr as M, i2_period as P, i2_ryady as X, i2_spec as S

DIR = "ryady_2026"


def name(vid: str, h: int, ext: str) -> str:
    return f"HARJ_{vid}_Y2026_h{h}.{ext}"


def frame(fr: pd.DataFrame) -> pd.DataFrame:
    """Ряд 2026 для файла: столбцы `X.COLS`, порядок (бумага, дата); охрана дат — отказ при дате прогноза или цели позже 03.02.2026 либо при годе даты прогноза не 2026."""
    d = X.frame(P.rows26(fr))
    if len(d) and d["tp"].max() > P.LAST:
        raise P.PeriodError("в рядах 2026 есть дата цели позже 03.02.2026")
    return d


def write(Z26: dict, folder: Path, vid: str) -> dict:
    """Пишет шесть файлов (parquet, csv с полной точностью и датами ГГГГ-ММ-ДД); возвращает {имя: sha256}."""
    folder.mkdir(parents=True, exist_ok=True)
    out = {}
    for h in S.HORIZONS:
        d = frame(Z26[h])
        d.to_parquet(folder / name(vid, h, "parquet"), index=False)
        d.to_csv(folder / name(vid, h, "csv"), index=False, date_format="%Y-%m-%d")
        out |= {n: X.sha(folder / n) for n in (name(vid, h, "parquet"), name(vid, h, "csv"))}
    return out


def readme(vid: str, Z26: dict, shas: dict, shown: str) -> str:
    """README каталога: что в файлах, строки, даты, замены, самопроверка М17 января–февраля 2026 (функции проекта), пример чтения, sha256."""
    fr = {h: frame(Z26[h]) for h in S.HORIZONS}
    cnt = ", ".join(f"h{h} — {len(fr[h])} строк, {fr[h]['date'].nunique()} дат прогноза (последняя {fr[h]['date'].max().date():%d.%m.%Y}), замен {int(fr[h]['repl'].sum())}" for h in S.HORIZONS)
    q = "; ".join(f"h{h} = {M.m17(fr[h], years=[P.Y26]):.6f}" for h in S.HORIZONS)
    tp = max(fr[h]["tp"].max() for h in S.HORIZONS)
    return f"""# Ряды января–февраля 2026, HAR-J `{vid}`

Статус: разработка; отложенная выборка (с 02.03.2026) не открывалась. Это прогнозы **якоря 2026** версии `{vid}`: дата прогноза — 2026 год, дата цели не позже 03.02.2026 (конец основной панели). Они не входят в ряды full (`../ryady/`, даты прогноза 2017–2025) и нужны для периода «до 03.02.2026» и строки «янв–фев 2026».

## Файлы

`HARJ_{vid}_Y2026_h{{1,5,22}}.parquet` и `.csv` (одни и те же данные; csv — полная точность, даты `ГГГГ-ММ-ДД`). Столбцы — как у рядов full: `ticker, date, tp, f, rv, step, repl` (`step` = 2026, `repl` — прогноз заменён фильтром). Строк: {cnt}. Якорь 2026 учится на парах бумаги с датой не позже 31.12.2024 и целью не позже 31.12.2025 (правило `harj_gl3/g3_god2026.py`; границы фильтра — по этому обучению).

**Охрана дат:** в файлах нет даты прогноза и даты цели позже 03.02.2026 (наибольшая дата цели — {tp.date():%d.%m.%Y}; при сборке любая более поздняя дата — отказ). Отложенная выборка (с 02.03.2026) не читалась.

## Самопроверка

М17 января–февраля 2026 (среднее по 17 бумагам среднего QLIKE бумаги по строкам `rv` > 0; QLIKE = r − ln r − 1, r = rv / f): {q}.

```python
import pandas as pd
from models_v2.gl3v.harj_itog2.i2_metr import m17
d = pd.read_parquet("{shown}/HARJ_{vid}_Y2026_h22.parquet")
print(m17(d, years=[2026]))  # {M.m17(fr[22], years=[P.Y26]):.6f}
```

## sha256

Контрольные суммы (файл — сумма):

{X.sha_list(shas, lambda f: True)}
"""


def bad(vid: str, Z26: dict, folder: Path, shown: str) -> list:
    """Только чтение: файлы `folder` равны пересборке побайтно (ряды и README); возвращает список расхождений."""
    with tempfile.TemporaryDirectory() as tmp:
        shas = write(Z26, Path(tmp), vid)
        (Path(tmp) / "README.md").write_text(readme(vid, Z26, shas, shown), encoding="utf-8")
        return [f"{DIR}/{f.name}: нет или не равен пересборке" for f in sorted(Path(tmp).iterdir()) if not (folder / f.name).is_file() or (folder / f.name).read_bytes() != f.read_bytes()]
