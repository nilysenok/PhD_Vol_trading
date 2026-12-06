"""HARJ-ITOG2, блок 11: README каталогов `ITOG2/ryady/` и `ITOG2/ryady_2026/` пакета базовой — сначала базовая K14.W62, затем «строка сравнения K11.Jl15», sha256 всех файлов списком, рабочие примеры.
Ряды базовой — те же файлы, что в `KANDIDAT/ryady/` (сборка одним кодом; `bad_copies` сверяет побайтно). 24 файла K11.Jl15 не пишутся: их sha256 читаются с диска."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from . import i2_poteri as PT, i2_ryady as X, i2_ryady26 as R26, i2_spec as S, i2_vers_info as VI, i2_versiya_tekst as VX

BASE, OLD = VI.BASE, VI.OLD_BASE
KAND = S.ROOT / "docs/plany/harj/KANDIDAT"


def _shas(folder: Path, vid: str) -> dict:
    return {f.name: X.sha(f) for f in sorted(folder.glob(f"HARJ_{vid}_*")) if f.suffix in (".parquet", ".csv")}


def _swap(text: str, a: str, b: str) -> str:
    assert a in text, f"в README версии нет фрагмента: {a[:50]}"
    return text.replace(a, b)


def d_series(a: pd.DataFrame, b: pd.DataFrame) -> pd.Series:
    """Ряд d_t по тексту примера README: общие строки окна М17, вес строки 1 / (17 · n бумаги); `b` — база, `a` — версия (те же шаги, что в примере)."""
    m = a.merge(b, on=["ticker", "date"], suffixes=("_a", "_b"))
    m = m[m["v_m17_a"] & m["v_m17_b"]]
    n = m.groupby("ticker")["loss_a"].transform("size")
    return ((m["loss_b"] - m["loss_a"]) / (17 * n)).groupby(m["date"]).sum().sort_index()


def d_section(dest: Path, tabs: dict) -> str:
    """Раздел README: ряд d_t для теста Дибольда — Мариано, K14.W62 против K11.Jl15 (h22, full); числа считает та же последовательность шагов, что напечатана; сумма сверяется с `разность_М17` в `DM_S_K11.csv`."""
    a, b = PT.read("full", 22, "parquet", dest / "ryady", BASE), PT.read("full", 22, "parquet", S.RYADY, OLD)
    d = d_series(a, b)
    dm = tabs["DM_S_BAZOVOJ.csv"]
    r = dm[(dm["окно"] == "full 2017–2025") & (dm["вариант"] == "проект") & (dm["h"] == 22)].iloc[0]
    if abs(d.sum() - float(r["разность_М17"])) > 1e-9 or len(d) != int(r["дат"]):
        raise ValueError("ряд d_t примера README не равен строке DM_S_K11.csv: сумма или число дат")
    p = S.shown(S.RYADY)
    return f"""## Ряд d_t для теста Дибольда — Мариано: K14.W62 против K11.Jl15

Ряд d_t собирается по двум файлам потерь в одной схеме: `a` — версия (базовая {BASE}), `b` — база сравнения ({OLD}); общие строки окна М17 (`v_m17` у обоих), вес строки 1 / (17 · n бумаги), сумма по бумагам даты. Сумма ряда равна М17(b) − М17(a) на общих строках: так ряд строит `stat/core.py` (`d_series`); лаг и поправку задаёт выбранный вариант теста, готовые статистики — `../DM_S_K11.csv`, `../ITOG.md`. Пример исполняется целиком из корня репозитория (h22, full):

```python
import pandas as pd
a = pd.read_parquet("{p}/HARJ_{BASE}_POTERI_full_h22.parquet")
b = pd.read_parquet("{p}/HARJ_{OLD}_POTERI_full_h22.parquet")
m = a.merge(b, on=["ticker", "date"], suffixes=("_a", "_b"))
m = m[m["v_m17_a"] & m["v_m17_b"]]
n = m.groupby("ticker")["loss_a"].transform("size")
d_t = ((m["loss_b"] - m["loss_a"]) / (17 * n)).groupby(m["date"]).sum().sort_index()
print(len(d_t), d_t.sum())  # {len(d)} {d.sum():.6f}
```

Сумма ряда {d.sum():.6f} — «разность_М17» строки «full 2017–2025, проект, h22» в `../DM_S_K11.csv`; «+» — версия лучше базы сравнения.

"""


def readme_ryady(dest: Path, b: dict) -> str:
    """README каталога рядов: README версии (`VX.readme`) для базовой, затем раздел про K11.Jl15 с рабочим примером и общий список sha256."""
    Zf, Zt = ({h: b["Z"][(k, h)] for h in S.HORIZONS} for k in ("full", "test"))
    shas = _shas(dest / "ryady", BASE)
    t = VX.readme(BASE, Zf, Zt, shas, b["tabs"], S.shown(S.DOCS / "ryady"), Zf)
    t = _swap(t, "Схема — как у базовой (`docs/plany/harj/ITOG2/ryady/README.md`):", "Схема — общая для всех версий пакета:")
    t = _swap(t, "готовая таблица теста против базовой — `../DM_S_BAZOVOJ.csv`, `../ITOG.md`, раздел «Отличие от базовой»", "готовая таблица теста против K11.Jl15 — `../DM_S_K11.csv`, `../ITOG.md`, раздел «Сравнение с K11.Jl15 и другими версиями»")
    head = t.split("\n## sha256")[0]
    old = _shas(S.RYADY, OLD)
    d = pd.read_parquet(S.RYADY / PT.name("full", 22, "parquet", OLD))
    p = f"{S.shown(S.DOCS / 'ryady')}/HARJ_{OLD}"
    return f"""{head}
## Строка сравнения: K11.Jl15 (прежняя базовая, до 06.12.2026)

Рядом лежат 24 файла `HARJ_{OLD}_*` (full, тест 2019 и дневные потери; те же схема и столбцы, sha256 прежние — список ниже). Это строка сравнения, не базовая; рабочий пример чтения её файла потерь:

```python
import pandas as pd
d = pd.read_parquet("{p}_POTERI_full_h22.parquet")
A = d[d["v_m17"]].groupby("ticker")["loss"].mean().mean()  # чтение А: {PT.m17_a(d):.6f}
```

{d_section(dest, b["tabs"])}## sha256

Контрольные суммы всех файлов каталога (файл — сумма). Сначала базовая {BASE} (24 файла), затем строка сравнения {OLD} (24 файла):

{X.sha_list(shas, lambda f: True)}

{X.sha_list(old, lambda f: True)}
"""


def readme_2026(dest: Path, b: dict) -> str:
    """README каталога рядов 2026: README версии для базовой и раздел про файлы K11.Jl15 (остаются рядом)."""
    shown = S.shown(S.DOCS / R26.DIR)
    shas = _shas(dest / R26.DIR, BASE)
    old = _shas(S.DOCS / R26.DIR, OLD)
    return R26.readme(BASE, b["Z26"], shas, shown) + f"\n## Строка сравнения: K11.Jl15 (прежняя базовая)\n\nРядом лежат файлы `HARJ_{OLD}_Y2026_h{{1,5,22}}.*` (строка сравнения, sha256 прежние):\n\n{X.sha_list(old, lambda f: True)}\n"


def write_readmes(dest: Path, b: dict) -> None:
    (dest / "ryady" / "README.md").write_text(readme_ryady(dest, b), encoding="utf-8")
    (dest / R26.DIR / "README.md").write_text(readme_2026(dest, b), encoding="utf-8")


def bad_copies(dest: Path) -> list:
    """Файлы базовой в сборке побайтно равны файлам `KANDIDAT/ryady/` и `KANDIDAT/ryady_2026/` (те же имена)."""
    bad = []
    for sub in ("ryady", R26.DIR):
        for f in sorted((dest / sub).glob(f"HARJ_{BASE}_*")):
            ref = KAND / sub / f.name
            if not ref.is_file() or ref.read_bytes() != f.read_bytes():
                bad.append(f"{sub}/{f.name}: не равен файлу KANDIDAT/{sub}/")
    return bad
