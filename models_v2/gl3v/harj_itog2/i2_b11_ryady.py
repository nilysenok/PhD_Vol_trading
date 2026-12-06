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


def readme_ryady(dest: Path, b: dict) -> str:
    """README каталога рядов: README версии (`VX.readme`) для базовой, затем раздел про K11.Jl15 с рабочим примером и общий список sha256."""
    Zf, Zt = ({h: b["Z"][(k, h)] for h in S.HORIZONS} for k in ("full", "test"))
    shas = _shas(dest / "ryady", BASE)
    t = VX.readme(BASE, Zf, Zt, shas, b["tabs"], str(S.DOCS / "ryady"), Zf)
    t = _swap(t, "Схема — как у базовой (`docs/plany/harj/ITOG2/ryady/README.md`):", "Схема — общая для всех версий пакета:")
    t = _swap(t, "готовая таблица теста против базовой — `../DM_S_BAZOVOJ.csv`, `../ITOG.md`, раздел «Отличие от базовой»", "готовая таблица теста против K11.Jl15 — `../DM_S_K11.csv`, `../ITOG.md`, раздел «Сравнение с K11.Jl15 и другими версиями»")
    head = t.split("\n## sha256")[0]
    old = _shas(S.RYADY, OLD)
    d = pd.read_parquet(S.RYADY / PT.name("full", 22, "parquet", OLD))
    p = f"{S.DOCS / 'ryady'}/HARJ_{OLD}"
    return f"""{head}
## Строка сравнения: K11.Jl15 (прежняя базовая, до 06.12.2026)

Рядом лежат 24 файла `HARJ_{OLD}_*` (full, тест 2019 и дневные потери; те же схема и столбцы, sha256 прежние — список ниже). Это строка сравнения, не базовая; рабочий пример чтения её файла потерь:

```python
import pandas as pd
d = pd.read_parquet("{p}_POTERI_full_h22.parquet")
A = d[d["v_m17"]].groupby("ticker")["loss"].mean().mean()  # чтение А: {PT.m17_a(d):.6f}
```

## sha256

Контрольные суммы всех файлов каталога (файл — сумма). Сначала базовая {BASE} (24 файла), затем строка сравнения {OLD} (24 файла):

{X.sha_list(shas, lambda f: True)}

{X.sha_list(old, lambda f: True)}
"""


def readme_2026(dest: Path, b: dict) -> str:
    """README каталога рядов 2026: README версии для базовой и раздел про файлы K11.Jl15 (остаются рядом)."""
    shown = str(S.DOCS / R26.DIR)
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
