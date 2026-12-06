"""HARJ-GLAVA3: версия как параметр сборки. `g3_komanda --versiya ID --ryady КАТАЛОГ --out КАТАЛОГ_ВЫХОДА` — те же таблицы главы 3 (3.2 с двумя периодами и долями замен, 3.1/3.3/3.5, 3.6, 3.8 на общих ключах) по готовым рядам версии `ID`;
без параметров собирается базовая (`g3_vyhod`), её выходы не меняются. Ряды в каталоге: `ID.h{1,5,22}.full.parquet`, `ID.T2019_h{1,5,22}.parquet` (отдельный прогон; столбец `anchor` не обязателен), `ID.Y2026_h{1,5,22}.parquet`
(столбцы `date, ticker, rv, f, tp, repl, step`). Не выполняются проверки, привязанные к базовой: контрольные числа задания, сверка с `ITOG2/GODA.csv`, якорь 2025 против рядов базовой, пересчёт якоря 2026 движком."""
from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd

from models_v2.gl3v.harj_itog2 import i2_g26 as G26

from . import g3_konst as K, g3_obshie as OB, g3_ohrana as O, g3_tablicy as T, g3_vidy as W


def load(vid: str, folder: Path) -> tuple:
    """(Zf, Zt, Z26, {имя файла: sha256 входа}); нет файла — понятная ошибка; `anchor` у отдельного прогона проставляется (определение теста 2019: файл `T2019` — отдельный прогон)."""
    Zf, Zt, shas = {}, {}, {}
    for h in K.HORIZONS:
        for Z, name in ((Zf, f"{vid}.h{h}.full.parquet"), (Zt, f"{vid}.T2019_h{h}.parquet")):
            p = folder / name
            if not p.exists():
                raise FileNotFoundError(f"нет ряда версии {vid}: {p}")
            Z[h] = pd.read_parquet(p)
            shas[name] = hashlib.sha256(p.read_bytes()).hexdigest()
        Zt[h] = Zt[h].assign(anchor="test2019")
    Z26 = G26.stored(folder, vid)
    shas |= {G26.STORED.format(vid=vid, h=h): hashlib.sha256((folder / G26.STORED.format(vid=vid, h=h)).read_bytes()).hexdigest() for h in K.HORIZONS}
    return Zf, Zt, Z26, shas


def assemble(vid: str, folder: Path) -> dict:
    """{'files': {имя: текст}}: таблицы csv (шапка — статус, версия, sha256 входов) и `GLAVA3.md`; даты позже 03.02.2026 в рядах 2026 — отказ (`i2_period.PeriodError`)."""
    Zf, Zt, Z26, shas = load(vid, folder)
    CK = OB.common_keys()
    tabs = {"T3_2": T.t32(Zf, Z26, OB.prev_version()), "T3_1_3_3_3_5": T.t135(Zt, Zf), "T3_6": T.t36(Zf, Z26), "T3_8": T.t38(Zf, CK, Z26)}
    head = f"{K.STATUS}\n# версия: {vid}\n# входы (sha256): " + "; ".join(f"{n}={v}" for n, v in shas.items()) + "\n"
    files = {f"{n}.csv": head + df.to_csv(index=False) for n, df in tabs.items()}
    files["GLAVA3.md"] = text(vid, tabs, shas)
    return {"files": files}


def text(vid: str, tabs: dict, shas: dict) -> str:
    """Короткий `GLAVA3.md` версии: те же виды таблиц (≤ 60 знаков), что у базовой."""
    from . import g3_tekst as TX  # noqa: PLC0415

    ins = "\n".join(f"- `{n}`: `{v}`" for n, v in shas.items())
    return (f"**Таблицы главы 3 по версии `{vid}`.**\n\n{K.STATUS.lstrip('# ').capitalize()}\n\n{TX.PERIODS}\n\n## Таблица 3.2 по годам, два периода\n\n{W.block32(tabs['T3_2'])}\n"
            f"## Строка таблиц 3.1, 3.3, 3.5 — тест 2019 (отдельный прогон)\n\n{W.row135(tabs['T3_1_3_3_3_5'])}\n\n## Таблица 3.6\n\n{W.row36(tabs['T3_6'])}\n\n## Таблица 3.8\n\n{W.row38(tabs['T3_8'])}\n\n## Входы (sha256)\n\n{ins}\n")


def check(vid: str, folder: Path, dest: Path) -> int:
    """Пересборка в памяти и побайтная сверка с файлами `dest` (таблицы и `GLAVA3.md`); ничего не пишет; код 1 при расхождении. Прочие файлы `dest` (пакет итога) не смотрит."""
    bad = [n for n, t in assemble(vid, folder)["files"].items() if not (dest / n).is_file() or (dest / n).read_bytes() != t.encode("utf-8")]
    print("check: ок" if not bad else "check: расхождения с пересборкой: " + ", ".join(bad))
    return 1 if bad else 0


def out(vid: str, folder: Path, dest: Path) -> int:
    b = assemble(vid, folder)
    dest.mkdir(parents=True, exist_ok=True)
    for n, t in b["files"].items():
        (dest / n).write_text(t, encoding="utf-8")
    print(f"версия {vid}: {len(b['files'])} файлов в {dest}")
    return 0
