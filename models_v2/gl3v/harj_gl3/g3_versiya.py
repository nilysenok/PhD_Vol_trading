"""HARJ-GLAVA3: версия как параметр сборки. `g3_komanda --versiya ID --ryady КАТАЛОГ --out КАТАЛОГ_ВЫХОДА` — те же таблицы главы 3 (3.2 с двумя периодами и долями замен, 3.1/3.3/3.5, 3.6, 3.8 на общих ключах) по готовым рядам версии `ID`;
без параметров собирается базовая (`g3_vyhod`), её выходы не меняются. Ряды в каталоге: `ID.h{1,5,22}.full.parquet`, `ID.T2019_h{1,5,22}.parquet` (отдельный прогон; столбец `anchor` не обязателен), `ID.Y2026_h{1,5,22}.parquet`
(столбцы `date, ticker, rv, f, tp, repl, step`). Не выполняются проверки, привязанные к базовой: контрольные числа задания, сверка с `ITOG2/GODA.csv`, якорь 2025 против рядов базовой, пересчёт якоря 2026 движком."""
from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd

from models_v2.gl3v.harj_itog2 import i2_g26 as G26, i2_vers_info as VI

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


def assemble(vid: str, folder: Path, text_fn=None, head_extra: str = "") -> dict:
    """{'files': {имя: текст}}: таблицы csv (шапка — статус, `head_extra`, версия, sha256 входов) и `GLAVA3.md`; даты позже 03.02.2026 в рядах 2026 — отказ (`i2_period.PeriodError`).
    `head_extra` — строки шапки между статусом и версией (пакет базовой: коммит и sha256 кода, `g3_baza`)."""
    Zf, Zt, Z26, shas = load(vid, folder)
    CK = OB.common_keys()
    tabs = {"T3_2": T.t32(Zf, Z26, OB.prev_version()), "T3_1_3_3_3_5": T.t135(Zt, Zf), "T3_6": T.t36(Zf, Z26), "T3_8": T.t38(Zf, CK, Z26)}
    head = f"{status(vid)}\n{head_extra}# версия: {vid}\n# входы (sha256): " + "; ".join(f"{n}={v}" for n, v in shas.items()) + "\n"
    files = {f"{n}.csv": head + df.to_csv(index=False) for n, df in tabs.items()}
    files["GLAVA3.md"] = (text_fn or text)(vid, tabs, shas)  # `text_fn` — полный текст пакета базовой (`g3_baza`)
    return {"files": files}


LABEL = {"прежняя базовая": "Строка сравнения, прежняя базовая (до 06.12.2026)", "вторая клетка": "Строка сравнения — вторая клетка", "версия": "Строка сравнения, не базовая"}
DEFINITIONS = ("Определения столбцов («пул», «оригинал диссертации», «предыдущая версия», «вклад года», «цель проекта», «среднее 9 лет») и формат таблиц — `docs/plany/harj/GLAVA3/GLAVA3.md`, разделы 1–2; "
               "эти таблицы собраны теми же функциями по рядам версии.")


def status(vid: str) -> str:
    """Шапка csv и строка статуса: для копии базовой — статус базовой (`g3_konst.STATUS`); иначе версия названа не базовой, статус «разработка»."""
    if vid == VI.BASE:
        return (f"# статус: разработка; {VI.BASE_STATUS}; версия {vid}; независимая проверка кругов 14–15 — docs/plany/harj/CENTR/PROVERKA_K14_K15.md; "
                "отложенная выборка (даты с 02.03.2026) не открывалась; данные до 03.02.2026")
    return (f"# статус: разработка; версия {vid} ({VI.role(vid)}; строка сравнения, не базовая: базовая HAR-J — {VI.BASE}; {VI.BASE_DECISION}); независимая проверка кругов 14–15 и K14.W62 — docs/plany/harj/CENTR/PROVERKA_K14_K15.md; "
            "отложенная выборка (даты с 02.03.2026) не открывалась; данные до 03.02.2026")


def first_line(vid: str) -> str:
    """Первая строка `GLAVA3.md`: роль версии и «не базовая» (копия базовой — прежняя строка)."""
    role = VI.role(vid)
    if role == "базовая":
        return f"**Таблицы главы 3 по базовой версии `{vid}` (HAR-J): {VI.BASE_STATUS}.**"
    return f"**{LABEL[role]}: таблицы главы 3 по версии `{vid}`; базовая HAR-J — {VI.BASE} ({VI.BASE_DECISION}). Это не таблицы диссертации.**"


def text(vid: str, tabs: dict, shas: dict) -> str:
    """Короткий `GLAVA3.md` версии: те же виды таблиц (≤ 60 знаков), что у базовой; первая строка называет роль версии, статус — разработка, ссылка на определения столбцов."""
    from . import g3_tekst as TX  # noqa: PLC0415

    ins = "\n".join(f"- `{n}`: `{v}`" for n, v in shas.items())
    st = status(vid).lstrip("# ")
    return (f"{first_line(vid)}\n\n{st[0].upper() + st[1:]}\n\n{DEFINITIONS}\n\n{TX.PERIODS}\n\n## Таблица 3.2 по годам, два периода\n\n{W.block32(tabs['T3_2'])}\n"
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
