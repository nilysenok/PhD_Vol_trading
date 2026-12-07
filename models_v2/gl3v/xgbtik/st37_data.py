"""Лист ИТ-Л1: чтение входов сравнения (только чтение): версия круга 11 из `krug_11/VYBOR_K11.csv`, ступени круга 11 и старой версии X-025 (ячейки, чтение А), ряды HAR-J K14.

Версия берётся ТОЛЬКО из `VYBOR_K11.csv` (в код не вписана). Пара (ступень, форма) обязана быть открыта в `POPYTKI.csv` на full и 2019 (`sravn_data.check_opened`): новых пар не открывается.
Ряды HAR-J K14 — `…_gl3v_harj/docs/plany/harj/ITOG2/ryady/` (копия HAR-J: только чтение; sha256 сверяется с README ряда, иное — отказ): дневные потери full и отдельного прогона теста 2019.
Прогноз версии, опоры и старой версии — строки ячеек якорей 2017–2025 плюс строки конца декабря 2025 (цель из панели, срез 27.02.2026): чтение А. Модуль без побочных эффектов при импорте.
"""
from __future__ import annotations

import csv
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from models_v2.gl3v.xgbtik import st37_dm as D
from models_v2.gl3v.xgbtik.consts import DOC, MATRIX

K14_DIR = Path("/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_harj/docs/plany/harj/ITOG2/ryady")  # копия HAR-J: только чтение
K14_PREFIX = "HARJ_K14.L6250.J5-6-8-10-12.W62.U125"
POTERI_SHA = {  # README ряда HAR-J K14, раздел sha256
    ("full", 1): "24156058fcec176b52ffe7476887c98d7622f33b8dd57a016a54796939490c92", ("full", 5): "386dba4c1ce3aecf810a35a142d71b8d390deacd831435e76ffef34f0c29fff0",
    ("full", 22): "a6662471014507bd280bec89cad4235344c468b49f3f2a56a3c50cee53d745c3", ("T2019", 1): "44957fe6a65a90a80e84e4dccc343918605aa89dce4dff63d3f9ca09c1c367e6",
    ("T2019", 5): "0e48e8ca566f4129d1acb0793cddcecb5892ca055e366af849c19d108cb21d70", ("T2019", 22): "f5e1ec96efed6fbc31cde7cf300610f486a05cfb1d50b759cbc334987e5d56c2"}
K14_M17 = {1: 0.482459, 5: 0.729579, 22: 0.901400}  # чтение А, 6 знаков (README ряда)
HS = (1, 5, 22)
KRUG = DOC / "krug_11"
VYBOR = KRUG / "VYBOR_K11.csv"
OCENKA_DEV = KRUG / "OCENKA_dev_L2.csv"
POPYTKI = DOC / "POPYTKI.csv"
OPORA = "T28lxc62g_0"  # опора версии без деревьев
OPORA_B25 = "T28lxc62gb25"  # «опора + 0,25 поправки своей бумаги»
STARAYA_OPORA = "T28st_0"  # старая опора честно, без деревьев
OLD = {1: ("T12_18gp12", "T2c30"), 5: ("T12_20v100", "T2c30"), 22: ("T12_20v100", "T2a")}  # версия X-025 (`krug_8/STARAYA_OPORA_DVA_CHTENIYA.csv`, П1–П3)


def sha_of(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _num(s: str) -> float:
    return float(s.replace(",", "."))


def vybor() -> dict:
    """{h: строка VYBOR_K11.csv с числами}: по одной строке на каждый из h 1, 5, 22; иное — отказ."""
    with open(VYBOR, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f, delimiter=";"))
    out = {int(r["h"]): {**r, **{k: _num(r[k]) for k in ("M17_dev", "M17_full_A", "M17_full_B", "M17_2019")}} for r in rows}
    if sorted(out) != list(HS) or len(rows) != 3:
        raise D.Refusal(f"{VYBOR.name}: ожидалось по строке на h 1, 5, 22")
    return out


def best_dev_form(stage: str, h: int) -> str:
    """Форма с наименьшим М17 dev у ступени и h (`OCENKA_dev_L2.csv`; цель ≤ 31.12.2021): лучшая по dev среди открытых форм."""
    with open(OCENKA_DEV, newline="", encoding="utf-8") as f:
        c = [(float(r["M17_dev"]), r["forma"]) for r in csv.DictReader(f) if r["stupen"] == stage and int(r["h"]) == h]
    if not c:
        raise D.Refusal(f"{stage} h{h}: нет строк в {OCENKA_DEV.name}")
    return min(c)[1]


def prepare() -> None:
    """Реестры процесса: ступени и формы всех кругов, затем круг 11 (после него формы включаются заново)."""
    from models_v2.gl3v.xgbtik import sravn_data as SD, st30_reestr as RE
    SD.register_all()
    RE.load_all(11)
    RE.package_of(OPORA).register()


def check_opened(stage: str, form: str) -> None:
    from models_v2.gl3v.xgbtik import sravn_data as SD
    SD.check_opened(stage, form)


def stage_series(stage: str, h: int, form: str) -> pd.DataFrame:
    """Ряд чтения А (`st37_dm.to_series`) пары (ступень круга 11, форма) на горизонте h; пара обязана быть открыта."""
    from models_v2.gl3v.xgbtik import st30_reestr as RE
    check_opened(stage, form)
    pkg = RE.package_of(stage)
    rows = pkg.rows(stage, h, "full")
    if rows is None:
        raise D.Refusal(f"{stage} h{h}: ячейки не готовы")
    f = pkg.frames(stage, rows)[form]
    return D.to_series(pd.DataFrame({"ticker": f["ticker"].to_numpy(), "date": f["date"].to_numpy(), "tdate": rows["tdate"].to_numpy(), "rv": f["rv"].to_numpy(), "f": f["f"].to_numpy()}))


def old_series(stage: str, h: int, form: str, extra: dict) -> pd.DataFrame:
    """Ряд чтения А пары старой версии (ступени до круга 8): ячейки якорей 2017–2025 плюс строки конца декабря 2025 (`st26_stroki.build_all`, побитная сверка с файлами встроена)."""
    from models_v2.gl3v.xgbtik import ocenka, st26_metrika as MK
    check_opened(stage, form)
    rows = MK.read_rows_a(stage, h, extra=extra[(stage, h)])
    f = ocenka.form_frames(rows)[form]
    return D.to_series(pd.DataFrame({"ticker": f["ticker"].to_numpy(), "date": f["date"].to_numpy(), "tdate": rows["tdate"].to_numpy(), "rv": f["rv"].to_numpy(), "f": f["f"].to_numpy()}))


def old_extra() -> dict:
    """Строки конца декабря 2025 трёх ступеней старой версии."""
    from models_v2.gl3v.xgbtik import st26_stroki as SK
    return SK.build_all(pairs=tuple((s, h) for h, (s, _) in OLD.items()), log=lambda s: None)


def k14_path(h: int, kind: str) -> Path:
    return K14_DIR / f"{K14_PREFIX}_POTERI_{kind}_h{h}.parquet"


def k14_series(h: int, kind: str = "full") -> pd.DataFrame:
    """Ряд HAR-J K14 чтения А: kind = full (даты 2017–2025, общий прогон) или T2019 (отдельный прогон теста 2019; строки rol = test2019). sha256 файла сверяется; потери файла сверяются с пересчётом."""
    p = k14_path(h, kind)
    if sha_of(p) != POTERI_SHA[(kind, h)]:
        raise D.Refusal(f"{p.name}: sha256 не совпал с README ряда")
    d = pd.read_parquet(p)
    if kind == "T2019":
        d = d[d["rol"] == "test2019"]
    s = D.to_series(d.rename(columns={"tp": "tdate"})[["ticker", "date", "tdate", "rv", "f"]])
    v = d[d["v_m17"]].rename(columns={"tp": "tdate"})
    if len(v) != len(s) or not np.allclose(v["loss"].to_numpy(), s["loss"].to_numpy(), rtol=1e-12, atol=0.0):
        raise D.Refusal(f"{p.name}: строки или потери файла не совпали с пересчётом")
    return s


def input_shas() -> dict:
    """{имя: sha256} входов сравнения: файлы выбора, оценки dev, потерь K14, матрица, ряды опор версии и старой опоры."""
    from models_v2.gl3v.xgbtik import st35_opora as OP
    out = {"krug_11/VYBOR_K11.csv": sha_of(VYBOR), "krug_11/OCENKA_dev_L2.csv": sha_of(OCENKA_DEV), "matrica_234.parquet": sha_of(MATRIX)}
    for kind, h in sorted(POTERI_SHA):
        out[f"HAR-J K14 POTERI_{kind}_h{h}.parquet"] = sha_of(k14_path(h, kind))
    for name in ("lxc62g", "st"):
        for h in HS:
            out[f"ряд опоры {name} h{h}"] = OP.file_sha(name, h)
    return out
