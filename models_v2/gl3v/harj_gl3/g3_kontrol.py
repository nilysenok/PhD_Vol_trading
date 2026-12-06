"""HARJ-GLAVA3, блок 11: контроли сборки `ctl` пакета базовой K14.W62 (`g3_baza`) — то, что до 06.12.2026 проверялось для K11.Jl15 (`g3_vyhod.assemble`). Движок центрирования (`harj_centr.ct_dvizhok`, только импорт; клетка круга 14 посчитана,
новых клеток и кругов нет) пересчитывает на основной панели (до 03.02.2026, охрана дат `g3_ohrana`) якоря 2025 и 2026 базовой:
(1) якорь 2025 равен рядам full базовой (`step == 2025`): ключи, rv, признак замены равны, f — до 1e-12; (2) якорь 2026 равен выложенному ряду 2026: те же равенства; (3) обучение якоря 2026: дата пары ≤ 31.12.2024, цель ≤ 31.12.2025, не меньше N_MIN пар на бумагу (`g3_god2026.check_anchor`);
(4) шесть чисел (М17 full и тест 2019) равны записи `CENTR/K14/STUPENI.csv` (запись — шесть знаков: 5.1e-7); (5) годовые числа таблицы 3.2 равны `ITOG2/GODA.csv` (1e-12). Нарушение — исключение (сборка и `--check` не проходят)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.harj_itog2 import i2_vers_info as VI

from . import g3_god2026 as G, g3_konst as K, g3_metriki as M, g3_obshie as OB, g3_ohrana as O, g3_tablicy as T

TOL, TOL_ROUNDED = 1e-12, 5.1e-7


def cell():
    """Клетка базовой из `CENTR/K14/KLETKI.csv` (импорт движка центрирования — внутри функции: `harj_centr` сам импортирует `harj_gl3`)."""
    from models_v2.gl3v.harj_centr import ct_spec as CS  # noqa: PLC0415

    return next(c for c in CS.read_cells(14) if c.id == VI.BASE)


def anchor(p: pd.DataFrame, c, h: int, year: int) -> tuple:
    """(кадр прогнозов якоря `year` движком центрирования, сведения обучения после `check_anchor`); даты прогноза и цели — не позже LIMIT."""
    from models_v2.gl3v.harj_centr import ct_dvizhok as CD  # noqa: PLC0415

    fr, info = CD.forecast(p, c, h, "full", years=(year,))
    O.assert_limit(fr["date"], f"прогнозы якоря {year}, h{h}")
    O.assert_limit(fr["tp"], f"цели якоря {year}, h{h}")
    return fr, G.check_anchor(info, year)


def compare(fr: pd.DataFrame, ref: pd.DataFrame, what: str) -> dict:
    """Кадр движка равен ряду: те же ключи (бумага, дата), rv, tp, признак замены; f — наибольшее относительное расхождение; иначе AnchorError."""
    key = ["ticker", "date"]
    a, b = (x.assign(date=pd.to_datetime(x["date"])).sort_values(key).reset_index(drop=True) for x in (fr, ref))
    same = len(a) == len(b) and all((a[k].to_numpy() == b[k].to_numpy()).all() for k in ("ticker", "date", "repl")) and np.array_equal(a["rv"].to_numpy(), b["rv"].to_numpy())
    if not same:
        raise G.AnchorError(f"{what}: пересчёт движком не совпал с рядом (ключи, rv или замены)")
    rel = float(np.max(np.abs(a["f"].to_numpy() / b["f"].to_numpy() - 1.0))) if len(a) else 0.0
    if rel > TOL:
        raise G.AnchorError(f"{what}: f не совпал, наибольшее относительное расхождение {rel:.1e}")
    return {"строк": int(len(a)), "max_отн": rel}


def six_numbers(Zf: dict, Zt: dict) -> dict:
    """М17 full и тест 2019 базовой против `CENTR/K14/STUPENI.csv` (запись — шесть знаков); расхождение — ValueError."""
    st = VI.stupeni(VI.BASE)
    out = {}
    for h in K.HORIZONS:
        for key, got in ((f"full_h{h}", M.m17_years(Zf[h], K.YEARS)), (f"test2019_h{h}", M.m17_years(Zt[h], [2019]))):
            out[key] = {"расчёт": float(got), "CENTR": float(st[key])}
            if abs(got - float(st[key])) > TOL_ROUNDED:
                raise ValueError(f"контрольное число {key}: {got} ≠ запись CENTR {st[key]}")
    return out


def kontrol(p: pd.DataFrame, Zf: dict, Zt: dict, Z26: dict, tabs: dict) -> dict:
    """ctl пакета базовой: якорь 2025 против рядов, пересчёт якоря 2026 движком и его обучение, шесть чисел, годовые числа, общие ключи, панель."""
    c = cell()
    a25, a26, y26, trn = {}, {}, {}, {}
    for h in K.HORIZONS:
        fr, _ = anchor(p, c, h, 2025)
        a25[h] = compare(fr, Zf[h][Zf[h]["step"] == 2025], f"якорь 2025 h{h}")["max_отн"]
        fr, trn[h] = anchor(p, c, h, K.YEAR_2026)
        fr = fr[(pd.to_datetime(fr["date"]).dt.year == K.YEAR_2026) & (pd.to_datetime(fr["tp"]) <= K.LIMIT)]
        y26[h] = compare(fr, Z26[h], f"якорь 2026 h{h}")
    if not all(pd.Timestamp(v["max_date"]) <= K.TRAIN_MAX_DATE_2026 and pd.Timestamp(v["max_tp"]) <= K.TRAIN_MAX_TP_2026 for v in trn.values()):
        raise G.AnchorError("обучение якоря 2026 выходит за 31.12.2024 (дата пары) или 31.12.2025 (цель)")
    ck = OB.common_keys()
    return {"контрольные_числа": six_numbers(Zf, Zt), "GODA": T.check_goda(tabs["T3_2"]), "якорь_2025_макс_отн": a25, "якорь_2026": trn, "якорь_2026_против_ряда": y26,
            "общие_ключи": {h: len(ix) for h, ix in ck.items()}, "общие_ключи_sha": OB.keys_sha(ck), "панель_последняя_дата": str(p["date"].max().date()), "панель_строк": int(len(p))}
