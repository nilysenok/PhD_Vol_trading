"""M3: вариант, выбранный без взгляда на тест (Д-010, уточнение 5): для каждой стратегии — вариант кругов 1–2 с наибольшим Шарпом
за 2018–2021 среди имеющих там не меньше 17 входов (в среднем один на бумагу); при равенстве — меньший номер. Его шесть
показателей и мера на 2022–2025 берутся из таблиц кругов (они построены из реестра попыток; здесь ничего не пересчитывается);
рядом — пара из двух таких вариантов с мерой (наибольшая из двух) и планкой. Файл: tables/m_vybor_po_validacii.csv."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pandas as pd  # noqa: E402

import m_krug_tablicy as T  # noqa: E402
import m_otbor as M  # noqa: E402
import m_tablicy2 as T2  # noqa: E402

MIN_VHODOV = 17
SHARP_V = f"sharpe_ew{T2.R.SUFFIKS}"
VHODOV_V = f"vhodov_vsego{T2.R.SUFFIKS}"
KOLONKI = (["stroka", "strategiya", "krug", "nomer", "otlichie", "hash"] + T2.VALID_KOLONKI + M.POKAZ
           + ["mera_strategii", "sharpe_vyshe_nulya", "planka"])


def vybrat(d):
    """{стратегия: строка}: наибольший Шарп 2018–2021 среди вариантов с vhodov_vsego_2018_2021 ≥ 17; равенство — меньший номер."""
    dopusk = d[d[VHODOV_V] >= MIN_VHODOV]
    return {s: g.sort_values([SHARP_V, "nomer"], ascending=[False, True]).iloc[0] for s, g in dopusk.groupby("strategiya")}


def stroki(d):
    """Строки таблицы: «выбран по 2018–2021» для каждой стратегии и (если выбраны обе) строка пары."""
    lu = vybrat(d)
    rows = []
    for s in ("S5", "S6"):
        if s in lu:
            r = lu[s]
            rows.append({"stroka": "выбран по 2018–2021", "strategiya": s, "planka": M.mera_strategii(
                [r[k] for k in M.POKAZ], _celi()[s])[2], **{k: r[k] for k in KOLONKI if k in r.index and k != "planka"}})
    if len(lu) == 2:
        m = max(lu["S5"]["mera_strategii"], lu["S6"]["mera_strategii"])
        rows.append({"stroka": "пара выбранных", "strategiya": "S5×S6", "nomer": f"S5 №{lu['S5']['nomer']} × S6 №{lu['S6']['nomer']}",
                     "mera_strategii": m, "planka": T.planka_pary(m, lu["S5"]["sharpe_ew"], lu["S6"]["sharpe_ew"])})
    return pd.DataFrame(rows, columns=KOLONKI)


def _celi():
    return M.prochitat_celi()


def soedinit(vse, val):
    """Таблицы кругов vse + показатели 2018–2021 (столбцы с суффиксом) из таблицы валидации val — по хэшу описания."""
    vse = vse.drop(columns=[c for c in T2.VALID_KOLONKI if c in vse.columns])
    return vse.merge(val[["hash"] + T2.VALID_KOLONKI], on="hash", how="inner").drop_duplicates("hash", keep="last")


def vybrannye(vse, val):
    """{стратегия: строка} выбранных по 2018–2021 вариантов (те же, что в m_vybor_po_validacii.csv); нет данных — пустой словарь."""
    return vybrat(soedinit(vse, val)) if len(vse) and len(val) else {}


def sobrat(vse, val):
    """Таблица выбора по 2018–2021 из таблиц кругов vse и таблицы валидации val (DataFrame; столбцы с суффиксом _2018_2021) —
    ровно то, что пишется в m_vybor_po_validacii.csv (круглённая до 6 знаков, целые столбцы). Пустые входы — пустая таблица."""
    if not len(vse) or not len(val):
        return pd.DataFrame(columns=KOLONKI), pd.DataFrame(columns=KOLONKI)
    f = stroki(soedinit(vse, val))
    g = f.round(6)
    g["krug"] = g["krug"].astype("Int64")  # целое (у строки пары пусто), а не «2.0»
    g["vhodov_vsego_2018_2021"] = g["vhodov_vsego_2018_2021"].astype("Int64")
    return f, g


def postroit(tabl=T.TABL):
    """Читает таблицы кругов и m_validaciya.csv, пишет m_vybor_po_validacii.csv; возвращает таблицу."""
    tabl = Path(tabl)
    f, g = sobrat(T2.vse_krugi(tabl), T2.chitat_validaciyu(tabl))
    if len(g):
        g.to_csv(tabl / "m_vybor_po_validacii.csv", index=False)
    return f
