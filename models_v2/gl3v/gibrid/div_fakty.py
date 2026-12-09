"""Z29, К19 (часть А): чтение и сведение фактов о датах рекомендаций совета директоров и решений собраний — `docs/plany/gibrid/fakty/div_k16/PAKET_*.csv` (столбцы — `zadaniya/Z27_fakty_div_k16.md`).

Код принимает любой набор файлов `PAKET_*.csv` папки (позже добавятся новые). Используются только факты с `*_podtv = 1` (Д8: первичное раскрытие или два независимых источника).
Ключ события — (ticker, record_date_svod, dps_svod); в рабочий набор (`div_dop.kontekst()["raw"]`) ставится по тикеру и дате реестра, размер сверяется (допуск 1e-3, единицы свода → единицы цен `t4k1.events.fix_units`).
Событие в нескольких пакетах: группа `rek_*` — из строки с `rek_podtv = 1`, группа `sobr_*` — из строки с `sobr_podtv = 1`; две подтверждённые строки расходятся — `ValueError` (остановиться и доложить).
Известность публикации (`izvestno_s`): K < d, либо K = d и время непусто и не позже 18:00 мск; пустая дата публикации решения собрания — K = первая сессия после `sobr_data`.
Мутации — функции-крючки: `izvestno_s` ((а) — K = d известно без времени), `podtverzhdeno` ((д) — используется событие с `*_podtv = 0`).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from models_v2.gl3v.t4k1 import events as E0

from . import puti

PAPKA = puti.REPO / "docs/plany/gibrid/fakty/div_k16"
KOLONKI = ("ticker,record_date_svod,dps_svod,rek_publ_data,rek_publ_vremya,rek_dps,rek_reestr,rek_ist1,rek_ist2,rek_podtv,sobr_data,sobr_publ_data,sobr_publ_vremya,sobr_dps,sobr_reestr,"
           "sobr_ist1,sobr_ist2,sobr_podtv,zased_obyavl_data,zased_ist,primechanie").split(",")
DATY = ("record_date_svod", "rek_publ_data", "rek_reestr", "sobr_data", "sobr_publ_data", "sobr_reestr", "zased_obyavl_data")
POLYA_REK = ["rek_publ_data", "rek_publ_vremya", "rek_dps", "rek_reestr"]
POLYA_SOBR = ["sobr_data", "sobr_publ_data", "sobr_publ_vremya", "sobr_dps", "sobr_reestr"]
PREDEL_MIN, TOL_DPS = 18 * 60, 1e-3
SDVIG_DEN, ZAKON = pd.Timedelta(days=1), pd.Timedelta(days=10)
STOLBCY = ["ticker", "record_date", "dps_svod", "dps", "paket", "raw_i", "v_nabore", "rek_podtv", "sobr_podtv", "rek_ok", "rek_publ", "rek_izv", "rek_dps", "rek_reestr", "rek_utv",
           "sobr_ok", "sobr_publ", "sobr_vremya", "sobr_izv", "stary_izv", "prichina_rek", "prichina_sobr"]


def chitat(papka=PAPKA) -> pd.DataFrame:
    """Все `PAKET_*.csv` папки одной таблицей: даты — Timestamp, размеры — float, `*_podtv` — 0/1, столбец `paket`; неверные столбцы — `ValueError`."""
    parts = []
    for f in sorted(Path(papka).glob("PAKET_*.csv")):
        d = pd.read_csv(f)
        if list(d.columns) != KOLONKI:
            raise ValueError(f"{f.name}: столбцы не совпали с Z27")
        parts.append(d.assign(paket=f.stem[len("PAKET_"):]))
    if not parts:
        return pd.DataFrame(columns=[*KOLONKI, "paket"])
    d = pd.concat(parts, ignore_index=True)
    for c in DATY:
        d[c] = pd.to_datetime(d[c])
    for c in ("dps_svod", "rek_dps", "sobr_dps"):
        d[c] = d[c].astype(float)
    return d.assign(rek_podtv=d["rek_podtv"].fillna(0).astype(int), sobr_podtv=d["sobr_podtv"].fillna(0).astype(int))


def podtverzhdeno(z) -> bool:
    """Факт подтверждён: `*_podtv = 1` (мутация (д) — любой факт)."""
    return bool(z == 1)


def vremya_minuty(v):
    """«ЧЧ:ММ» → минуты от полуночи; пусто или не время — None."""
    if not isinstance(v, str) or ":" not in v:
        return None
    h, m = v.strip().split(":")[:2]
    return int(h) * 60 + int(m)


def izvestno_s(data, vremya):
    """Первая дата d, на которую публикация `data` известна: K < d, либо K = d и время непусто и не позже 18:00 (иначе K + 1 день); нет даты — NaT (мутация (а) — K = d известно и без времени)."""
    if pd.isna(data):
        return pd.NaT
    m = vremya_minuty(vremya)
    return pd.Timestamp(data) if (m is not None and m <= PREDEL_MIN) else pd.Timestamp(data) + SDVIG_DEN


def posle_sessii(data, cal) -> pd.Timestamp:
    """Первая сессия строго после `data` (`cal` — отсортированные даты сессий)."""
    j = int(np.searchsorted(cal, np.datetime64(data), side="right"))
    return pd.Timestamp(cal[j]) if j < len(cal) else pd.NaT


def edinicy(ticker: str, record) -> float:
    """Множитель единиц свода → единицы цен (обратный сплит: `t4k1.events.fix_units`)."""
    return float(E0.fix_units(pd.DataFrame(dict(ticker=[ticker], record_date=[record], dps=[1.0])))["dps"].iloc[0])


def podtv_stroka(g: pd.DataFrame, pref: str, polya: list, klyuch):
    """Строка группы с `{pref}_podtv = 1` (None — нет); несколько подтверждённых с разными полями — ошибка."""
    r = g[[podtverzhdeno(z) for z in g[f"{pref}_podtv"]]]
    if len(r[polya].drop_duplicates()) > 1:
        raise ValueError(f"{klyuch}: подтверждённые строки {pref}_* расходятся: " + "; ".join(r["paket"] + ":" + r[polya].astype(str).agg("|".join, axis=1)))
    return r.iloc[0] if len(r) else None


def sopostavit(raw: pd.DataFrame, t: str, rec, dps_svod: float, k: float) -> int:
    """Позиция события в наборе: тот же тикер и реестр, размер в единицах свода совпал (1e-3); нет — −1."""
    c = raw[(raw["ticker"] == t) & (raw["record_date"] == rec)]
    if c.empty:
        return -1
    err = (c["dps"].to_numpy() / k - dps_svod) / dps_svod
    j = int(np.argmin(np.abs(err)))
    return int(c.index[j]) if abs(err[j]) <= TOL_DPS else -1


def sovpalo(svod_dps: float, dps: float, rec, reestr) -> bool:
    """Размер (относительно свода, допуск 1e-3) и дата реестра совпали."""
    return bool(pd.notna(dps) and pd.notna(reestr) and abs(dps - svod_dps) <= TOL_DPS * abs(svod_dps) and pd.Timestamp(reestr) == pd.Timestamp(rec))


def rekomendaciya(r: dict, rr, svod_dps: float, k: float) -> dict:
    """Группа `rek_*` события: пригодна для Др (подтверждена, в наборе, есть дата публикации, размер и реестр)."""
    if rr is None:
        return dict(r, prichina_rek="не подтверждена (rek_podtv ≠ 1)" if r["rek_ist1"] else "рекомендация не найдена")
    if r["raw_i"] < 0:
        return dict(r, prichina_rek="нет в рабочем наборе")
    if pd.isna(rr["rek_dps"]) or pd.isna(rr["rek_reestr"]) or pd.isna(rr["rek_publ_data"]):
        return dict(r, prichina_rek="нет размера, даты реестра или даты публикации рекомендации")
    return dict(r, rek_ok=True, rek_publ=rr["rek_publ_data"], rek_izv=izvestno_s(rr["rek_publ_data"], rr["rek_publ_vremya"]), rek_dps=float(rr["rek_dps"]) * k, rek_reestr=rr["rek_reestr"],
                rek_utv=sovpalo(svod_dps, rr["rek_dps"], r["record_date"], rr["rek_reestr"]), prichina_rek="используется")


def reshenie(r: dict, sr, svod_dps: float, cal) -> dict:
    """Группа `sobr_*` события: пригодна для Дс (подтверждена, в наборе, размер и реестр совпали с набором)."""
    if sr is None:
        return dict(r, prichina_sobr="не подтверждено (sobr_podtv ≠ 1)" if r["sobr_ist1"] else "решение не найдено")
    if r["raw_i"] < 0:
        return dict(r, prichina_sobr="нет в рабочем наборе")
    publ, vr = sr["sobr_publ_data"], sr["sobr_publ_vremya"]
    if pd.isna(publ):
        publ, vr = (posle_sessii(sr["sobr_data"], cal) if pd.notna(sr["sobr_data"]) else pd.NaT), np.nan
    if pd.isna(publ):
        return dict(r, prichina_sobr="нет ни даты публикации, ни даты собрания")
    if not sovpalo(svod_dps, sr["sobr_dps"], r["record_date"], sr["sobr_reestr"]):
        return dict(r, prichina_sobr=f"утверждённые размер/реестр не совпали с набором: {sr['sobr_dps']}/{sr['sobr_reestr']} против {svod_dps}/{r['record_date']:%Y-%m-%d}")
    return dict(r, sobr_ok=True, sobr_publ=publ, sobr_vremya=vr if isinstance(vr, str) else "", sobr_izv=izvestno_s(publ, vr), prichina_sobr="используется")


def svesti(F: pd.DataFrame, raw: pd.DataFrame, cal) -> pd.DataFrame:
    """Одна строка на событие фактов (`STOLBCY`): подтверждения, позиция в наборе `raw` (`raw_i`; −1 — нет), рек. и решение, прежняя дата известности `stary_izv`, причины. `raw` — с индексом 0…n−1."""
    rows = []
    if len(F):
        F = F.assign(_dps=F["dps_svod"].round(9))
    for (t, rec, dps9), g in (F.groupby(["ticker", "record_date_svod", "_dps"], sort=False) if len(F) else []):
        dps_svod, k = float(g["dps_svod"].iloc[0]), edinicy(t, rec)
        i = sopostavit(raw, t, rec, dps_svod, k)
        kl = (t, rec, dps_svod)
        rr, sr = podtv_stroka(g, "rek", POLYA_REK, kl), podtv_stroka(g, "sobr", POLYA_SOBR, kl)
        r = dict.fromkeys(STOLBCY, None) | dict(ticker=t, record_date=rec, dps_svod=dps_svod, paket=",".join(sorted(g["paket"].unique())), raw_i=i, v_nabore=i >= 0, rek_podtv=rr is not None, sobr_podtv=sr is not None,
                                                  rek_ok=False, sobr_ok=False, dps=float(raw.loc[i, "dps"]) if i >= 0 else dps_svod * k, rek_ist1=bool(g["rek_ist1"].notna().any()), sobr_ist1=bool(g["sobr_ist1"].notna().any()))
        r["stary_izv"] = max(raw.loc[i, "announce_pit"], rec - ZAKON) if i >= 0 else pd.NaT
        r = reshenie(rekomendaciya(r, rr, dps_svod, k), sr, dps_svod, cal)
        rows.append({c: r[c] for c in STOLBCY})
    out = pd.DataFrame(rows, columns=STOLBCY)
    return out.astype({c: bool for c in ("v_nabore", "rek_podtv", "sobr_podtv", "rek_ok", "sobr_ok")}).assign(rek_utv=lambda x: x["rek_utv"].fillna(False).astype(bool))


def zagruzit(raw: pd.DataFrame, cal, papka=PAPKA) -> pd.DataFrame:
    """Факты папки, сведённые с рабочим набором: `svesti(chitat(papka), raw, cal)`."""
    return svesti(chitat(papka), raw, cal)
