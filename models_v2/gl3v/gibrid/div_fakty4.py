"""Z36, К21 (часть А): сведение четырёх проходов фактов о дивидендах — `fakty/div_k16/`, `div_k16_dop/`, `div_k17/`, `div_k18/` — с тремя уточнениями карточки (включаются по отдельности, `Utochneniya`).

Правило сведения проходов — Z33 п. 1 (`div_fakty3.svesti_prohody`, без изменений: подтверждённая строка позднего прохода заменяет строку раннего в своей группе; различные даты публикации — берётся более поздняя; У-23 — до сведения).
Порядок обработки таблицы одного прохода: чтение (нечисловой размер) → У-26 → сведение → сверка с набором (У-25).
У-25: размер источника совпадает со сводом, если после округления значения источника до числа знаков после запятой значения свода они равны, либо относительное расхождение ≤ 1e-3 (одна функция сверки: утверждённый размер решения и «утверждена» рекомендация).
У-26: у всех строк LKOH время публикации (`rek_publ_vremya`, `sobr_publ_vremya`) считается пустым: время на lukoil.ru — время правки страницы; публикация известна со следующего дня.
Нечисловой размер (`rek_dps`, `sobr_dps`: «165/234/309», «не менее …») — пропуск: рекомендация (решение) не используется, причина — в таблице событий; выключено — `ValueError` (как у старого чтения).
Все уточнения выключены и три первые папки — результат побитно равен `div_fakty3.zagruzit3`.
Мутации — функции-крючки: `ubrat_vremya_lkoh` ((а) — время не убрано), `razmer_sovpal` ((б) — без округления), `chislo` ((в) — нечисловой размер приводится к числу); (г) — `div_fakty3.vybrat`.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from . import div_fakty as DF, div_fakty3 as DF3

PAPKI4 = (*DF3.PAPKI, DF3.FAKTY / "div_k18")
TOL = DF.TOL_DPS
TIKER_U26 = "LKOH"
STOLBCY4 = [*DF.STOLBCY, "rek_dps_tekst", "sobr_dps_tekst"]


@dataclass(frozen=True)
class Utochneniya:
    """Уточнения карточки К21: У-25 (сверка размера), У-26 (время LKOH), нечисловой размер."""
    u25: bool = True
    u26: bool = True
    nechisl: bool = True


NET, VSE = Utochneniya(False, False, False), Utochneniya()


def chislo(tekst) -> float:
    """Размер из текста: число или пропуск (мутация (в) — первое число из текста приводится к размеру)."""
    try:
        return float(str(tekst).strip().replace(",", "."))
    except ValueError:
        return float("nan")


def znakov(x: float) -> int:
    """Число знаков после запятой значения свода."""
    s = np.format_float_positional(round(float(x), 9), trim="-")
    return len(s.split(".")[1]) if "." in s else 0


def razmer_sovpal(svod: float, dps: float) -> bool:
    """У-25: размер источника равен своду после округления до числа знаков свода, либо относительное расхождение ≤ 1e-3 (мутация (б) — без округления)."""
    if abs(dps - svod) <= TOL * abs(svod):
        return True
    return bool(abs(round(float(dps), znakov(svod)) - round(float(svod), 9)) < 1e-12)


def sovpalo4(svod_dps: float, dps: float, rec, reestr) -> bool:
    """Размер (У-25) и дата реестра совпали со сводом (`div_fakty.sovpalo` с проверкой размера по `razmer_sovpal`)."""
    return bool(pd.notna(dps) and pd.notna(reestr) and razmer_sovpal(svod_dps, dps) and pd.Timestamp(reestr) == pd.Timestamp(rec))


def chitat4(papka, nechisl: bool = True) -> tuple:
    """Все `PAKET_*.csv` папки: (таблица в формате `div_fakty.chitat`, {(ticker, record_date_svod, dps_svod до 9 знаков): {"rek": текст, "sobr": текст}} — нечисловые размеры). Не читаемый как число размер — пропуск; `nechisl` выключено — `ValueError`."""
    parts, nech = [], {}
    for f in sorted(Path(papka).glob("PAKET_*.csv")):
        d = pd.read_csv(f)
        if list(d.columns) != DF.KOLONKI:
            raise ValueError(f"{f.name}: столбцы не совпали с Z27")
        for c, g in (("rek_dps", "rek"), ("sobr_dps", "sobr")):
            if d[c].dtype == object:
                tx = d[c].where(d[c].notna(), None)
                num = pd.Series([chislo(x) if x is not None else float("nan") for x in tx], index=d.index)
                bad = tx.notna() & num.isna()
                if bad.any() and not nechisl:
                    raise ValueError(f"{f.name}: нечисловой {c} {sorted(set(tx[bad]))} (уточнение «нечисловой размер» не включено)")
                for i in d.index[bad]:
                    nech.setdefault((d.at[i, "ticker"], pd.Timestamp(d.at[i, "record_date_svod"]), round(float(d.at[i, "dps_svod"]), 9)), {})[g] = str(tx[i])
                d[c] = num
        parts.append(d.assign(paket=f.stem[len("PAKET_"):]))
    if not parts:
        return pd.DataFrame(columns=[*DF.KOLONKI, "paket"]), nech
    d = pd.concat(parts, ignore_index=True)
    for c in DF.DATY:
        d[c] = pd.to_datetime(d[c])
    for c in ("dps_svod", "rek_dps", "sobr_dps"):
        d[c] = d[c].astype(float)
    return d.assign(rek_podtv=d["rek_podtv"].fillna(0).astype(int), sobr_podtv=d["sobr_podtv"].fillna(0).astype(int)), nech


def ubrat_vremya_lkoh(F: pd.DataFrame) -> pd.DataFrame:
    """У-26: время публикации у всех строк LKOH — пусто (мутация (а) — время остаётся)."""
    m = (F["ticker"] == TIKER_U26).to_numpy()
    return F.assign(**{c: pd.Series(np.where(m, np.nan, F[c].astype(object)), index=F.index, dtype=object) for c in ("rek_publ_vremya", "sobr_publ_vremya")})


def rekomendaciya4(r: dict, rr, svod_dps: float, k: float, sovpalo) -> dict:
    """`div_fakty.rekomendaciya` со сверкой размера и реестра `sovpalo`."""
    if rr is None or r["raw_i"] < 0 or pd.isna(rr["rek_dps"]) or pd.isna(rr["rek_reestr"]) or pd.isna(rr["rek_publ_data"]):
        return DF.rekomendaciya(r, rr, svod_dps, k)
    return dict(r, rek_ok=True, rek_publ=rr["rek_publ_data"], rek_izv=DF.izvestno_s(rr["rek_publ_data"], rr["rek_publ_vremya"]), rek_dps=float(rr["rek_dps"]) * k, rek_reestr=rr["rek_reestr"],
                rek_utv=sovpalo(svod_dps, rr["rek_dps"], r["record_date"], rr["rek_reestr"]), prichina_rek="используется")


def reshenie4(r: dict, sr, svod_dps: float, cal, sovpalo) -> dict:
    """`div_fakty.reshenie` со сверкой размера и реестра `sovpalo`."""
    if sr is None or r["raw_i"] < 0:
        return DF.reshenie(r, sr, svod_dps, cal)
    publ, vr = sr["sobr_publ_data"], sr["sobr_publ_vremya"]
    if pd.isna(publ):
        publ, vr = (DF.posle_sessii(sr["sobr_data"], cal) if pd.notna(sr["sobr_data"]) else pd.NaT), np.nan
    if pd.isna(publ):
        return dict(r, prichina_sobr="нет ни даты публикации, ни даты собрания")
    if not sovpalo(svod_dps, sr["sobr_dps"], r["record_date"], sr["sobr_reestr"]):
        return dict(r, prichina_sobr=f"утверждённые размер/реестр не совпали с набором: {sr['sobr_dps']}/{sr['sobr_reestr']} против {svod_dps}/{r['record_date']:%Y-%m-%d}")
    return dict(r, sobr_ok=True, sobr_publ=publ, sobr_vremya=vr if isinstance(vr, str) else "", sobr_izv=DF.izvestno_s(publ, vr), prichina_sobr="используется")


def svesti4(F: pd.DataFrame, raw: pd.DataFrame, cal, u25: bool = True, nech: dict | None = None) -> pd.DataFrame:
    """`div_fakty.svesti` (одна строка на событие, `STOLBCY`) со сверкой размера по У-25 (`u25`); `nech` — нечисловые размеры: причина «нечисловой размер …» вместо «нет размера …»; столбцы `rek_dps_tekst`, `sobr_dps_tekst`."""
    sov, nech = (sovpalo4 if u25 else DF.sovpalo), nech or {}
    rows = []
    F = F.assign(_dps=F["dps_svod"].round(9)) if len(F) else F
    for (t, rec, dps9), g in (F.groupby(["ticker", "record_date_svod", "_dps"], sort=False) if len(F) else []):
        dps_svod, k = float(g["dps_svod"].iloc[0]), DF.edinicy(t, rec)
        i = DF.sopostavit(raw, t, rec, dps_svod, k)
        kl = (t, rec, dps_svod)
        rr, sr = DF.podtv_stroka(g, "rek", DF.POLYA_REK, kl), DF.podtv_stroka(g, "sobr", DF.POLYA_SOBR, kl)
        r = dict.fromkeys(STOLBCY4, None) | dict(ticker=t, record_date=rec, dps_svod=dps_svod, paket=",".join(sorted(g["paket"].unique())), raw_i=i, v_nabore=i >= 0, rek_podtv=rr is not None, sobr_podtv=sr is not None,
                                                  rek_ok=False, sobr_ok=False, dps=float(raw.loc[i, "dps"]) if i >= 0 else dps_svod * k, rek_ist1=bool(g["rek_ist1"].notna().any()), sobr_ist1=bool(g["sobr_ist1"].notna().any()))
        r["stary_izv"] = max(raw.loc[i, "announce_pit"], rec - DF.ZAKON) if i >= 0 else pd.NaT
        r = reshenie4(rekomendaciya4(r, rr, dps_svod, k, sov), sr, dps_svod, cal, sov)
        tx = nech.get((t, pd.Timestamp(rec), round(dps_svod, 9)), {})
        r["rek_dps_tekst"], r["sobr_dps_tekst"] = tx.get("rek", ""), tx.get("sobr", "")
        if tx.get("rek") and not r["rek_ok"] and rr is not None:
            r["prichina_rek"] = f"нечисловой размер рекомендации «{tx['rek']}» — рекомендация не используется"
        if tx.get("sobr") and not r["sobr_ok"] and sr is not None:
            r["prichina_sobr"] = f"нечисловой размер решения «{tx['sobr']}» — решение не используется"
        rows.append({c: r[c] for c in STOLBCY4})
    out = pd.DataFrame(rows, columns=STOLBCY4)
    return out.astype({c: bool for c in ("v_nabore", "rek_podtv", "sobr_podtv", "rek_ok", "sobr_ok")}).assign(rek_utv=lambda x: x["rek_utv"].fillna(False).astype(bool))


def zagruzit4(raw: pd.DataFrame, cal, papki=PAPKI4, u: Utochneniya = VSE) -> pd.DataFrame:
    """События проходов `papki`, сведённые с рабочим набором `raw` с уточнениями `u`: столбцы `STOLBCY4` и `info` (`prohody`, `rek_prohod`, `sobr_prohod`, `rek_podtv_prohody`, `sobr_podtv_prohody`, расхождения, `u23`). Пустой список папок — пустой набор."""
    Fs, nech = [], {}
    for p in papki:
        F, n = chitat4(p, u.nechisl)
        Fs.append(ubrat_vremya_lkoh(F) if u.u26 else F)
        nech |= n
    F, info = DF3.svesti_prohody(Fs, cal)
    S = svesti4(F, raw, cal, u.u25, nech)
    if S.empty:
        return S.assign(**{c: pd.Series(dtype=object) for c in info.columns if c not in S.columns and c != "dps9"}).astype({"u23": bool})
    out = S.assign(dps9=S["dps_svod"].astype(float).round(9)).merge(info, on=["ticker", "record_date", "dps9"], how="left").drop(columns="dps9")
    return out.assign(u23=out["u23"].fillna(False).astype(bool))
