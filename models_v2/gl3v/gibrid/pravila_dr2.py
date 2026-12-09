"""Z42, К22 (часть Б): слой Др на расширенном наборе рекомендаций — обёртка над `pravila_dr` (логика слоя — `DR.sobytiya_dr`, `DR.slagaemoe`, `DR.phat` — не копируется).

Набор (`GATES_Z42.md`, чтения 2–7): каждая рекомендация с `rek_podtv = 1`, числовым размером, предложенной датой реестра и датой публикации, независимо от исхода — из строк выплаченных событий (прежний набор `rek_ok` и строки вне рабочего набора) и из `NEUTV_*`
(`div_fakty5`); жёсткий набор — плюс строки `NEUTV_*` с `rek_podtv = 0` (кроме «условных»: нет единой рекомендации совета, У-28). Одна рекомендация — один раз (ключ: бумага, дата публикации; выплаченное событие сильнее строки `NEUTV_*`).
Исход: выплаченное событие — дата Дс / прежнего правила (как в прежнем слое); строка `NEUTV_*` — подтверждённая дата публикации исхода (`izvestno_s`), не подтверждён — `FAR` (слагаемое действует до прошедшего дня гэпа; в p̂ не входит), не позже даты известности выплаченного события той же бумаги с тем же днём гэпа (без двойного счёта с D1).
`a` (утверждена без изменения) — только выплаченное событие с `rek_utv`; любая строка `NEUTV_*` — не `a`.
Мутации — функции-крючки: `data_ishoda` ((а) — исход известен с даты события, а не публикации), `vhodit_v_nabor` ((в) — отклонённые и изменённые выпадают из набора: дефект У-27); (б) — `DR.iskhody_izvestny`, (г) — `DR.razmer_i_reestr`, (д) — `DR.aktivno`.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.t4c5 import events as EV

from . import div_fakty as DF, div_fakty3 as DF3, div_fakty4 as D4, pravila_dr as DR

FAR = pd.Timestamp("2200-01-01")
USLOVNYJ = "условн"
STOLBCY_X = ["rek_publ", "istochnik", "ishod", "ishod_izv", "osnovnoj", "rek_reestr"]
POLYA_S = ["ticker", "record_date", "dps", "raw_i", "rek_ok", "rek_izv", "rek_dps", "rek_reestr", "rek_utv"]


def data_ishoda(publ, vremya, sobytie=pd.NaT):
    """Дата, с которой исход известен: публикация (`izvestno_s`: К < d, либо К = d и время не позже 18:00 мск); мутация (а) — дата события (собрания), если она есть."""
    return DF.izvestno_s(publ, vremya)


def vhodit_v_nabor(utv: bool, istochnik: str) -> bool:
    """Рекомендация входит в набор независимо от исхода; мутация (в) — только утверждённые (дефект У-27: отбор по исходу)."""
    return True


def _s(t, rec, dps, izv, reestr, utv, raw_i, x) -> dict:
    return dict(ticker=t, record_date=pd.Timestamp(rec), dps=float(dps), raw_i=raw_i, rek_ok=True, rek_izv=pd.Timestamp(izv), rek_dps=float(dps), rek_reestr=pd.Timestamp(reestr), rek_utv=bool(utv), _x=x)


def vyplachennye(S: pd.DataFrame, F: pd.DataFrame, cal) -> list:
    """Строки выплаченных событий: [(S-строка, исход, дата публикации рекомендации)] — прежний набор (`rek_ok`, исход — по `raw_i`) и строки без события в рабочем наборе (исход — из группы `sobr_*` строки фактов; нет подтверждения — не подтверждён)."""
    out = [(r._asdict() | dict(_x=None), "утверждена" if r.rek_utv else "изменена", r.rek_publ) for r in S[S["rek_ok"]].itertuples(index=False)]
    for r in S[S["rek_podtv"] & ~S["v_nabore"]].itertuples(index=False):
        f = F[(F["ticker"] == r.ticker) & (F["record_date_svod"] == r.record_date) & (F["dps_svod"].round(9) == round(r.dps_svod, 9))]
        if f.empty or not f["rek_podtv"].iloc[0] == 1:
            continue
        f = f.iloc[0]
        if pd.isna(f["rek_dps"]) or pd.isna(f["rek_reestr"]) or pd.isna(f["rek_publ_data"]):
            continue
        dps = float(f["rek_dps"]) * DF.edinicy(r.ticker, r.record_date)
        sv = f["sobr_podtv"] == 1 and pd.notna(DF3.data_publikacii(f, "sobr", cal))
        publ = DF3.data_publikacii(f, "sobr", cal) if sv else pd.NaT
        x = data_ishoda(publ, f["sobr_publ_vremya"] if pd.notna(f["sobr_publ_data"]) else np.nan, f["sobr_data"]) if sv else FAR
        utv = bool(sv and D4.sovpalo4(f["rek_dps"], f["sobr_dps"], f["rek_reestr"], f["sobr_reestr"]))
        out.append((_s(r.ticker, f["rek_reestr"], dps, DF.izvestno_s(f["rek_publ_data"], f["rek_publ_vremya"]), f["rek_reestr"], utv, -1, x), "утверждена" if utv else "изменена", f["rek_publ_data"]))
    return out


def chleny_neutv(N: pd.DataFrame, zhestkij: bool) -> pd.DataFrame:
    """Строки `NEUTV_*` набора по полям: числовой размер, предложенная дата реестра, дата публикации и `rek_podtv = 1`; жёсткий набор — также `rek_podtv = 0` без пометки «условный» в примечании."""
    ok = N["rek_dps"].notna() & N["rek_reestr"].notna() & N["rek_publ_data"].notna()
    uslovnyj = N["primechanie"].fillna("").str.lower().str.contains(USLOVNYJ)
    return N[ok & ((N["rek_podtv"] == 1) | (zhestkij & ~uslovnyj))]


def konec_d1(raw: pd.DataFrame, Xb, cal, t: str, gap) -> pd.Timestamp:
    """Дата известности (по Дс или прежнему правилу) выплаченных событий набора той же бумаги с тем же днём гэпа — с неё этот день гэпа считает D1; нет таких — FAR."""
    m = [Xb[i] for i in raw.index[raw["ticker"] == t] if EV.gap_date(raw.loc[i, "record_date"], cal) == gap]
    return pd.Timestamp(min(m)) if m else FAR


def nabor(S: pd.DataFrame, F: pd.DataFrame, N: pd.DataFrame, raw: pd.DataFrame, Xb, cal, zhestkij: bool = False) -> pd.DataFrame:
    """События Др расширенного набора (`pravila_dr.STOLBCY_E` + `STOLBCY_X`): `R`, `X`, `gap`, `dps` (рекомендованный размер), `utv`, дата публикации рекомендации `rek_publ`, источник (`vyplachennoe`, `neutv`), исход словами, `osnovnoj` (входит в основной набор; жёсткий — плюс `False`).
    Строки — `DR.sobytiya_dr` по одной (даты исходов — расширенный массив `Xb`)."""
    vp = [(s, i, p) for s, i, p in vyplachennye(S, F, cal) if vhodit_v_nabor(bool(s["rek_utv"]), "vyplachennoe")]
    zanyato = {(s["ticker"], pd.Timestamp(p)) for s, _, p in vp}
    n, dob, rows = len(Xb), [], []
    for s, ishod, publ in vp:
        s = dict(s)
        x = s.pop("_x")
        if x is not None:
            s["raw_i"] = n + len(dob)
            dob.append(np.datetime64(pd.Timestamp(x)))
        rows.append((s, "vyplachennoe", ishod, publ, s["raw_i"], True))
    for r in chleny_neutv(N, zhestkij).itertuples(index=False):
        k = DF.edinicy(r.ticker, r.rek_reestr)
        if (r.ticker, pd.Timestamp(r.rek_publ_data)) in zanyato or not vhodit_v_nabor(False, "neutv"):
            continue
        x = data_ishoda(r.ishod_publ_data, r.ishod_publ_vremya, r.ishod_publ_data) if (r.ishod_podtv == 1 and pd.notna(r.ishod_publ_data)) else FAR
        x = min(pd.Timestamp(x), konec_d1(raw, Xb, cal, r.ticker, EV.gap_date(pd.Timestamp(r.rek_reestr), cal)))
        fin = (r.novyj_dps if pd.notna(r.novyj_dps) else r.rek_dps) * k
        s = _s(r.ticker, r.novyj_reestr if pd.notna(r.novyj_reestr) else r.rek_reestr, fin, DF.izvestno_s(r.rek_publ_data, r.rek_publ_vremya), r.rek_reestr, False, n + len(dob), x) | dict(rek_dps=float(r.rek_dps) * k)
        dob.append(np.datetime64(x))
        rows.append((s, "neutv", str(r.ishod) if pd.notna(r.ishod) else "исход не назван", r.rek_publ_data, s["raw_i"], bool(r.rek_podtv == 1)))
    Xe = np.concatenate([np.asarray(Xb, "datetime64[ns]"), np.array(dob, "datetime64[ns]")]) if dob else np.asarray(Xb, "datetime64[ns]")
    ev = []
    for s, ist, ishod, publ, i, osn in rows:
        e = DR.sobytiya_dr(pd.DataFrame([{k: v for k, v in s.items() if k != "_x"}], columns=[c for c in POLYA_S]), Xe, cal)
        if len(e):
            ev.append(e.assign(rek_publ=pd.Timestamp(publ), istochnik=ist, ishod=ishod, ishod_izv=pd.Timestamp(Xe[i]), osnovnoj=osn, rek_reestr=pd.Timestamp(s["rek_reestr"])))
    cols = [*DR.STOLBCY_E, *STOLBCY_X]
    return pd.concat(ev, ignore_index=True)[cols] if ev else pd.DataFrame(columns=cols)
