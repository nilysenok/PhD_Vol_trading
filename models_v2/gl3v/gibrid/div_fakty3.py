"""Z33, К20 (часть А): сведение трёх проходов фактов о дивидендах — `fakty/div_k16/` (первый), `fakty/div_k16_dop/` (второй), `fakty/div_k17/` (третий) — в одну таблицу событий.

Ключ события — (ticker, record_date_svod, dps_svod до 9 знаков). Внутри прохода группа `rek_*` и группа `sobr_*` берутся из подтверждённой строки (`div_fakty.podtv_stroka`; две подтверждённые строки одного прохода с разными полями — `ValueError`: остановиться и доложить).
Между проходами (правило К20): подтверждённая строка позднего прохода заменяет строку раннего в своей группе целиком; подтверждены обе и даты публикации различны — берётся строка с более поздней датой публикации (дата и её время), расхождение — в `info`; даты равны — заменяет поздний проход.
Неподтверждённая строка подтверждённую не заменяет. Исключение У-23: решение собрания TATN с реестром 2023-01-10 — `sobr_podtv = 0` во всех проходах до сведения (`rek_*` не меняется).
Сведённая таблица (по столбцам `div_fakty.chitat`, одна строка на событие) идёт в `div_fakty.svesti` без изменений: на фактах одного первого прохода результат побитно равен `div_fakty.zagruzit`.
Мутации — функции-крючки: `vybrat` ((а) — при двух подтверждённых датах берётся ранняя), `isklyuchit_u23` ((б) — исключение не применено).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import div_fakty as DF, puti

FAKTY = puti.REPO / "docs/plany/gibrid/fakty"
PAPKI = (FAKTY / "div_k16", FAKTY / "div_k16_dop", FAKTY / "div_k17")
U23 = ("TATN", pd.Timestamp("2023-01-10"))
GRUPPY = (("rek", DF.POLYA_REK), ("sobr", DF.POLYA_SOBR))
KLYUCH = ["ticker", "record_date_svod", "_dps"]


def isklyuchit_u23(F: pd.DataFrame) -> pd.DataFrame:
    """У-23: решение собрания TATN с реестром 2023-01-10 не подтверждено (`sobr_podtv = 0`) в любом проходе и пакете (мутация (б) — таблица без изменений)."""
    m = (F["ticker"] == U23[0]) & (F["record_date_svod"] == U23[1])
    return F.assign(sobr_podtv=np.where(m, 0, F["sobr_podtv"]))


def vybrat(staraya, novaya, data_staroj, data_novoj):
    """Из двух подтверждённых строк группы: даты публикации различны — строка с более поздней датой, иначе строка позднего прохода (мутация (а) — при различных датах берётся ранняя)."""
    if pd.notna(data_staroj) and pd.notna(data_novoj) and data_staroj != data_novoj:
        return novaya if data_novoj > data_staroj else staraya
    return novaya


def data_publikacii(r, pref: str, cal=None):
    """Дата публикации группы: `{pref}_publ_data`; у решения собрания пустая — первая сессия после `sobr_data` (при `cal`), иначе сама `sobr_data`."""
    d = r[f"{pref}_publ_data"]
    if pd.isna(d) and pref == "sobr" and pd.notna(r["sobr_data"]):
        return DF.posle_sessii(r["sobr_data"], cal) if cal is not None else r["sobr_data"]
    return d


def rasxozhdenie(staraya, novaya, polya) -> str:
    """Поля подтверждённых строк двух проходов, которые различаются (`поле: было | стало`); пусто — нет различий."""
    out = []
    for c in polya:
        a, b = staraya[c], novaya[c]
        if not (pd.isna(a) and pd.isna(b)) and not (pd.notna(a) and pd.notna(b) and a == b):
            out.append(f"{c}: {a} | {b}")
    return "; ".join(out)


def _podg(F: pd.DataFrame) -> pd.DataFrame:
    return F.assign(_dps=F["dps_svod"].astype(float).round(9))


def gruppa(chasti: list, pref: str, polya: list, kl, cal) -> tuple:
    """Группа события по проходам `chasti` [(номер прохода, строки события)]: (строка группы или None, проход-источник, подтверждена в проходах, расхождение словами)."""
    kand = [(p, DF.podtv_stroka(g, pref, polya, kl)) for p, g in chasti]
    kand = [(p, r) for p, r in kand if r is not None]
    if not kand:
        return None, 0, [], ""
    cur, rash = kand[0], []
    for p, r in kand[1:]:
        da, db = data_publikacii(cur[1], pref, cal), data_publikacii(r, pref, cal)
        x = vybrat(cur[1], r, da, db)
        pole = rasxozhdenie(cur[1], r, polya)
        if pole:
            rash.append(f"проходы {cur[0]} и {p}: {pole} → взят проход {p if x is r else cur[0]}")
        cur = (p, r) if x is r else cur
    return cur[1], cur[0], [p for p, _ in kand], "; ".join(rash)


def stroka_sobytiya(chasti: list, cal) -> tuple:
    """Одна строка сведённой таблицы события и строка `info` (проходы, источники групп, расхождения)."""
    allg = pd.concat([g for _, g in chasti], ignore_index=True)
    t, rec, d9 = allg["ticker"].iloc[0], allg["record_date_svod"].iloc[0], allg["_dps"].iloc[0]
    r = allg.iloc[0].to_dict() | dict(paket=",".join(sorted(allg["paket"].unique())))
    inf = dict(ticker=t, record_date=rec, dps9=d9, prohody=",".join(str(p) for p, _ in chasti))
    for pref, polya in GRUPPY:
        row, p, vse, rash = gruppa(chasti, pref, polya, (t, rec, d9), cal)
        if row is not None:
            r |= {c: row[c] for c in (*polya, f"{pref}_ist1", f"{pref}_ist2")} | {f"{pref}_podtv": 1}
        else:
            last = chasti[-1][1].iloc[-1]
            r |= {c: last[c] for c in polya} | {f"{pref}_ist1": allg[f"{pref}_ist1"].dropna().iloc[0] if allg[f"{pref}_ist1"].notna().any() else np.nan, f"{pref}_podtv": 0}
        inf |= {f"{pref}_prohod": p, f"{pref}_podtv_prohody": ",".join(map(str, vse)), f"rashozhdenie_{pref}": rash}
    return r, inf


def svesti_prohody(Fs: list, cal=None) -> tuple:
    """Сведённая таблица фактов и `info` (одна строка на событие, порядок первого появления): `Fs` — таблицы проходов (`div_fakty.chitat`) по порядку; `u23` — событие исключено по У-23 (было подтверждено хоть в одном проходе)."""
    Fs0 = [_podg(F) for F in Fs]
    Fs1 = [isklyuchit_u23(F) for F in Fs0]
    ks = pd.concat([F[KLYUCH] for F in Fs1], ignore_index=True).drop_duplicates() if Fs1 else pd.DataFrame(columns=KLYUCH)
    rows, info = [], []
    for t, rec, d9 in ks.itertuples(index=False):
        chasti = [(p, F[(F["ticker"] == t) & (F["record_date_svod"] == rec) & (F["_dps"] == d9)]) for p, F in enumerate(Fs1, 1)]
        r, inf = stroka_sobytiya([(p, g) for p, g in chasti if len(g)], cal)
        rows.append(r)
        inf["u23"] = bool((t, rec) == U23 and any(((F["ticker"] == t) & (F["record_date_svod"] == rec) & (F["_dps"] == d9) & (F["sobr_podtv"] == 1)).any() for F in Fs0))  # было подтверждено до исключения
        info.append(inf)
    F = pd.DataFrame(rows, columns=[*DF.KOLONKI, "paket"]) if rows else pd.DataFrame(columns=[*DF.KOLONKI, "paket"])
    for c in DF.DATY:
        F[c] = pd.to_datetime(F[c])
    for c in ("dps_svod", "rek_dps", "sobr_dps"):
        F[c] = F[c].astype(float)
    F = F.assign(rek_podtv=F["rek_podtv"].fillna(0).astype(int), sobr_podtv=F["sobr_podtv"].fillna(0).astype(int))
    return F, pd.DataFrame(info, columns=["ticker", "record_date", "dps9", "prohody", "rek_prohod", "rek_podtv_prohody", "rashozhdenie_rek", "sobr_prohod", "sobr_podtv_prohody", "rashozhdenie_sobr", "u23"])


def zagruzit3(raw: pd.DataFrame, cal, papki=PAPKI) -> pd.DataFrame:
    """События трёх проходов, сведённые с рабочим набором: столбцы `div_fakty.STOLBCY` и `info` (`prohody`, `rek_prohod`, `sobr_prohod`, расхождения, `u23`). Пустой список папок — пустой набор."""
    F, info = svesti_prohody([DF.chitat(p) for p in papki], cal)
    S = DF.svesti(F, raw, cal)
    if S.empty:
        return S.assign(**{c: pd.Series(dtype=object) for c in info.columns if c not in S.columns and c != "dps9"}).astype({"u23": bool})
    ks = S.assign(dps9=S["dps_svod"].astype(float).round(9))
    out = ks.merge(info, on=["ticker", "record_date", "dps9"], how="left").drop(columns="dps9")
    return out.assign(u23=out["u23"].fillna(False).astype(bool))
