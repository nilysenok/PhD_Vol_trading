"""Пакет Z47: цепочки круга 19 (ступень «второй проход», шесть проходов фактов) — Г19д (Г7д с Дс на фактах шести проходов), Г19р = Г19д + Др на расширенном наборе рекомендаций (кандидат Р, честный набор),
С19р = цепочка С на Г19д со слагаемым Др до Лп (кандидат С + Р) — сборка для вклада слоёв и параметров слоёв.

Вся логика — вызовы: контекст и факты `krug19_ab.kontekst19("vtoroj")`; расширенный набор — `pravila_dr2.nabor`; Дс — `pravila_ds.zamenit_ds`; слагаемое Др — `pravila_dr.slagaemoe`; ядро — `paket_g7p.cepochka`; слои С — `paket_s`;
вклад рекомендации в строку — `krug19_ab_tabl.aktivnost`, `krug18_a_tabl.vklad_strok`. Сборку слоёв и смеси «помеченные строки / пересчёт оценок» — `paket_k18` (не зависят от контекста фактов). Правок общего кода и кода кругов нет.
Соглашения пакета (не правила круга; записаны в OTCHET_PAKET) — как в Z38 (`paket_k18`): c слагаемого Др — слой ДК h5 базовой цепочки Г19д того же среза на всех горизонтах и во всех вариантах «без слоя основы»;
«без Дс» — та же цепочка на датах известности прежнего правила (Г7д), слагаемое Др на расширенном наборе по прежним датам и c Г7д h5; «без Др» — Г19р без слагаемого (= Г19д), С19р без слагаемого (= С19д, Лп переоценивается).
Части слоя Др по видам рекомендаций (`gruppy`): вклад строки (Δпотери / (17·n бумаги), только строки со слагаемым > 0) делится поровну между рекомендациями, действующими в строке; вклад группы — сумма вкладов её рекомендаций;
сумма вкладов групп = вклад «помеченных строк» слоя Др (точно).
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd

from . import div_dop as DD, krug18_a_tabl as T18, krug19_ab as K19, krug19_ab_tabl as T19, metr, paket_g7d as PGD, paket_g7p as P7, paket_k18 as PK18, paket_s as PS_, pravila_dr as DR, pravila_dr2 as DR2, pravila_ds as DS

CEPOCHKI = ("G19d", "G19r", "S19r")
STUPEN = "vtoroj"
SLOI = {"G19d": (*P7.SLOI, "Дс"), "G19r": (*P7.SLOI, "Дс", "Др"), "S19r": (*PS_.SLOI, "Дс", "Др")}
EPS = T18.EPS
GRUPPY = ("утверждённые", "неутверждённые, перенесённые и изменённые (все)", "отклонённые", "перенесённые", "изменённые", "отозванные", "исход не назван")
VIDY_ISHODA = {"otkloneno": "отклонённые", "pereneseno": "перенесённые", "utverzhdeno_inache": "изменённые", "izmeneno": "изменённые", "изменена": "изменённые", "otozvano": "отозванные"}


@lru_cache(maxsize=1)
def kontekst() -> dict:
    """Набор, календарь, закрытия, события шести проходов `S`, сведённые факты `F` и случаи `N` ступени «второй проход» — один раз на процесс."""
    return K19.kontekst19(STUPEN, False)["k5"]


@lru_cache(maxsize=2)
def nabor_dr(staroe: bool = False) -> pd.DataFrame:
    """События Др расширенного набора (`pravila_dr2.nabor`, как `krug19_ab.nabory`): исходы по датам известности Дс (`staroe` = False) либо по прежнему правилу (вариант «без Дс»; даты `div_dop.izvestnost`)."""
    k = kontekst()
    X = (DD.izvestnost(k["raw"]) if staroe else DS.izvestnost_ds(k["raw"], k["S"]))["announce_pit"].to_numpy()
    return DR2.nabor(k["S"], k["F"], k["N"], k["raw"], X, k["cal"])


def lenta(h: int, per: str) -> tuple:
    """Лента периода с датами известности Дс (`div_s_*`, шесть проходов) и прежнего правила Г7д (`div_o_*`); пул — как у Г7д."""
    df, cols = PGD.dannye(h, per)
    k = kontekst()
    d = DS.zamenit_ds(df, k["raw"], k["cal"], k["close"], k["S"])
    return d.assign(div_o_gap_tp=df["div_s_gap_tp"].to_numpy(), div_o_g2=df["div_s_g2"].to_numpy()), cols


@lru_cache(maxsize=None)
def ctab_h5(per: str, ds: bool = True) -> pd.Series:
    """c слоя ДК h5 базовой цепочки периода по месяцам: на датах Дс (Г19д) или прежнего правила (Г7д). Считается на полном пуле — вызывать вне `bez_bazy`."""
    df, cols = lenta(5, per)
    if not ds:
        df = df.assign(div_s_gap_tp=df["div_o_gap_tp"], div_s_g2=df["div_o_g2"])
    return DR.c_po_mesyacam(df["date"], P7.cepochka(df, cols)[3]["dk_c"])


def dannye(h: int, per: str) -> tuple:
    """(лента, пул); столбцы `dr_c` (c слоя ДК h5 Г19д на месяц строки) и `dr_c_o` (то же у Г7д — Др по прежним датам). Считаются до возможного сужения пула (`paket_vklad.bez_bazy`)."""
    df, cols = lenta(h, per)
    return df.assign(dr_c=DR.c_stroki(df["date"], ctab_h5(per, True)), dr_c_o=DR.c_stroki(df["date"], ctab_h5(per, False))), cols


def sloj_dr(df: pd.DataFrame, c_row, staroe: bool = False) -> dict:
    """Слагаемое Др на расширенном наборе на строках df (`pravila_dr.slagaemoe`): решение собрания известно по Дс (`staroe` = False) или по прежнему правилу; `c_row` — c по строкам."""
    return DR.slagaemoe(df, nabor_dr(staroe), kontekst()["close"], c_row)


def cepochka(df: pd.DataFrame, cols, h: int, imya: str) -> tuple:
    """Цепочка `imya` на строках df: (прогноз, результат `DV.pravila`, контекст слоёв, составляющие; для Г19р и С19р — `dr_term`, `dr_g2`, `dr_phat`, `dr_n_ev`; для Г19р — `dr_f0` — прогноз без слагаемого)."""
    t = None if imya == "G19d" else sloj_dr(df, df["dr_c"])
    if imya == "S19r":
        f, r, c, ek = PS_.cepochka(df, cols, h, t["term"])
    else:
        f, r, c, ek = P7.cepochka(df, cols)
        ek = ek | dict(dr_f0=f)
        f = f if t is None else f + t["term"]
    return f, r, c, (ek if t is None else ek | {f"dr_{n}": t[n] for n in ("term", "g2", "phat", "n_ev")})


def bez_ds(df: pd.DataFrame, cols, h: int, imya: str) -> tuple:
    """Цепочка `imya` на датах известности прежнего правила (без Дс): (прогноз, слагаемое Др по прежним датам или None)."""
    d = df.assign(div_s_gap_tp=df["div_o_gap_tp"], div_s_g2=df["div_o_g2"])
    t = None if imya == "G19d" else sloj_dr(d, d["dr_c_o"], True)["term"]
    if imya == "S19r":
        return PS_.cepochka(d, cols, h, t)[0], t
    return P7.cepochka(d, cols)[0] + (0.0 if t is None else t), t


def sloi(df: pd.DataFrame, cols, f, r: dict, c: dict, ek: dict, h: int, imya: str) -> dict:
    """Цепочка `imya` без одного слоя: имя слоя (`SLOI`) → прогноз; Дс и Др — ещё и две смеси (`paket_k18.chasti`: помеченные строки, пересчёт оценок)."""
    term = None if imya == "G19d" else np.asarray(ek["dr_term"], float)
    if imya == "S19r":
        out = PS_.varianty_sloev(df, cols, f, r, c, ek, h, term)
    else:
        out = {k: v if term is None else v + term for k, v in P7.varianty_sloev(df, cols, r, c, ek).items()}
    f_o, t_o = bez_ds(df, cols, h, imya)
    mk = T18.ds_maska(df).to_numpy() | (False if term is None else np.abs(term - t_o) > EPS)
    out |= {"Дс": f_o} | PK18.chasti("Дс", f, f_o, mk)
    if term is not None:
        f_d = PS_.cepochka(df, cols, h)[0] if imya == "S19r" else ek["dr_f0"]
        out |= {"Др": f_d} | PK18.chasti("Др", f, f_d, term > 0)
    return out


def gruppa(utv: bool, ishod: str) -> str:
    """Вид рекомендации: утверждена без изменения, либо по исходу (`ishod` набора: отклонена, перенесена, утверждена иначе / изменена, отозвана); прочее — «исход не назван»."""
    return "утверждённые" if utv else VIDY_ISHODA.get(ishod, "исход не назван")


def sreza_perioda(P: pd.DataFrame, per: str) -> dict:
    """Срезы периода, как `paket_vklad.m17s`: srez → (маска строк среза, окно годов даты прогноза). full — full и full_bez2022; T2019 — т2019; Y2026 — 2017 – 03.02.2026 и 05.01–03.02.2026."""
    vse = np.ones(len(P), bool)
    if per == "Y2026":
        return {"full2026": (vse, (2017, 2026)), "2026_yan_fev": (vse, (2026, 2026))}
    if per == "T2019":
        return {"T2019": (vse, (2019, 2019))}
    return {"full": (vse, (2017, 2025)), "full_bez2022": (P["date"].dt.year.to_numpy() != 2022, (2017, 2025))}


def vklady_grupp(Q: pd.DataFrame, e: pd.DataFrame, term, god: tuple) -> dict:
    """Вклад в М17 по видам рекомендаций на строках среза Q (столбцы `f_base`, `f_chain`, ticker, date, tp, rv; индекс 0…n−1): {вид: Σ вкладов рекомендаций}. Вклад строки (`vklad_strok`) берётся только на строках со слагаемым > 0
    и делится поровну между рекомендациями, действующими в строке (`krug19_ab_tabl.aktivnost`); минус — выигрыш."""
    masks = [mk & (np.asarray(term) > 0) for mk in T19.aktivnost(Q, e)]
    _, v = T18.vklad_strok(Q, "base", "chain", god)
    vf = v.reindex(Q.index, fill_value=0.0).to_numpy()
    cnt = np.maximum(sum(mk.astype(int) for mk in masks), 1) if masks else None
    out = {g: 0.0 for g in GRUPPY}
    for mk, u, ish in zip(masks, e["utv"], e["ishod"]):
        x = float((vf[mk] / cnt[mk]).sum()) if mk.any() else 0.0
        out[gruppa(bool(u), str(ish))] += x
    out["неутверждённые, перенесённые и изменённые (все)"] = sum(x for g, x in out.items() if g not in ("утверждённые", GRUPPY[1]))
    return out


def gruppy(df: pd.DataFrame, f, f_d, term, per: str) -> dict:
    """Части слоя Др по видам рекомендаций для `VKLAD_KOMPONENT`: «Др: <вид>» → {срез: М17 без вклада вида} = М17 цепочки − вклад вида (приращение = −вклад; плюс — вид помогает). Виды без рекомендаций в наборе не выводятся
    (кроме трёх основных: утверждённые, «все неутверждённые, перенесённые, изменённые» и отклонённые / перенесённые / изменённые)."""
    e = nabor_dr(False)
    P = df[["ticker", "date", "tp", "rv"]].reset_index(drop=True).assign(f_base=np.asarray(f_d, float), f_chain=np.asarray(f, float))
    t = np.asarray(term, float)
    nalichie = {gruppa(bool(u), str(i)) for u, i in zip(e["utv"], e["ishod"])}
    out = {f"Др: {g}": {} for g in GRUPPY if g in nalichie or g in GRUPPY[:5]}
    for srez, (sel, god) in sreza_perioda(P, per).items():
        Q = P[sel].reset_index(drop=True)
        v = vklady_grupp(Q, e, t[sel], god)
        m = metr.m17(Q, "f_chain", god)
        for g in GRUPPY:
            if f"Др: {g}" in out:
                out[f"Др: {g}"][srez] = m - v[g]
    return out


def dr_parametry(df: pd.DataFrame, ek: dict) -> pd.DataFrame:
    """Параметры слоя Др по месяцам (klyuch, imya, komponenta, znachenie, n): p̂, число утверждённых a и число известных исходов n на первую торговую дату месяца (расширенный набор), число рекомендаций, известных к дате; c слоя ДК h5;
    среднее слагаемое p̂·c·g² по строкам, где оно > 0 (n — их число)."""
    e = nabor_dr(False)
    mes = pd.DatetimeIndex(df["date"]).strftime("%Y-%m")
    perv = df.groupby(mes)["date"].min()
    d = perv.to_numpy("datetime64[ns]")
    p, n, a = DR.phat(e, d)
    izv = [(e["R"].to_numpy("datetime64[ns]") <= x).sum() for x in d]
    rows = []
    for kl, pp, nn, aa, ii in zip(perv.index, p, n, a, izv):
        rows += [dict(klyuch=kl, imya="Др: p̂", komponenta="p̂ = (a + 1)/(n + 2) на первую торговую дату месяца (n — исходов известно)", znachenie=float(pp), n=int(nn)),
                 dict(klyuch=kl, imya="Др: p̂", komponenta="a — утверждённых без изменения среди n известных исходов на первую дату месяца", znachenie=float(aa), n=int(nn)),
                 dict(klyuch=kl, imya="Др: p̂", komponenta="число рекомендаций набора, известных к первой дате месяца (с исходом и без)", znachenie=float(ii), n=int(nn))]
    c = df.groupby(mes)["dr_c"].agg(["first", "nunique", "size"])
    if (c["nunique"] > 1).any():
        raise ValueError("c слоя Др меняется внутри месяца")
    rows += [dict(klyuch=kl, imya="Др: коэффициент c", komponenta="c слоя ДК h5 базовой цепочки того же среза (множитель слагаемого Др)", znachenie=float(x["first"]), n=int(x["size"])) for kl, x in c.iterrows()]
    t = np.asarray(ek["dr_term"], float)
    g = pd.Series(t[t > 0]).groupby(np.asarray(mes)[t > 0]).agg(["mean", "size"])
    rows += [dict(klyuch=kl, imya="Др: слагаемое", komponenta="среднее слагаемое p̂·c·g² по строкам месяца, где оно > 0", znachenie=float(x["mean"]), n=int(x["size"])) for kl, x in g.iterrows()]
    return pd.DataFrame(rows)


def mnozhiteli(df: pd.DataFrame, c: dict, r: dict, ek: dict, h: int, imya: str) -> pd.DataFrame:
    """Параметры слоёв по месяцам: слои основы Г7д (`paket_g7p.mnozhiteli`; для С19р — ещё множитель Лп и γ Рс, `paket_s.mnozhiteli`) и для Г19р и С19р — p̂ (a, n), c и слагаемое слоя Др."""
    a = PS_.mnozhiteli(df, c, r, ek, h) if imya == "S19r" else P7.mnozhiteli(df, c, r, ek)
    return a if imya == "G19d" else pd.concat([a, dr_parametry(df, ek)], ignore_index=True)


def zapis(imya: str) -> dict:
    """Запись цепочки для `paket_vklad.CEPOCHKI`; `gruppy` — части слоя Др по видам рекомендаций (Г19р, С19р)."""
    z = dict(periody=PGD.PERIODY, dannye=dannye, cepochka=lambda df, cols, h: cepochka(df, cols, h, imya), sloi=lambda df, cols, f, r, c, ek, h: sloi(df, cols, f, r, c, ek, h, imya),
             mnozh=lambda df, c, r, ek, h: mnozhiteli(df, c, r, ek, h, imya))
    z |= dict(gruppy=lambda df, f, sl, ek, per: gruppy(df, f, sl["Др"], ek["dr_term"], per)) if imya != "G19d" else {}
    return z | (dict(ne_vhodit=PS_.ne_vhodit) if imya == "S19r" else {})
