"""Пакет Z50: цепочки круга 21 — Г21 (Г19д с Ог-ш: огибающая короткого горизонта только при общерыночном хвосте), Г21р = Г21 + Др расширенного набора (кандидат Р), С21р = цепочка С на Г21 со слагаемым Др до Лп
(кандидат С + Р) — сборка для вклада слоёв и параметров слоёв.

Вся логика — вызовы: контекст, факты и лента Дс — `paket_k19` (ступень «второй проход», как у круга 21: `krug21.kontekst21` = `krug19_ab.kontekst19("vtoroj")`); Ог — `pravila_og.sloj_og`, условие широты — `pravila_shir.primenit_og`
(Э и Э⁰ перед ДК и В4, как `krug21.cepochki_sostava`); ядро и слои С — `paket_s.sloi_s` (Рс → ядро → слагаемое Др → Лп); слагаемое Др — `paket_k19.sloj_dr`; смеси «помеченные строки / пересчёт оценок» — `paket_k18.chasti`.
Правок общего кода и кода кругов нет. Соглашения пакета (не правила круга; записаны в OTCHET_PAKET), в дополнение к `paket_k19`:
- Ог-ш в вариантах «без слоя основы» переоценивается на новом входе (Э, Э⁰ варианта; как Рс в цепочке С); слагаемое Др остаётся прежним, c — слой ДК h5 цепочки Г21 того же среза на всех горизонтах;
- «без Ог-ш» — та же цепочка без слоя: Г21 → Г19д, Г21р → Г19р (c слагаемого — слой ДК h5 Г19д), С21р → С19р (побитно равны рядам круга 19); части: «помеченные строки» — строки с поправкой Ог-ш > 0 либо с другим слагаемым Др;
- «без Дс» — цепочка на датах известности прежнего правила (Г7д): Ог-ш переоценён, слагаемое Др по прежним датам, c — слой ДК h5 цепочки «Г7д + Ог-ш»; «без Др» — Г21 (Г21р), С21 без слагаемого (С21р; Лп переоценивается).
Таблица `VKLAD_OG_SH` (`po_godam_og`): слой Ог-ш по годам даты прогноза — число дат ленты, дат с широтой ≥ 0,5, строк срабатывания (слоя и исходного Ог) и М17 цепочки с слоем и без него; определения — как `SHIROTA.csv` круга 21.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd

from . import krug18_a_tabl as T18, krug5_g5 as G5, krug6_g6 as G6, krug7_g7 as G, metr, paket_k18 as PK18, paket_k19 as PK19, paket_g7p as P7, paket_s as PS_, pravila_dr as DR, pravila_dv as DV, pravila_kr as KR, pravila_og as OG, pravila_rs as PS, pravila_shir as SH

CEPOCHKI = ("G21", "G21r", "S21r")
SLOI = {"G21": (*P7.SLOI, "Дс", "Ог-ш"), "G21r": (*P7.SLOI, "Дс", "Ог-ш", "Др"), "S21r": (*PS_.SLOI, "Дс", "Ог-ш", "Др")}
EPS = T18.EPS
GODY = {"full": tuple(range(2017, 2026)), "T2019": (2019,), "Y2026": (2026,)}
OKNO = {"full": (2017, 2025), "T2019": (2019, 2019), "Y2026": (2026, 2026)}


def ansambl(d: pd.DataFrame, cols) -> tuple:
    """Вход цепочки на строках d (как `paket_g7p.cepochka`): (результат `DV.pravila` — ансамбль Э, Э⁰ и веса, контекст слоёв)."""
    c = G6.kontekst(d)
    return DV.pravila(G5.dd_df(d, cols), d, cols, bool((c["gap"] == 1).any())), c


def og_sh(d: pd.DataFrame, cols, h: int, c: dict, E, E0) -> tuple:
    """Ог-ш на входе (Э, Э⁰) строк d горизонта h: (Э, Э⁰ после слоя, составляющие `og_dln` — поправка слоя, `og_shirina` — широта даты строки, `og_dln_ish` — поправка исходного Ог). На h1 слой пуст (нет столбцов S)."""
    E, E0, lnS = np.asarray(E, float), np.asarray(E0, float), KR.ln_s(d, cols, h)
    if lnS is None:
        return E, E0, dict(og_dln=np.zeros(len(E)), og_shirina=np.zeros(len(E)), og_dln_ish=np.zeros(len(E)))
    tid, date, tp, rv = c["a"]
    base = OG.sloj_og(date, tp, rv, tid, E, E0, lnS)
    L = SH.primenit_og(base, date, tp, tid, E, E0, ("sh",))
    return L["E"], L["E0"], dict(og_dln=L["dln"], og_shirina=L["shirina"], og_dln_ish=base["dln"])


def sostav(imya: str, h: int) -> tuple:
    """Слои цепочки С горизонта h (для Г21 и Г21р — пусто)."""
    return PS_.SOSTAV[h] if imya == "S21r" else ()


def _s2(d: pd.DataFrame, so: tuple):
    return PS.s2_ryada(d) if so else None


@lru_cache(maxsize=None)
def ctab_h5(per: str, ds: bool = True) -> pd.Series:
    """c слоя ДК h5 цепочки «Г21» периода по месяцам: на датах Дс (Г21) или прежнего правила («Г7д + Ог-ш»). Считается на полном пуле — вызывать вне `bez_bazy`."""
    df, cols = PK19.lenta(5, per)
    if not ds:
        df = df.assign(div_s_gap_tp=df["div_o_gap_tp"], div_s_g2=df["div_o_g2"])
    r, c = ansambl(df, cols)
    E, E0, _ = og_sh(df, cols, 5, c, r["Eplus"], r["Eplus0"])
    return DR.c_po_mesyacam(df["date"], G.cepochka7(E, E0, c, 1, 1)[1]["dk_c"])


def dannye(h: int, per: str) -> tuple:
    """(лента, пул): столбцы `dr_c` (c слоя ДК h5 Г21 на месяц строки), `dr_c_o` (то же у «Г7д + Ог-ш» — Др по прежним датам), `dr_c19` (c слоя ДК h5 Г19д — вариант «без Ог-ш»). До возможного сужения пула."""
    df, cols = PK19.dannye(h, per)
    df = df.rename(columns={"dr_c": "dr_c19"}).drop(columns="dr_c_o")
    return df.assign(dr_c=DR.c_stroki(df["date"], ctab_h5(per, True)), dr_c_o=DR.c_stroki(df["date"], ctab_h5(per, False))), cols


def cepochka(df: pd.DataFrame, cols, h: int, imya: str) -> tuple:
    """Цепочка `imya` на строках df: (прогноз, результат `DV.pravila`, контекст слоёв, составляющие: `og_*` (Ог-ш), `E_og`, `E0_og` — вход ядра; для Г21р и С21р — `dr_term`, `dr_g2`, `dr_phat`, `dr_n_ev`)."""
    r, c = ansambl(df, cols)
    E, E0, og = og_sh(df, cols, h, c, r["Eplus"], r["Eplus0"])
    t = None if imya == "G21" else PK19.sloj_dr(df, df["dr_c"])
    so = sostav(imya, h)
    f, ex = PS_.sloi_s(E, E0, c, _s2(df, so), so, term=None if t is None else t["term"])
    ek = ex | og | dict(E_og=E, E0_og=E0)
    return f, r, c, (ek if t is None else ek | {f"dr_{n}": t[n] for n in ("term", "g2", "phat", "n_ev")})


def bez_ds(df: pd.DataFrame, cols, h: int, imya: str) -> tuple:
    """Цепочка `imya` на датах известности прежнего правила (без Дс): (прогноз, слагаемое Др по прежним датам или None); Ог-ш переоценён на новом входе."""
    d = df.assign(div_s_gap_tp=df["div_o_gap_tp"], div_s_g2=df["div_o_g2"])
    r, c = ansambl(d, cols)
    E, E0, _ = og_sh(d, cols, h, c, r["Eplus"], r["Eplus0"])
    t = None if imya == "G21" else PK19.sloj_dr(d, d["dr_c_o"], True)["term"]
    so = sostav(imya, h)
    return PS_.sloi_s(E, E0, c, _s2(d, so), so, term=t)[0], t


def bez_og(df: pd.DataFrame, r: dict, c: dict, h: int, imya: str) -> tuple:
    """Цепочка `imya` без Ог-ш (= Г19д, Г19р, С19р): ядро на входе ансамбля `r`; слагаемое Др — c слоя ДК h5 Г19д (`dr_c19`). Возвращает (прогноз, слагаемое или None)."""
    t = None if imya == "G21" else PK19.sloj_dr(df, df["dr_c19"])["term"]
    so = sostav(imya, h)
    return PS_.sloi_s(r["Eplus"], r["Eplus0"], c, _s2(df, so), so, term=t)[0], t


def sloi(df: pd.DataFrame, cols, f, r: dict, c: dict, ek: dict, h: int, imya: str) -> dict:
    """Цепочка `imya` без одного слоя: имя слоя → прогноз. Слои основы (`paket_g7p.SLOI`; для С21р ещё Лп и Рс) — Ог-ш на новом входе варианта, слагаемое Др прежнее; Дс, Ог-ш, Др — ещё и две смеси (`paket_k18.chasti`)."""
    so, term = sostav(imya, h), None if imya == "G21" else np.asarray(ek["dr_term"], float)
    E, E0, s2 = ek["E_og"], ek["E0_og"], _s2(df, sostav(imya, h))

    def run(E_, E0_, c_, s2_, so_=so, yadro=PS_.yadro_osnova):
        return PS_.sloi_s(E_, E0_, c_, s2_, so_, yadro, term)[0]

    out = {k: run(E, E0, c, s2, so, y) for k, y in PS_.yadra().items()}
    Ea, E0a, _ = og_sh(df, cols, h, c, P7._a2(G5.dd_df(df, cols), cols), P7._a2(df, cols))
    out["Э+ → A2"] = run(Ea, E0a, c, s2)
    d0 = df.assign(div_s_gap_tp=0.0, div_s_g2=0.0)
    r0, c0 = DV.pravila(d0, d0, cols, False), G6.kontekst(d0)
    E0d, E00d, _ = og_sh(d0, cols, h, c0, r0["Eplus"], r0["Eplus0"])
    out["Д"] = run(E0d, E00d, c0, _s2(d0, so))
    if imya == "S21r":
        out |= {sl: run(E, E0, c, s2, tuple(x for x in so if x != k)) for sl, k in (("Лп", "Lp"), ("Рс", "Rs"))}
    f_o, t_o = bez_ds(df, cols, h, imya)
    f_g, t_g = bez_og(df, r, c, h, imya)
    dif = lambda t, t0: np.zeros(len(df), bool) if t is None else np.abs(term - t0) > EPS  # noqa: E731
    out |= {"Дс": f_o} | PK18.chasti("Дс", f, f_o, T18.ds_maska(df).to_numpy() | dif(term, t_o))
    out |= {"Ог-ш": f_g} | PK18.chasti("Ог-ш", f, f_g, (np.asarray(ek["og_dln"]) > 0) | dif(term, t_g))
    if term is not None:
        f_d = PS_.sloi_s(E, E0, c, s2, so)[0]
        out |= {"Др": f_d} | PK18.chasti("Др", f, f_d, term > 0)
    return {k: out[k] for k in SLOI[imya]} | {k: v for k, v in out.items() if ":" in k}


def _daty(x) -> str:
    return " ".join(pd.to_datetime(pd.Series(sorted(x))).dt.strftime("%Y-%m-%d"))


def po_godam_og(df: pd.DataFrame, f, sl: dict, ek: dict, h: int, per: str) -> pd.DataFrame:
    """VKLAD_OG_SH (строки периода `per` горизонта h): слой Ог-ш по годам даты прогноза (0 — окно периода): дат ленты, дат с широтой ≥ 0,5 (`pravila_shir.POROG`), строк, строк срабатывания слоя и исходного Ог, М17 цепочки с слоем и без него,
    приращение (без слоя − с слоем; плюс — слой помогает); для 2019 и 2022 годов — перечни дат с широтой ≥ 0,5 и дат срабатывания. Определения — как `SHIROTA.csv` круга 21; на h1 слой пуст (нули)."""
    P = df[["ticker", "date", "tp", "rv"]].reset_index(drop=True).assign(f_c=np.asarray(f, float), f_b=np.asarray(sl["Ог-ш"], float))
    sh, dln, ish = (np.asarray(ek[k], float) for k in ("og_shirina", "og_dln", "og_dln_ish"))
    god, rows = P["date"].dt.year.to_numpy(), []
    for y in (0, *GODY[per]):
        k = (god >= OKNO[per][0]) & (god <= OKNO[per][1]) if y == 0 else god == y
        dsh = pd.Series(sh[k]).groupby(P.loc[k, "date"].to_numpy()).max()
        m = [metr.m17(P, c, OKNO[per] if y == 0 else (y, y)) for c in ("f_c", "f_b")]
        rows.append(dict(period=per, h=h, god=y, n_dat=len(dsh), n_dat_shirota=int((dsh >= SH.POROG).sum()), n_strok=int(k.sum()), n_srab=int((dln[k] > 0).sum()), n_srab_ishodnyj=int((ish[k] > 0).sum()), m17_cepochki=m[0], m17_bez_og=m[1], prirashchenie=m[1] - m[0],
                         daty_shirota=_daty(dsh.index[dsh >= SH.POROG]) if y in (2019, 2022) else "", daty_srab=_daty(P.loc[k & (dln > 0), "date"].unique()) if y in (2019, 2022) else ""))
    return pd.DataFrame(rows)


def mnozhiteli(df: pd.DataFrame, c: dict, r: dict, ek: dict, h: int, imya: str) -> pd.DataFrame:
    """Параметры слоёв по месяцам: слои основы Г7д (`paket_s.mnozhiteli`: ДК на входе после Ог-ш; для С21р ещё множитель Лп и γ Рс) и для Г21р и С21р — p̂ (a, n), c и слагаемое слоя Др (`paket_k19.dr_parametry`)."""
    a = PS_.mnozhiteli(df, c, r, ek, h)
    return a if imya == "G21" else pd.concat([a, PK19.dr_parametry(df, ek)], ignore_index=True)


def ne_vhodit(h: int, imya: str) -> tuple:
    """Слои вклада, которых в цепочке на горизонте h нет: Ог-ш на h1 (нет столбцов S); у С21р — ещё Рс на h1, h5."""
    return (("Ог-ш",) if h == 1 else ()) + (PS_.ne_vhodit(h) if imya == "S21r" else ())


def zapis(imya: str) -> dict:
    """Запись цепочки для `paket_vklad.CEPOCHKI`; `gruppy` — части слоя Др по видам рекомендаций (Г21р, С21р); `dop` — таблица Ог-ш по годам."""
    z = dict(periody=PK19.PGD.PERIODY, dannye=dannye, cepochka=lambda df, cols, h: cepochka(df, cols, h, imya), sloi=lambda df, cols, f, r, c, ek, h: sloi(df, cols, f, r, c, ek, h, imya),
             mnozh=lambda df, c, r, ek, h: mnozhiteli(df, c, r, ek, h, imya), ne_vhodit=lambda h: ne_vhodit(h, imya), dop=po_godam_og)
    return z | (dict(gruppy=lambda df, f, sl, ek, per: PK19.gruppy(df, f, sl["Др"], ek["dr_term"], per)) if imya != "G21" else {})
