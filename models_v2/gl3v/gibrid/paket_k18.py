"""Пакет Z38: цепочки круга 18 — Г18д (Г7д с Дс на фактах четырёх проходов), Г18р = Г18д + Др (кандидат Р), С18р = цепочка С на Г18д со слагаемым Др до Лп (кандидат С + Р) — сборка для вклада слоёв и параметров слоёв.

Вся логика — вызовы: лента Г7д `paket_g7d.dannye`; Дс — `pravila_ds.zamenit_ds` на фактах `krug18_a.kontekst18` (четыре прохода, У-25, У-26, нечисловой размер); ядро — `paket_g7p.cepochka`;
слои С — `paket_s` (Рс, Лп; слагаемое Др — до Лп, как `krug16_a.cepochka_s16`); слагаемое Др — `pravila_dr`. Правок общего кода и кода кругов нет.
Соглашения пакета (не правила круга; записаны в OTCHET_PAKET):
- c слагаемого Др — коэффициент слоя ДК h5 базовой цепочки Г18д того же среза (как в круге 18) во всех вариантах «без элемента» и на всех горизонтах: слагаемое Др при вычёркивании слоёв основы остаётся прежним.
- «Без Дс» — та же цепочка на датах известности прежнего правила (Г7д); для Г18р и С18р слагаемое Др в этом варианте — по прежним датам решения собрания и c Г7д h5 (как `G7d_dr` круга 16).
- «Без Др» — Г18р без слагаемого (= Г18д), С18р без слагаемого (= С18д, Лп переоценивается).
- «Помеченные строки» Дс — строки, где изменён флаг гэпа Дс или слагаемое Др; Др — строки со слагаемым > 0; «пересчёт оценок» — все прочие строки (веса, c, множители, Лп). Приращения частей складываются в приращение слоя.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd

from . import div_dop as DD, krug18_a as K18, krug18_a_tabl as T18, paket_g7d as PGD, paket_g7p as P7, paket_s as PS_, pravila_dr as DR, pravila_ds as DS

CEPOCHKI = ("G18d", "G18r", "S18r")
SLOI = {"G18d": (*P7.SLOI, "Дс"), "G18r": (*P7.SLOI, "Дс", "Др"), "S18r": (*PS_.SLOI, "Дс", "Др")}
EPS = T18.EPS


@lru_cache(maxsize=1)
def kontekst() -> dict:
    """Набор, календарь, закрытия и сведённые факты четырёх проходов с уточнениями (итог круга 18) — один раз на процесс."""
    return K18.kontekst18()


def lenta(h: int, per: str) -> tuple:
    """Лента периода с датами известности Дс (`div_s_*`) и прежнего правила Г7д (`div_o_*`); пул — как у Г7д."""
    df, cols = PGD.dannye(h, per)
    k = kontekst()
    d = DS.zamenit_ds(df, k["raw"], k["cal"], k["close"], k["S"])
    return d.assign(div_o_gap_tp=df["div_s_gap_tp"].to_numpy(), div_o_g2=df["div_s_g2"].to_numpy()), cols


@lru_cache(maxsize=None)
def ctab_h5(per: str, ds: bool = True) -> pd.Series:
    """c слоя ДК h5 базовой цепочки периода по месяцам (`pravila_dr.c_po_mesyacam`): на датах Дс (Г18д) или прежнего правила (Г7д). Считается на полном пуле — вызывать вне `bez_bazy`."""
    df, cols = lenta(5, per)
    if not ds:
        df = df.assign(div_s_gap_tp=df["div_o_gap_tp"], div_s_g2=df["div_o_g2"])
    return DR.c_po_mesyacam(df["date"], P7.cepochka(df, cols)[3]["dk_c"])


def dannye(h: int, per: str) -> tuple:
    """(лента, пул) периода; столбцы `dr_c` — c слоя ДК h5 базовой цепочки Г18д на месяц даты строки (для слагаемого Др) и `dr_c_o` — то же для Г7д (Др по прежним датам, вариант «без Дс»).
    Считаются здесь, до возможного сужения пула (`paket_vklad.bez_bazy`)."""
    df, cols = lenta(h, per)
    return df.assign(dr_c=DR.c_stroki(df["date"], ctab_h5(per, True)), dr_c_o=DR.c_stroki(df["date"], ctab_h5(per, False))), cols


def sloj_dr(df: pd.DataFrame, c_row, staroe: bool = False) -> dict:
    """Слагаемое Др на строках df (`pravila_dr.slagaemoe`): решение собрания известно по Дс (`staroe` = False) или по прежнему правилу (вариант «без Дс»); `c_row` — c по строкам."""
    k = kontekst()
    ev = DD.izvestnost(k["raw"]) if staroe else DS.izvestnost_ds(k["raw"], k["S"])
    e = DR.sobytiya_dr(k["S"], ev["announce_pit"].to_numpy(), k["cal"])
    return DR.slagaemoe(df, e, k["close"], c_row)


def cepochka(df: pd.DataFrame, cols, h: int, imya: str) -> tuple:
    """Цепочка `imya` на строках df: (прогноз, результат `DV.pravila`, контекст слоёв, составляющие; для Г18р и С18р — `dr_term`, `dr_g2`, `dr_phat`, `dr_n_ev`, `dr_f0` — прогноз без слагаемого Др (Г18р))."""
    t = None if imya == "G18d" else sloj_dr(df, df["dr_c"])
    if imya == "S18r":
        f, r, c, ek = PS_.cepochka(df, cols, h, t["term"])
    else:
        f, r, c, ek = P7.cepochka(df, cols)
        ek = ek | dict(dr_f0=f)
        f = f if t is None else f + t["term"]
    return f, r, c, (ek if t is None else ek | {f"dr_{n}": t[n] for n in ("term", "g2", "phat", "n_ev")})


def bez_ds(df: pd.DataFrame, cols, h: int, imya: str) -> tuple:
    """Цепочка `imya` на датах известности прежнего правила (без Дс): (прогноз, слагаемое Др по прежним датам или None)."""
    d = df.assign(div_s_gap_tp=df["div_o_gap_tp"], div_s_g2=df["div_o_g2"])
    t = None if imya == "G18d" else sloj_dr(d, d["dr_c_o"], True)["term"]
    if imya == "S18r":
        return PS_.cepochka(d, cols, h, t)[0], t
    return P7.cepochka(d, cols)[0] + (0.0 if t is None else t), t


def chasti(imya: str, f, f_bez, pomecheno) -> dict:
    """Две смеси «слой убран только в частях»: на помеченных строках — без слоя (прогноз f_bez), на прочих — цепочка; и наоборот. Приращения М17 смесей к цепочке складываются в приращение слоя (М17 линеен по потерям строк)."""
    mk = np.asarray(pomecheno, bool)
    return {f"{imya}: помеченные строки": np.where(mk, f_bez, f), f"{imya}: пересчёт оценок": np.where(mk, f, f_bez)}


def sloi(df: pd.DataFrame, cols, f, r: dict, c: dict, ek: dict, h: int, imya: str) -> dict:
    """Цепочка `imya` без одного слоя: имя слоя (`SLOI`) → прогноз; Дс и Др — ещё и две смеси (`chasti`: помеченные строки, пересчёт оценок)."""
    term = None if imya == "G18d" else np.asarray(ek["dr_term"], float)
    if imya == "S18r":
        out = PS_.varianty_sloev(df, cols, f, r, c, ek, h, term)
    else:
        out = {k: v if term is None else v + term for k, v in P7.varianty_sloev(df, cols, r, c, ek).items()}
    f_o, t_o = bez_ds(df, cols, h, imya)
    mk = T18.ds_maska(df).to_numpy() | (False if term is None else np.abs(term - t_o) > EPS)
    out |= {"Дс": f_o} | chasti("Дс", f, f_o, mk)
    if term is not None:
        f_d = PS_.cepochka(df, cols, h)[0] if imya == "S18r" else ek["dr_f0"]
        out |= {"Др": f_d} | chasti("Др", f, f_d, term > 0)
    return out


def dr_parametry(df: pd.DataFrame, ek: dict) -> pd.DataFrame:
    """Параметры слоя Др по месяцам (klyuch, imya, komponenta, znachenie, n): p̂ и число утверждённых a на первую торговую дату месяца (n — число исходов, известных к этой дате), c слоя ДК h5,
    среднее слагаемое p̂·c·g² по строкам, где оно > 0 (n — их число)."""
    k = kontekst()
    e = DR.sobytiya_dr(k["S"], DS.izvestnost_ds(k["raw"], k["S"])["announce_pit"].to_numpy(), k["cal"])
    mes = pd.DatetimeIndex(df["date"]).strftime("%Y-%m")
    perv = df.groupby(mes)["date"].min()
    p, n, a = DR.phat(e, perv.to_numpy("datetime64[ns]"))
    rows = []
    for kl, pp, nn, aa in zip(perv.index, p, n, a):
        rows += [dict(klyuch=kl, imya="Др: p̂", komponenta="p̂ = (a + 1)/(n + 2) на первую торговую дату месяца (n — исходов известно)", znachenie=float(pp), n=int(nn)),
                 dict(klyuch=kl, imya="Др: p̂", komponenta="a — утверждённых среди n известных исходов на первую дату месяца", znachenie=float(aa), n=int(nn))]
    c = df.groupby(mes)["dr_c"].agg(["first", "nunique", "size"])
    if (c["nunique"] > 1).any():
        raise ValueError("c слоя Др меняется внутри месяца")
    rows += [dict(klyuch=kl, imya="Др: коэффициент c", komponenta="c слоя ДК h5 базовой цепочки того же среза (множитель слагаемого Др)", znachenie=float(x["first"]), n=int(x["size"])) for kl, x in c.iterrows()]
    t = np.asarray(ek["dr_term"], float)
    g = pd.Series(t[t > 0]).groupby(np.asarray(mes)[t > 0]).agg(["mean", "size"])
    rows += [dict(klyuch=kl, imya="Др: слагаемое", komponenta="среднее слагаемое p̂·c·g² по строкам месяца, где оно > 0", znachenie=float(x["mean"]), n=int(x["size"])) for kl, x in g.iterrows()]
    return pd.DataFrame(rows)


def mnozhiteli(df: pd.DataFrame, c: dict, r: dict, ek: dict, h: int, imya: str) -> pd.DataFrame:
    """Параметры слоёв по месяцам: слои основы Г7д (`paket_g7p.mnozhiteli`; для С18р — ещё множитель Лп и γ Рс, `paket_s.mnozhiteli`) и для Г18р и С18р — p̂, c и слагаемое слоя Др."""
    a = PS_.mnozhiteli(df, c, r, ek, h) if imya == "S18r" else P7.mnozhiteli(df, c, r, ek)
    return a if imya == "G18d" else pd.concat([a, dr_parametry(df, ek)], ignore_index=True)


def zapis(imya: str) -> dict:
    """Запись цепочки для `paket_vklad.CEPOCHKI`."""
    z = dict(periody=PGD.PERIODY, dannye=dannye, cepochka=lambda df, cols, h: cepochka(df, cols, h, imya), sloi=lambda df, cols, f, r, c, ek, h: sloi(df, cols, f, r, c, ek, h, imya),
             mnozh=lambda df, c, r, ek, h: mnozhiteli(df, c, r, ek, h, imya))
    return z | (dict(ne_vhodit=PS_.ne_vhodit) if imya == "S18r" else {})
