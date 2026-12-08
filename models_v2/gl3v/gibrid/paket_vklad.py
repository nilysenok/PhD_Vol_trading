"""Пакет Z11: вклад компонент пула и слоёв цепочки Г6п — пересчёт цепочки без одного элемента (шагом вперёд, веса и множители оцениваются заново), приращение М17.

Цепочка Г6п = ДВ(В2(Э+(Д(пул)))) — код `krug6_g6` (`cepochka6`, `kontekst`), `krug5_g5` (`dd_df`), `pravila_dv` (`pravila`); здесь только сборка. Правки общего кода нет.
- Без компоненты: из пула убран один ряд (три закрытые — и из A2: на время расчёта `smes.KOMP` и `pravila_p.BAZA` сужены, как в `krug4_y2026.baza_bez_xgb`); пересчитан весь ансамбль и слои.
- Без слоя: Д — g² не добавляется и ДВ пуст; Э+ → A2 — вместо ансамбля геометрическое среднее трёх закрытых (с Д), слои В2 и ДВ те же; В2 — множителей нет (ДВ — часть В2, пуст); ДВ — Г5п.
Приращение = М17 без элемента − М17 цепочки: плюс — элемент помогает (без него хуже), минус — мешает. Порог «нужен» — 1e-4 (договорённость пакета, не критерий отбора).
"""
from __future__ import annotations

from contextlib import contextmanager

import numpy as np
import pandas as pd

from . import krug1 as K1, krug3_g3 as K3, krug5_g5 as G5, krug6_g6 as G6, paket_vesa as PV, pravila_dv as DV, pravila_p as PP, smes
from .smes import KOMP

EPS_VKLAD = 1e-4
SLOI = ("Д", "Э+ → A2", "В2 (и ДВ)", "ДВ")
GRUPPY = {"группа: только три закрытые": lambda cols: [c for c in cols if c in PP.BAZA],
          "группа: прогнозы коротких горизонтов": lambda cols: [c for c in cols if not (c.startswith("f_h1_") or c.startswith("f_h5_"))]}


@contextmanager
def bez_bazy(stolbec: str):
    """На время расчёта убирает закрытую компоненту из базовой тройки (A2 и проверки пула); возврат прежних значений при выходе."""
    old = (smes.KOMP, PP.BAZA)
    if stolbec in PP.BAZA:
        smes.KOMP = tuple(k for k in KOMP if f"f_{k}" != stolbec)
        PP.BAZA = tuple(b for b in PP.BAZA if b != stolbec)
    try:
        yield
    finally:
        smes.KOMP, PP.BAZA = old


def dannye(h: int, per: str):
    full, t19 = (pd.read_parquet(K3.PANEL_R / f"PANEL_R_{p}_h{h}.parquet") for p in ("full", "T2019"))
    return K3.dannye(h, full, t19, per)


def cepochka_g6p(df: pd.DataFrame, cols) -> tuple:
    """Г6п на строках df: (прогноз, результат `DV.pravila` с весами правил, контекст слоёв, составляющие слоя В2)."""
    c = G6.kontekst(df)
    r = DV.pravila(G5.dd_df(df, cols), df, cols, bool(DV.maska(c["gap"], c["yach"]).any()))
    f, ekstra = G6.cepochka6(r["Eplus"], r["Eplus0"], c, True)
    return f, r, c, ekstra


def m17s(df: pd.DataFrame, f, per: str) -> dict:
    """М17 прогноза f по срезам периода: full → full и full без 2022, T2019 → T2019."""
    P = df[["ticker", "date", "tp", "rv"]].assign(f_x=np.asarray(f, float))
    return {s: K1.m17_per(P, "f_x", s) for s in (("full", "full_bez2022") if per == "full" else ("T2019",))}


def _a2(df: pd.DataFrame, cols) -> np.ndarray:
    return np.exp(np.log(df[list(PP.BAZA)].to_numpy(float)).mean(axis=1))


def varianty_sloev(df: pd.DataFrame, cols, f_g6p, r: dict, c: dict) -> dict:
    """Цепочка без одного слоя: имя слоя → прогноз (см. заголовок модуля)."""
    dd = G5.dd_df(df, cols)
    out = {"Э+ → A2": G6.cepochka6(_a2(dd, cols), _a2(df, cols), c, True)[0], "В2 (и ДВ)": np.asarray(r["Eplus"], float), "ДВ": G6.cepochka6(r["Eplus"], r["Eplus0"], c, False)[0]}
    d0 = df.assign(div_s_gap_tp=0.0, div_s_g2=0.0)
    r0 = DV.pravila(d0, d0, cols, False)
    out["Д"] = G6.cepochka6(r0["Eplus"], r0["Eplus0"], G6.kontekst(d0), True)[0]
    return out


def zadacha_baza(zad: tuple) -> dict:
    """('baza', per, h): цепочка Г6п, слои по одному, веса правил по месяцам, эффективные веса и множители выходных (для VESA_VO_VREMENI)."""
    _, per, h = zad
    df, cols = dannye(h, per)
    f, r, c, ek = cepochka_g6p(df, cols)
    pul = PP.Pul(G5.dd_df(df, cols), cols)
    vm = PV.vesa_mesyacy(pul, r["vesa_pravil"], r["vesa_p3"], r["vesa_p2s"])
    mm = PV.mnozhiteli_mesyacy(df["date"], ek["v_kod"], ek["v_m"], ek["v_m_ob"])
    ef = PV.effektivnye(pul, r["vesa_pravil"], r["vesa_p3"], r["vesa_p2s"], r["Eplus"])
    ef = ef.assign(klyuch=ef["god"].astype(str), imya="Э+").drop(columns="god")
    sl = varianty_sloev(df, cols, f, r, c)
    keep = (lambda x: x[x["klyuch"] >= "2019"]) if per == "T2019" else (lambda x: x)  # история 2017–2018 теста 2019 — тот же прогон, что full
    return dict(per=per, h=h, keys=df[["ticker", "date"]], f=f, cols=list(cols), m17=m17s(df, f, per), sloi={k: m17s(df, v, per) for k, v in sl.items()},
                vesa=keep(vm), mnozh=keep(mm), eff=keep(ef))


def zadacha_komp(zad: tuple) -> dict:
    """('komp', per, h, имя): цепочка без одного ряда пула (имя — столбец) или без группы (имя — ключ GRUPPY)."""
    _, per, h, imya = zad
    df, cols = dannye(h, per)
    cols2 = GRUPPY[imya](cols) if imya in GRUPPY else [c for c in cols if c != imya]
    with bez_bazy(imya):
        f = cepochka_g6p(df, cols2)[0]
    return dict(per=per, h=h, imya=imya, m17=m17s(df, f, per))


def zadachi() -> list:
    """Все задачи пакета: по (период, h) база и вычеркивание каждого ряда пула и каждой группы; тяжёлые (h22) — первыми."""
    z = []
    for h in (22, 5, 1):
        for per in ("full", "T2019"):
            df, cols = dannye(h, per)
            gr = [g for g in GRUPPY if len(GRUPPY[g](cols)) < len(cols)]
            z += [("baza", per, h)] + [("komp", per, h, c) for c in [*cols, *gr]]
    return z


def vklad_tablica(baza: dict, komp: list) -> pd.DataFrame:
    """VKLAD_KOMPONENT: строки (вид, имя, срез, h): М17 без элемента, М17 Г6п, приращение (минус — элемент мешает), знак по порогу `EPS_VKLAD`."""
    rows = []
    for (per, h), b in baza.items():
        res = [("gruppa" if x["imya"] in GRUPPY else "komponenta", x["imya"], x["m17"]) for x in komp if (x["per"], x["h"]) == (per, h)]
        res += [("sloj", s, v) for s, v in b["sloi"].items()]
        for vid, imya, m in res:
            for srez, mb in m.items():
                pr = mb - b["m17"][srez]
                rows.append(dict(period=srez, h=h, vid=vid, imya=imya, m17_bez=mb, m17_g6p=b["m17"][srez], prirashchenie=pr, prirashchenie_pct=100 * pr / b["m17"][srez],
                                 vyvod="нужен" if pr > EPS_VKLAD else ("мешает" if pr < -EPS_VKLAD else "не влияет")))
    return pd.DataFrame(rows)
