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

from . import krug1 as K1, krug3_g3 as K3, krug5_g5 as G5, krug6_g6 as G6, metr, paket_g7d as PGD, paket_g7p as P7, paket_k18 as PK18, paket_k19 as PK19, paket_k21 as PK21, paket_s as PS_, paket_vesa as PV, pravila_dv as DV, pravila_p as PP, smes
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
    """М17 прогноза f по срезам периода: full → full и full без 2022, T2019 → T2019, Y2026 (лента full + 2026, пул 2026 года) → 2017 – 03.02.2026 и 05.01–03.02.2026."""
    P = df[["ticker", "date", "tp", "rv"]].assign(f_x=np.asarray(f, float))
    if per == "Y2026":
        return {"full2026": metr.m17(P, "f_x", (2017, 2026)), "2026_yan_fev": metr.m17(P, "f_x", (2026, 2026))}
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


def _sloi_g6p(df, cols, f, r, c, ek) -> dict:
    return varianty_sloev(df, cols, f, r, c)


def _mnozh_g6p(df, c, r, ek) -> pd.DataFrame:
    return PV.mnozhiteli_mesyacy(df["date"], ek["v_kod"], ek["v_m"], ek["v_m_ob"])


# цепочка → (ленты, данные, пересчёт цепочки, слои без одного, параметры слоёв по месяцам; все — с горизонтом h последним); код слоёв Г7п — `paket_g7p`, Г7д — `paket_g7d`, С — `paket_s`
_G7 = dict(cepochka=lambda df, cols, h: P7.cepochka(df, cols), sloi=lambda df, cols, f, r, c, ek, h: P7.varianty_sloev(df, cols, r, c, ek), mnozh=lambda df, c, r, ek, h: P7.mnozhiteli(df, c, r, ek))
CEPOCHKI = {"G6p": dict(periody=("full", "T2019"), dannye=dannye, cepochka=lambda df, cols, h: cepochka_g6p(df, cols), sloi=lambda df, cols, f, r, c, ek, h: _sloi_g6p(df, cols, f, r, c, ek),
                        mnozh=lambda df, c, r, ek, h: _mnozh_g6p(df, c, r, ek)),
            "G7p": dict(periody=P7.PERIODY, dannye=P7.dannye, **_G7),
            "G7d": dict(periody=PGD.PERIODY, dannye=PGD.dannye, **_G7),
            "S": dict(periody=PGD.PERIODY, dannye=PGD.dannye, cepochka=PS_.cepochka, sloi=PS_.varianty_sloev, mnozh=PS_.mnozhiteli, ne_vhodit=PS_.ne_vhodit)}
CEPOCHKI |= {i: PK18.zapis(i) for i in PK18.CEPOCHKI}  # круг 18 (Z38): Г18д, Г18р, С18р — код `paket_k18`
CEPOCHKI |= {i: PK19.zapis(i) for i in PK19.CEPOCHKI}  # круг 19 (Z47): Г19д, Г19р, С19р — код `paket_k19` (части слоя Др по видам рекомендаций — `gruppy`)
CEPOCHKI |= {i: PK21.zapis(i) for i in PK21.CEPOCHKI}  # круг 21 (Z50): Г21, Г21р, С21р — код `paket_k21` (слой Ог-ш: смеси, таблица по годам — `dop`)
NACHALO = {"full": "", "T2019": "2019", "Y2026": "2026"}  # история 2017–2018 теста 2019 и 2017–2025 ленты 2026 года — тот же прогон, что full: в таблицы веса идут с этого месяца


def zadacha_baza(zad: tuple) -> dict:
    """('baza', цепочка, per, h): цепочка, слои по одному, веса правил по месяцам, эффективные веса и множители выходных (для VESA_VO_VREMENI)."""
    _, imya, per, h = zad
    ch = CEPOCHKI[imya]
    df, cols = ch["dannye"](h, per)
    f, r, c, ek = ch["cepochka"](df, cols, h)
    pul = PP.Pul(G5.dd_df(df, cols), cols)
    vm = PV.vesa_mesyacy(pul, r["vesa_pravil"], r["vesa_p3"], r["vesa_p2s"])
    ef = PV.effektivnye(pul, r["vesa_pravil"], r["vesa_p3"], r["vesa_p2s"], r["Eplus"])
    ef = ef.assign(klyuch=ef["god"].astype(str), imya="Э+").drop(columns="god")
    sl = ch["sloi"](df, cols, f, r, c, ek, h)
    gr = ch["gruppy"](df, f, sl, ek, per) if "gruppy" in ch else {}  # части слоя по видам рекомендаций (Z47): уже М17 по срезам, не прогнозы
    keep = lambda x: x[x["klyuch"] >= NACHALO[per]]  # noqa: E731
    return dict(per=per, h=h, keys=df[["ticker", "date", "tp", "rv"]], f=f, cols=list(cols), m17=m17s(df, f, per), sloi={k: m17s(df, v, per) for k, v in sl.items()} | gr,
                vesa=keep(vm), mnozh=keep(ch["mnozh"](df, c, r, ek, h)), eff=keep(ef), ne_vhodit=ch["ne_vhodit"](h) if "ne_vhodit" in ch else (),
                dop=ch["dop"](df, f, sl, ek, h, per) if "dop" in ch else None)  # таблица слоя по годам (Z50, Ог-ш)


def zadacha_komp(zad: tuple) -> dict:
    """('komp', цепочка, per, h, имя): цепочка без одного ряда пула (имя — столбец) или без группы (имя — ключ GRUPPY)."""
    _, ch, per, h, imya = zad
    df, cols = CEPOCHKI[ch]["dannye"](h, per)
    cols2 = GRUPPY[imya](cols) if imya in GRUPPY else [c for c in cols if c != imya]
    with bez_bazy(imya):
        f = CEPOCHKI[ch]["cepochka"](df, cols2, h)[0]
    return dict(per=per, h=h, imya=imya, m17=m17s(df, f, per))


def zadachi(imya: str = "G6p") -> list:
    """Все задачи пакета цепочки: по (период, h) база и вычеркивание каждого ряда пула и каждой группы; тяжёлые (h22) — первыми."""
    z = []
    for h in (22, 5, 1):
        for per in CEPOCHKI[imya]["periody"]:
            df, cols = CEPOCHKI[imya]["dannye"](h, per)
            gr = [g for g in GRUPPY if len(GRUPPY[g](cols)) < len(cols)]
            z += [("baza", imya, per, h)] + [("komp", imya, per, h, c) for c in [*cols, *gr]]
    return z


def urez_ryady(baza: dict) -> dict:
    """{h: ряд цепочки на ленте урезанного пула 2026 года (2017 – 03.02.2026)}: ticker, date, tp, f, rv, loss — из задач ('baza', ·, 'Y2026', h)."""
    out = {}
    for (per, h), b in baza.items():
        if per == "Y2026":
            d = b["keys"].assign(f=np.asarray(b["f"], float))
            out[h] = d.assign(loss=metr.qlike(d["f"], d["rv"]))[["ticker", "date", "tp", "f", "rv", "loss"]].sort_values(["ticker", "date"]).reset_index(drop=True)
    return out


def vklad_tablica(baza: dict, komp: list) -> pd.DataFrame:
    """VKLAD_KOMPONENT: строки (вид, имя, срез, h): М17 без элемента, М17 цепочки, приращение (минус — элемент мешает), знак по порогу `EPS_VKLAD`."""
    rows = []
    for (per, h), b in baza.items():
        res = [("gruppa" if x["imya"] in GRUPPY else "komponenta", x["imya"], x["m17"]) for x in komp if (x["per"], x["h"]) == (per, h)]
        res += [("sloj", s, v) for s, v in b["sloi"].items()]
        for vid, imya, m in res:
            for srez, mb in m.items():
                pr = mb - b["m17"][srez]
                vyvod = "не входит в цепочку на этом горизонте" if vid == "sloj" and imya in b.get("ne_vhodit", ()) else ("нужен" if pr > EPS_VKLAD else ("мешает" if pr < -EPS_VKLAD else "не влияет"))
                rows.append(dict(period=srez, h=h, vid=vid, imya=imya, m17_bez=mb, m17_cepochki=b["m17"][srez], prirashchenie=pr, prirashchenie_pct=100 * pr / b["m17"][srez], vyvod=vyvod))
    return pd.DataFrame(rows)
