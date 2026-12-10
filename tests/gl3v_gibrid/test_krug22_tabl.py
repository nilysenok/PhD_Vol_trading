"""Круг 22 (Z49, К25): записанные таблицы, ряды и реестры листа k22, блок чисел отчёта.
Инварианты: Г22 = Г21 побитно, если ничего не принято (REZ, ряды); итог по строкам срабатывания равен сумме по годам; у Ох-н строк срабатывания ровно столько, сколько строк «насыщение и x > τ»; у справочных вариантов (без условия) строки срабатывания слоя и варианта совпадают; слой не срабатывает чаще варианта без условия;
даты — текстом ГГГГ-ММ-ДД; блок чисел отчёта равен пересборке из таблиц, строки не шире 60 знаков; листы реестров — схема общего свода, карточка K25, нумерация сквозная."""
from __future__ import annotations

import re

import pandas as pd

from models_v2.gl3v.gibrid import krug22_blok as B, krug22_tabl as T, svod_reestrov as SV

OUT = T.OUT_T
FAJLY = ("REZ", "SLOI", "USLOVIYA", "PO_GODAM", "STROKI", "ZNACH", "PERIOD_2026", "SOSTAV_2026", "POPYTKI_k22", "OTKRYTIYA_k22")


def csv(n: str) -> pd.DataFrame:
    return pd.read_csv(OUT / f"{n}.csv")


def test_vse_tablicy_zapisany_i_ryady_dvenadtsat_na_variant():
    for n in FAJLY:
        assert (OUT / f"{n}.csv").exists() and len(csv(n)) > 0, n
    for imya in ("G19d", "G21", "G22", *T.IMYA.values(), *T.KONTROL.values(), *T.SPRAV.values()):
        for per in ("full", "T2019", "Y2026", "pul2026_2017_2025"):
            for h in (1, 5, 22):
                d = pd.read_parquet(T.OUT_D / f"{imya}_{per}_h{h}.parquet")
                assert list(d.columns) == ["ticker", "date", "tp", "f", "rv", "loss"] and len(d) > 0 and (d["f"] > 0).all()


def test_g22_raven_g21_pobitno_esli_nichego_ne_prinyato():
    s = csv("SLOI")
    if (s[s["ryad"].isin(T.IMYA.values())]["prinyat"] == "принят").any():
        return
    for per in ("full", "T2019"):
        for h in (1, 5, 22):
            a, b = (pd.read_parquet(T.OUT_D / f"{n}_{per}_h{h}.parquet") for n in ("G21", "G22"))
            assert (a["f"].to_numpy() == b["f"].to_numpy()).all() and (a["date"] == b["date"]).all()
    assert "G22r" not in set(csv("REZ")["pravilo"]) and not [f for f in T.OUT_D.glob("G22r_*")]  # Г22р и С22р не считаются


def test_uslovia_itog_ravno_summe_po_godam_i_svyazi_chisel():
    u0 = csv("USLOVIYA")
    t = u0[u0["panel"] == "T2019"]
    assert set(t["god"]) == {2019} and len(t) == 15 and (t["n_srab"] <= t["n_srab_bez"]).all()  # панель т2019: 5 вариантов × 3 горизонта
    u = u0[u0["panel"] == "full"]
    for (sl, h), g in u.groupby(["sloj", "h"]):
        itog, po = g[g["god"] == 0].iloc[0], g[g["god"] > 0]
        for c in ("n_strok", "n_srab", "n_srab_bez") + (("n_nas", "n_nas_hvost") if sl.startswith("Ох") else ()):
            assert itog[c] == po[c].sum(), (sl, h, c)
        assert itog["n_srab"] <= itog["n_srab_bez"] and itog["n_dat_shirota"] >= 0
    on = u[(u["sloj"] == "Ох-н") & (u["god"] == 0)]
    assert (on["n_srab"] == on["n_nas_hvost"]).all()  # Ох-н срабатывает ровно на строках «насыщение и x > τ»
    for sl in ("Ох", "Рс"):
        x = u[u["sloj"] == sl]
        assert (x["n_srab"] == x["n_srab_bez"]).all()


def test_daty_tekstom_i_tolko_v_2019_2020_2022():
    u = csv("USLOVIYA").fillna("")
    u = u[u["panel"] == "full"]
    for c in ("daty_shirota", "daty_srab"):
        for r in u.itertuples():
            if r.god in (2019, 2020, 2022):
                assert all(re.fullmatch(r"\d{4}-\d{2}-\d{2}", t) and t[:4] == str(r.god) for t in getattr(r, c).split())
            else:
                assert getattr(r, c) == ""
    s = csv("STROKI")
    assert s["date"].map(lambda t: bool(re.fullmatch(r"\d{4}-\d{2}-\d{2}", t))).all() and s["tp"].map(lambda t: bool(re.fullmatch(r"\d{4}-\d{2}-\d{2}", t))).all()
    assert s.groupby(["sloj", "h", "vid"]).size().max() <= 15 and set(s["vid"]) == {"vyigrysh", "proigrysh"}
    assert (s[s["vid"] == "vyigrysh"]["delta_poteri"] < 0).all() and (s[s["vid"] == "proigrysh"]["delta_poteri"] > 0).all()


def test_znach_zadany_kazhdyj_sloj_g22_i_pary_protiv_osnovy_holm_3_i_9():
    z = csv("ZNACH")
    assert {"G21", "G22", *T.IMYA.values()} <= set(z["pravilo"]) and {f"{x}_vs_G21" for x in T.IMYA.values()} <= set(z["pravilo"])
    assert {"p2", "p2_hln", "p2_holm3", "p2_holm9"} <= set(z.columns) and set(z[z["baza"] == "HAR-J"]["period"]) == {"full", "full_bez2022", "T2019"}
    assert z[z["period"] == "full"]["p2_holm3"].notna().all()


def test_reestry_lista_shema_karta_k25_nomera_skvoznye():
    p, o = csv("POPYTKI_k22"), csv("OTKRYTIYA_k22")
    assert list(p.columns) == SV.POP_COLS and set(p["kartochka"]) == {"K25"} and (p["nomer"] == range(1, len(p) + 1)).all()
    s = csv("SLOI")
    prinyat = bool((s[s["ryad"].isin(T.IMYA.values())]["prinyat"] == "принят").any())
    assert {"G22_ohsh", "G22_ohn", "G22_rssh", "G22_oh", "G22_rs", *T.KONTROL.values()} <= set(p["pravilo"]) and ("G22" in set(p["pravilo"])) is prinyat  # Г22 — в реестре, только если не равен Г21
    assert (o["krug"] == 22).all() and o["nakop_chisla_full"].is_monotonic_increasing and o["nakop_chisla_T2019"].is_monotonic_increasing and len(o) == len(p[p["period"].isin(["full", "T2019"])])


def test_blok_chisel_otcheta_ravno_peresborke_iz_tablits_i_stroki_ne_shire_60():
    t = (OUT / "OTCHET.md").read_text()
    seg = t[t.index(B.METKA_OT) + len(B.METKA_OT): t.index(B.METKA_DO)].strip().removeprefix("```").removesuffix("```").strip("\n")
    assert seg == B.blok(OUT)
    assert max(len(x) for x in B.blok(OUT).splitlines()) <= B.SHIRINA, [x for x in B.blok(OUT).splitlines() if len(x) > B.SHIRINA]
    assert "G21:" in B.shest_chisel(OUT)
