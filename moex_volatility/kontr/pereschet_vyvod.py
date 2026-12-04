"""Портфели, показатели, сверка с эталонами и манифест команды пересчёта K2."""
import json
import platform
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from . import dannye, metriki, pozicii_a, prognozy, sverka, stavka

PODHODY = ["A", "B_pechat", "B_bez_zagl", "B_v4", "C", "D"]
IMYA = {"A": "A", "B_pechat": "B как напечатано (медиана по периоду оценки)",
        "B_bez_zagl": "B без заглядывания (медиана строго до даты)", "B_v4": "B из V4 (стопы в единицах σ)",
        "C": "C", "D": "D"}
FAJL_ETALONA = {"A": "wf_positions_A", "B_pechat": "wf_positions_B", "B_v4": "wf_positions_B_006",
                "C": "wf_positions_C", "D": "wf_positions_D"}
FAJL_REZULTATOV = {"A": "A", "B_pechat": "B", "C": "C", "D": "D"}   # approach в perstrat_results.csv
NAPECHATANO = {("S1", "A"): 2.00, ("S2", "A"): 1.98, ("S1", "B_pechat"): 1.93, ("S2", "B_pechat"): 1.88,
               ("S1", "C"): 2.57, ("S2", "C"): 2.79, ("S1", "D"): 2.47, ("S2", "D"): 2.32}


def etalon(podhod):
    df = dannye.obrezat_granitsu(pd.read_parquet(sverka.D / "walkforward" / f"{FAJL_ETALONA[podhod]}.parquet"))
    return df[df["strategy"].isin(sverka.STRAT)].reset_index(drop=True)


def stavki(daty):
    """(основная: произведение из сохранённого CSV — «потолок», по фактической ключевой ставке)."""
    rf, kr = sverka.stavka_iz_csv()
    rf, kr = rf.reindex(daty), kr.reindex(daty)
    if rf.isna().any():
        raise SystemExit(f"сохранённый ряд ставки не покрывает {int(rf.isna().sum())} дат периода")
    ryad = stavka.KANDIDATY["fastbt_vladelec"]()
    return (rf, kr), (pd.Series(stavka.rf_za_den(ryad, daty), index=daty),
                      pd.Series(stavka.stavka_na_daty(ryad, daty), index=daty))


def portfeli(pozicii, osn, fakt):
    """Дневные ряды портфелей 1/17 и показатели по (подход, стратегия)."""
    ryady, rows = [], []
    for ap, kod in pozicii.items():
        for s in sverka.STRAT:
            p = sverka.portfel_strategii(kod, s, *osn)
            q = sverka.portfel_strategii(kod, s, *fakt)
            pk, pq = metriki.pokazateli_portfelya(p), metriki.pokazateli_portfelya(q)
            ryady.append(p.assign(approach=ap, strategy=s, excess_ret_fakt=q["excess_ret"], total_ret_fakt=q["total_ret"]))
            rows.append({"approach": ap, "podhod": IMYA[ap], "strategy": s,
                         "sharpe_izbytochnyj_stavka_potolok": pk["sharpe_izbytochnyj"],
                         "sharpe_izbytochnyj_stavka_fakt": pq["sharpe_izbytochnyj"],
                         "sharpe_torgovyj": pk["sharpe_torgovyj"], "ekspoziciya_portfelya_pct": pk["ekspoziciya_portfelya_pct"]})
    return pd.concat(ryady).rename_axis("date").reset_index(), pd.DataFrame(rows)


def dop_stolbcy_etalona(sv, ryady):
    """Для подходов с файлом результатов: напечатанное, значение в файле, в дневных рядах, расхождения."""
    pr = pd.read_csv(sverka.PERSTRAT)
    kol = {k: [] for k in ("napechatano", "v_faile_rezultatov", "v_faile_dnevnyh_ryadov", "kod_minus_fajl",
                           "kod_minus_dnevnye", "sovpadaet_s_napechatannym")}
    for r in sv.itertuples():
        ap = FAJL_REZULTATOV.get(r.approach)
        nap, fajl, dnev = np.nan, np.nan, np.nan
        if ap:
            row = pr[(pr.approach == ap) & (pr.comm_label == "inst") & (pr.weight_scheme == "W1_EW") & (pr.strategy == r.strategy)].iloc[0]
            fajl = float(row.sharpe_excess)
            d = pd.read_csv(sverka.DAILY / f"{r.strategy}_{ap}_W1_EW_inst.csv", index_col=0, parse_dates=True)
            dnev = metriki.pokazateli_portfelya(d.assign(ekspoziciya=0.0))["sharpe_izbytochnyj"]
            nap = NAPECHATANO[(r.strategy, r.approach)]
        kod = r.sharpe_izbytochnyj_stavka_potolok
        kol["napechatano"].append(nap)
        kol["v_faile_rezultatov"].append(fajl)
        kol["v_faile_dnevnyh_ryadov"].append(dnev)
        kol["kod_minus_fajl"].append(round(kod, 3) - fajl)
        kol["kod_minus_dnevnye"].append(kod - dnev)
        kol["sovpadaet_s_napechatannym"].append("" if np.isnan(nap) else bool(abs(round(kod, 2) - nap) < 1e-9))
    return sv.assign(**kol)


def sverka_s_etalonami(pozicii):
    """По подходам с эталоном: сверка по клеткам (стратегия, бумага, год) + максимумы разностей по строкам."""
    kletki, itog, po_bum = [], [], []
    stats_vse = pd.read_csv(sverka.PER_TICKER)
    for ap in FAJL_ETALONA:
        kod, et = pozicii[ap], etalon(ap)
        cells = sverka.sverit_pozicii(kod, et)
        m = kod.merge(et, on=["strategy", "ticker", "date"], how="outer", suffixes=("_k", "_e"), indicator=True)
        polnye = int(((cells.sovpalo == cells.n_kod) & (cells.n_kod == cells.n_etalon)
                      & (cells.sovpalo_gross == cells.n_kod)).sum())
        itog.append({"approach": ap, "kletok": len(cells), "polnostyu_sovpalo": polnye, "strok_kod": len(kod),
                     "strok_etalon": len(et), "strok_tolko_v_odnom": int((m["_merge"] != "both").sum()),
                     "max_abs_raznost_pozicii": float((m["position_k"] - m["position_e"]).abs().max()),
                     "max_abs_raznost_dohoda": float((m["daily_gross_return_k"] - m["daily_gross_return_e"]).abs().max())})
        kletki.append(cells.assign(approach=ap))
        if ap in FAJL_REZULTATOV:
            st = stats_vse[(stats_vse.approach == FAJL_REZULTATOV[ap]) & (stats_vse.comm_label == "inst")]
            po_bum.append(sverka.tablica_bumagi_godam(kod, et, cells, st).assign(approach=ap))
    return pd.concat(kletki), pd.DataFrame(itog), pd.concat(po_bum)


def sverka_gorizontov(vybory):
    """Выбранные горизонты кода против v4_horizon_selections.csv (2022–2025). В файле '?' и пусто — «не извлечён»;
    у кода пусто — откат к A / нет горизонта. Сравниваются только строки, где горизонт есть в обоих."""
    h = pd.read_csv(sverka.D / "walkforward_v4" / "tables" / "v4_horizon_selections.csv")
    h = h[h["strategy"].isin(["S1_MeanRev", "S2_Bollinger"]) & h["test_year"].isin(dannye.GODA)]
    m = vybory.merge(h, on=["strategy", "approach", "ticker", "test_year"], how="left", suffixes=("_kod", "_fajl"))
    m["horizon_fajl"] = m["horizon_fajl"].fillna("")
    ok = (m["horizon_kod"] != "") & m["horizon_fajl"].isin(["h1", "h5", "h22"])
    m["sravnimo"] = ok
    m["sovpalo"] = ok & (m["horizon_kod"] == m["horizon_fajl"])
    return m


def sha(path):
    return prognozy.sha256(path)


def fajly_etalonov():
    """Эталонные файлы, с которыми идёт сверка на исходном файле."""
    d = sverka.D
    f = [d / "walkforward" / f"{v}.parquet" for v in FAJL_ETALONA.values()]
    f += [sverka.PERSTRAT, sverka.PER_TICKER, d / "walkforward_v4" / "tables" / "v4_horizon_selections.csv"]
    f += [sverka.DAILY / f"{s}_{ap}_W1_EW_inst.csv" for s in sverka.STRAT for ap in FAJL_REZULTATOV.values()]
    return f


def git_sostoyanie():
    """(идентификатор коммита копии, рабочее дерево чистое по moex_volatility/kontr/ — да/нет). Каталог результатов
    `kontr/out/` не считается: он не коммитится."""
    def git(*a):
        return subprocess.run(["git", *a], cwd=dannye.KOREN, capture_output=True, text=True, check=True).stdout
    kommit = git("rev-parse", "HEAD").strip()
    gryaznye = [s for s in git("status", "--porcelain", "--", "moex_volatility/kontr/").splitlines()
                if not s[3:].startswith("moex_volatility/kontr/out/")]
    return kommit, "нет" if gryaznye else "да"


def manifest(args, sved, pokr, ceny_sved, polozhenie, pozicii_fajly):
    kommit, chistoe = git_sostoyanie()
    kor = dannye.KOREN
    moduli = sorted((Path(__file__).parent).glob("*.py"))
    kod_v4 = sorted(pozicii_a.KOD.glob("*.py")) + sorted((pozicii_a.KOD.parent / "v41_c22a").glob("*.py"))
    versii = {"python": platform.python_version()}
    for m in ("numpy", "pandas", "numba", "pyarrow", "scipy"):
        try:
            versii[m] = __import__(m).__version__
        except Exception as e:      # версия нужна манифесту, отсутствие — не отказ
            versii[m] = f"нет ({type(e).__name__})"
    return {"komanda": " ".join(sys.argv), "argumenty": {k: str(v) for k, v in vars(args).items()},
            "prognozy": {"fajl": str(args.prognozy), "sha256": sha(args.prognozy),
                         "ishodnyj_fajl_dissertacii": sha(args.prognozy) == prognozy.ISHODNYJ_SHA256, **sved,
                         "sessij_bez_stroki_prognoza_v_periode": int(pokr["bez_stroki_prognoza"].sum()),
                         "pokrytie_po_bumagam": pokr.to_dict("records")},
            "ceny": {"fajl": str(dannye.CENY), "sha256": sha(dannye.CENY), **ceny_sved},
            "period_ocenki": [str(dannye.OCENKA_START.date()), str(dannye.OCENKA_KONEC.date())],
            "stavka_potolok_fajl": str(sverka.DAILY / "S1_A_W1_EW_inst.csv"),
            "stavka_potolok_sha256": sha(sverka.DAILY / "S1_A_W1_EW_inst.csv"),
            "stavka_fakt_fajl": str(kor / "fastbt" / "rates" / "key_rate_cbr_vladelec.csv"),
            "stavka_fakt_sha256": sha(kor / "fastbt" / "rates" / "key_rate_cbr_vladelec.csv"),
            "kod_vynesennyj_sha256": {str(p.relative_to(kor)): sha(p) for p in kod_v4},
            "moduli_kontr_sha256": {str(p.relative_to(kor)): sha(p) for p in moduli},
            "biblioteki": versii, "fajly_pozicij_sha256": pozicii_fajly,
            "etalony_sha256": {str(p.relative_to(kor)): sha(p) for p in fajly_etalonov()},
            "kommit_kopii": kommit, "derevo_chistoe_po_kontr": chistoe,
            "porog_dyr_sessij": prognozy.MAKS_SESSIJ_BEZ_SIGMY,
            "sverka_s_etalonami": polozhenie}


def zapisat_json(path, obj):
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=str, sort_keys=True), encoding="utf-8")
