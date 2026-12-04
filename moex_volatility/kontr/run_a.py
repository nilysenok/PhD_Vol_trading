"""Одна команда K1: позиции подхода A (S1, S2) кодом c22a4b367 → сверка с эталоном → показатели.

python3 -m moex_volatility.kontr.run_a --out moex_volatility/kontr/out/run1 [--docs docs/plany/kontr/A] [--processy 6]
"""
import argparse
import hashlib
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import dannye, metriki, sverka, stavka


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _csv_pokazateli(strat):
    df = pd.read_csv(sverka.DAILY / f"{strat}_A_W1_EW_inst.csv", index_col=0, parse_dates=True)
    return metriki.pokazateli_portfelya(df.assign(ekspoziciya=0.0)), df


def _stavka_dlya_kod(daty):
    """(rf_cd, kr_ann, имя, статус) по выбору stavka.vybrat(); нет воспроизводящего — произведение из CSV."""
    name, ryad, tab, status = stavka.vybrat()
    if ryad is not None:
        rf = pd.Series(stavka.rf_za_den(ryad, daty), index=daty)
        return rf, pd.Series(stavka.stavka_na_daty(ryad, daty), index=daty), name, status
    rf, kr = sverka.stavka_iz_csv()
    return rf.reindex(daty), kr.reindex(daty), name, status


def stroka(pokaz, s, napech, fajl, dnev, kod, prichina="", dgp=2, znak=1, dgf=None):
    """dgp — знаков в напечатанном числе (napech со знаком, как напечатано); dgf — знаков, до которых
    округлён файл результатов: расхождение с файлом считается по коду, округлённому так же."""
    f = lambda v: np.nan if v is None else znak * v
    nap = np.nan if napech is None else napech
    sov = "" if napech is None else bool(abs(round(znak * kod, dgp) - nap) < 1e-9)
    return {"pokazatel": pokaz, "strategiya": s, "napechatano": nap, "v_faile_rezultatov": f(fajl),
            "v_faile_dnevnyh_ryadov": f(dnev), "vosproizvedeno_kodom": znak * kod,
            "rashozhdenie_kod_minus_fajl": np.nan if fajl is None else
            znak * (kod if dgf is None else round(kod, dgf)) - f(fajl),
            "rashozhdenie_kod_minus_dnevnye": np.nan if dnev is None else znak * kod - f(dnev),
            "sovpadaet_s_napechatannym_posle_okrugleniya": sov, "prichina": prichina}


def svodka(kod, stats, rf, kr, st_name, st_status):
    rows, trad = [], {}
    pr = pd.read_csv(sverka.PERSTRAT)
    pr = pr[(pr.approach == "A") & (pr.comm_label == "inst") & (pr.weight_scheme == "W1_EW")]
    for s in sverka.STRAT:
        port = sverka.portfel_strategii(kod, s, rf, kr)
        trad[s] = port["trading_ret"]
        pk = metriki.pokazateli_portfelya(port)
        fd, dfd = _csv_pokazateli(s)
        prow = pr[pr.strategy == s].iloc[0]
        pt = stats[(stats.strategy == s) & (stats.approach == "A") & (stats.comm_label == "inst")]
        pot = f"ставка: {st_status} ({st_name})"
        rows.append(stroka("Шарп избыточный", s, sverka.NAPECHATANO[(s, "sharpe_izbytochnyj")][0],
                           float(prow.sharpe_excess), fd["sharpe_izbytochnyj"], pk["sharpe_izbytochnyj"], pot, dgf=3))
        rows.append(stroka("Шарп торговый", s, None, float(prow.sharpe_trading), fd["sharpe_torgovyj"],
                           pk["sharpe_torgovyj"], "в напечатанном списке K1 нет (INV: 2,58 / 2,56)", dgf=3))
        rows.append(stroka("Экспозиция портфеля, %", s, None, float(prow.exposure), None,
                           pk["ekspoziciya_portfelya_pct"], "perstrat_results.exposure, 1 знак", dgf=1))
        for key, (col, dg) in sverka.MAP_PT.items():
            if key == "sharpe_torg":
                continue
            per = {t: sverka._met(kod[(kod.strategy == s) & (kod.ticker == t)])[key] for t in sorted(kod.ticker.unique())}
            kod_okr = float(np.mean([round(v, dg) for v in per.values()]))
            fajl = float(pt[pt.strategy == s][col].mean())
            nap, dgp = sverka.NAPECHATANO[(s, key)]
            zn = -1 if key == "prosadka_pct" else 1
            r = stroka(key, s, zn * nap, fajl, None, kod_okr,
                       "среднее по 17 бумагам; код — среднее округлённых по бумагам значений как в файле"
                       + ("; просадка со знаком «−» как напечатано" if zn < 0 else ""), dgp=dgp, znak=zn)
            r["vosproizvedeno_bez_okrugleniya"] = (-1 if key == "prosadka_pct" else 1) * float(np.mean(list(per.values())))
            rows.append(r)
    fc = metriki.korrelyaciya(*[_csv_pokazateli(s)[1]["trading_ret"].values for s in sverka.STRAT])
    kc = metriki.korrelyaciya(trad["S1"].values, trad["S2"].values)
    rows.append(stroka("Корреляция S1–S2 (торговая доходность портфелей)", "S1/S2", 0.67, fc, fc, kc, "perstrat_daily_returns, trading_ret"))
    return pd.DataFrame(rows)


def chuvstvitelnost(kod, daty):
    """Шарп избыточный S1/S2 при ставке каждого кандидата (не «потолок»: сохранённый ряд ставки не воспроизведён)."""
    out = []
    for name, f in stavka.KANDIDATY.items():
        r = f()
        rf = pd.Series(stavka.rf_za_den(r, daty), index=daty)
        kr = pd.Series(stavka.stavka_na_daty(r, daty), index=daty)
        for s in sverka.STRAT:
            v = metriki.pokazateli_portfelya(sverka.portfel_strategii(kod, s, rf, kr))["sharpe_izbytochnyj"]
            out.append({"pokazatel": f"Шарп избыточный, ставка {name}", "strategiya": s, "vosproizvedeno_kodom": v})
    return pd.DataFrame(out)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--docs", default=str(dannye.KOREN / "docs" / "plany" / "kontr" / "A"))
    ap.add_argument("--processy", type=int, default=6)
    ap.add_argument("--pozicii", help="готовый parquet позиций (пропустить счёт; для повторного отчёта)")
    a = ap.parse_args(argv)
    out, docs = Path(a.out), Path(a.docs)
    out.mkdir(parents=True, exist_ok=True); docs.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    h = sha256(dannye.CENY)
    if h != dannye.CENY_SHA256:
        raise SystemExit(f"sha256 цен {h} ≠ {dannye.CENY_SHA256}")
    ceny = dannye.zagruzit_ceny()
    print(f"цены: {len(ceny)} строк, {ceny['date'].min().date()} … {ceny['date'].max().date()}; sha256 ok")
    if a.pozicii:
        kod = pd.read_parquet(a.pozicii)
    else:
        from . import pozicii_a
        kod = pozicii_a.pozicii_vse(ceny, a.processy)
        kod.to_parquet(out / "positions_A_kod.parquet", index=False)
    print(f"позиции: {len(kod)} строк, {time.time() - t0:.0f} с")
    et = sverka.zagruzit_etalon()
    cells = sverka.sverit_pozicii(kod, et)
    cells.to_csv(out / "sverka_kletok.csv", index=False)
    polnye = int(((cells.sovpalo == cells.n_kod) & (cells.n_kod == cells.n_etalon) & (cells.sovpalo_gross == cells.n_kod)).sum())
    print(f"клеток всего {len(cells)}, полностью совпало (позиции и gross) {polnye}")
    stats = pd.read_csv(sverka.PER_TICKER)
    po = sverka.tablica_bumagi_godam(kod, et, cells, stats)
    po.to_csv(docs / "A_PO_BUMAGAM_GODAM.csv", index=False)
    daty = pd.DatetimeIndex(sorted(kod["date"].unique()))
    rf, kr, name, status = _stavka_dlya_kod(daty)
    sv = svodka(kod, stats, rf, kr, name, status)
    sv = pd.concat([sv, chuvstvitelnost(kod, daty)], ignore_index=True)
    sv.to_csv(docs / "A_SVODKA.csv", index=False)
    print(sv.to_string(max_colwidth=40))
    print(f"ставка: {name} ({status}); готово за {time.time() - t0:.0f} с")
    return 0 if polnye == len(cells) else 1


if __name__ == "__main__":
    sys.exit(main())
