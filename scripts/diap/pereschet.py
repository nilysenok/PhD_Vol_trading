#!/usr/bin/env python3
"""L3: пересчёт позиций S5 Pivot Points и S6 VWAP, подходы A–D, daily, кодом диссертации (c22a4b3).

python3 scripts/diap/pereschet.py --prognozy <vpred.parquet> --vyhod <каталог> [--sverka] [--bez-rascheta]
Параметры стратегий, сетки, окна и период берутся из legacy_c22a4b3/ и аргументами не меняются.
"""
import argparse
import json
import multiprocessing as mp
import platform
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pandas as pd  # noqa: E402

import l3_proverka as pr  # noqa: E402

TABLICY = pr.ROOT / "docs" / "plany" / "diap" / "tables"
SORT = ["strategy", "approach", "ticker", "test_year", "date"]
_G = {}


def _init(prognozy_path):
    import l3_dvizhok as dv
    _G["dv"] = dv
    _G["daily"] = pd.read_parquet(pr.OHLCV)
    _G["vpred"] = pd.read_parquet(prognozy_path)
    dv.warmup()


def _rabotnik(ticker):
    t0 = time.time()
    rows, prm = _G["dv"].pozicii_tikera(ticker, _G["daily"], _G["vpred"])
    return ticker, rows, prm, time.time() - t0


def schitat(prognozy_path, vyhod, processy):
    import l3_dvizhok as dv
    vyhod.mkdir(parents=True, exist_ok=True)
    rows, prm, vremya = [], [], {}
    with mp.get_context("spawn").Pool(processy, _init, (str(prognozy_path),)) as pool:
        for ticker, r, p, dt in pool.imap_unordered(_rabotnik, dv.tickers()):
            rows += r
            prm += p
            vremya[ticker] = round(dt, 1)
            print(f"  {ticker}: {dt:.0f} с", flush=True)
    pos = pd.DataFrame(rows, columns=dv.COLUMNS)
    pos = pos.sort_values(SORT).reset_index(drop=True)
    parametry = pd.DataFrame(prm, columns=["strategy", "approach", "ticker", "test_year",
                                           "parametry_json", "gorizont"])
    parametry = parametry.sort_values(SORT[:4]).reset_index(drop=True)
    pos.to_parquet(vyhod / "pozicii_S5S6_daily.parquet", index=False)
    parametry.to_csv(vyhod / "parametry.csv", index=False)
    parametry[parametry["approach"].isin(["B", "C", "D"])][
        ["strategy", "approach", "ticker", "test_year", "gorizont"]].to_csv(
        vyhod / "gorizont.csv", index=False)
    return pos, parametry, vremya


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--prognozy", required=True, type=Path, help="файл прогнозов (формат vpred_aligned)")
    ap.add_argument("--vyhod", required=True, type=Path, help="каталог результата")
    ap.add_argument("--sverka", action="store_true", help="сверить с сохранёнными позициями диссертации")
    ap.add_argument("--bez-rascheta", action="store_true",
                    help="не считать: взять позиции из --vyhod после проверки манифеста")
    ap.add_argument("--processy", type=int, default=4, help="число процессов (по умолчанию 4)")
    ap.add_argument("--svod", action="store_true",
                    help="сквозная таблица показателей S5/S6 (A–D, B печати) в <vyhod>/svod.csv (L4)")
    a = ap.parse_args(argv)
    t0 = time.time()
    try:
        import l3_dvizhok as dv
        pr.proverit_prognozy(pr.prochitat_prognozy(a.prognozy), dv.tickers())
        if a.bez_rascheta:
            pr.proverit_manifest(a.vyhod / "manifest.json", a.prognozy)
            pos = pd.read_parquet(a.vyhod / "pozicii_S5S6_daily.parquet")
            parametry = pd.read_csv(a.vyhod / "parametry.csv")
            vremya = json.loads((a.vyhod / "manifest.json").read_text()).get("vremya_tikerov_s")
        else:
            pos, parametry, vremya = schitat(a.prognozy, a.vyhod, a.processy)
            man = pr.sobrat_manifest(a.prognozy)
            man.update({"pozicii_sha256": pr.sha256(a.vyhod / "pozicii_S5S6_daily.parquet"),
                        "vremya_tikerov_s": vremya, "vremya_vsego_s": round(time.time() - t0, 1),
                        "python": platform.python_version(),
                        "stroki_pozicij": len(pos)})
            (a.vyhod / "manifest.json").write_text(json.dumps(man, indent=1, sort_keys=True))
    except pr.OtkazVhoda as e:
        print(f"ОТКАЗ: {e}", file=sys.stderr)
        return 2
    print(f"позиции: {len(pos)} строк; время {time.time() - t0:.0f} с")
    if a.svod:
        import l4_svod as sd
        t = sd.svod(pos, pd.read_parquet(a.prognozy))
        t.to_csv(a.vyhod / "svod.csv", index=False)
        print(t.to_string(index=False))
    if a.sverka:
        import l3_sverka as sv
        t = sv.sverit(pos, sv.zagruzit_etalon())
        TABLICY.mkdir(parents=True, exist_ok=True)
        t.to_csv(TABLICY / "l3_sverka.csv", index=False)
        sv.sverit_gorizont(parametry).to_csv(TABLICY / "l3_gorizont.csv", index=False)
        print(sv.itog(t))
    return 0


if __name__ == "__main__":
    sys.exit(main())
