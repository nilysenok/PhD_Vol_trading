"""K4: подход A, итог. S1, S2 × 17 бумаг × два варианта окна отбора -> четыре таблицы.

python3 -m moex_volatility.kontr.run_a_itog --out <новый каталог> [--processy 6]
"""
import argparse
import multiprocessing as mp
import sys
import time
from pathlib import Path

import pandas as pd

from . import a_tablicy, a_varianty, dannye, pozicii_a, run_a, sverka

_CENY = None


def _rabotnik(ticker):
    t0 = time.time()
    return ticker, a_varianty.bumaga(ticker, _CENY), time.time() - t0


def schitat(ceny, processy=6, log=print):
    global _CENY
    pozicii_a.zagruzit_kod()
    _CENY = ceny
    bumagi = pozicii_a.spisok_bumag()
    kody, par, kontrol = {v: [] for v in a_varianty.VARIANTY}, [], {}
    with mp.get_context("fork").Pool(min(int(processy), 8)) as pool:
        for i, (tk, (poz, p, k), dt) in enumerate(pool.imap_unordered(_rabotnik, bumagi), 1):
            for v in kody:
                kody[v].append(poz[v])
            par += p
            kontrol.update(k)
            log(f"  [{i}/{len(bumagi)}] {tk} {dt:.0f} с")
    kody = {v: pd.concat(x, ignore_index=True).sort_values(["strategy", "ticker", "date"]).reset_index(drop=True)
            for v, x in kody.items()}
    par = pd.DataFrame(par).sort_values(["strategiya", "bumaga", "god", "variant", "rang"]).reset_index(drop=True)
    return kody, par, kontrol


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--processy", type=int, default=6)
    a = ap.parse_args(argv)
    out = Path(a.out)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"каталог {out} не пуст")
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    h = run_a.sha256(dannye.CENY)
    if h != dannye.CENY_SHA256:
        raise SystemExit(f"sha256 цен {h} ≠ {dannye.CENY_SHA256}")
    ceny = dannye.zagruzit_ceny()
    print(f"цены: {len(ceny)} строк, {ceny['date'].min().date()} … {ceny['date'].max().date()}; sha256 ok")
    kody, par, kontrol = schitat(ceny, a.processy)
    et = sverka.zagruzit_etalon()
    cells = sverka.sverit_pozicii(kody["kak_napechatano"], et)
    polnye = int(((cells.sovpalo == cells.n_kod) & (cells.n_kod == cells.n_etalon)
                  & (cells.sovpalo_gross == cells.n_kod)).sum())
    print(f"как напечатано: клеток {len(cells)}, совпало с wf_positions_A.parquet полностью {polnye}")
    daty = pd.DatetimeIndex(sorted(kody["kak_napechatano"]["date"].unique()))
    rf, kr, name, status = run_a._stavka_dlya_kod(daty)
    print(f"ставка: {name} ({status})")
    zn = {v: a_tablicy.znacheniya(k, rf, kr) for v, k in kody.items()}
    itog = a_tablicy.tablica_itog(zn["kak_napechatano"], zn["do_goda_Y"])
    itog["stavka"] = f"{status} ({name})"
    tik = a_tablicy.tablica_tikery(kody, pd.read_csv(sverka.PER_TICKER))
    gody = a_tablicy.tablica_gody(kody, rf, kr)
    kop = {k: v for k, v in kontrol.items() if k[3] == "kopiya=neizmenennaya"}
    sbor = {k: v for k, v in kontrol.items() if k[3] != "kopiya=neizmenennaya"}
    par["pozicii_iz_kombinacij_ravny_progonu"] = [sbor[(r.variant, r.strategiya, r.bumaga, r.god)]
                                                  for r in par.itertuples()]
    for nm, df in (("A2_ITOG", itog), ("A2_TIKERY", tik), ("A2_GODY", gody), ("A2_PARAMETRY", par)):
        df.to_csv(out / f"{nm}.csv", index=False)
    kody["kak_napechatano"].to_parquet(out / "positions_kak_napechatano.parquet", index=False)
    kody["do_goda_Y"].to_parquet(out / "positions_do_goda_Y.parquet", index=False)
    pd.set_option("display.width", 220)
    print(itog.drop(columns="stavka").to_string())
    print(f"копия функции без замены окна = неизменная: {sum(kop.values())} из {len(kop)}")
    print(f"позиции из комбинаций = позиции прогона: {sum(sbor.values())} из {len(sbor)} клеток")
    print(f"окно отбора до года Y: max последней даты окна < 1 января Y: "
          f"{bool((pd.to_datetime(par[par.variant == 'do_goda_Y'].okno_konec) < pd.to_datetime(par[par.variant == 'do_goda_Y'].god.astype(str) + '-01-01')).all())}")
    print(f"готово за {time.time() - t0:.0f} с")
    ok = polnye == len(cells) == 136 and all(kop.values()) and all(sbor.values())
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
