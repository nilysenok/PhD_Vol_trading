"""K6, гейт G1: голосование топ-10 из `A2_PARAMETRY.csv` через движок = позиции-якоря в 272 клетках из 272.

python3 -m moex_volatility.kontr.chestnyj.yakor_k6 --anchors <каталог прогона run_a_itog> [--ticker X]
Якоря: positions_kak_napechatano.parquet, positions_do_goda_Y.parquet (позиция и daily_gross_return = pos·lr, 8 знаков).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from .. import dannye, pozicii_a
from . import dvizhok

VARIANTY = ("kak_napechatano", "do_goda_Y")


def _kombinacii(par, var, s, t, god):
    g = par[(par.variant == var) & (par.strategiya == s) & (par.bumaga == t) & (par.god == god)].sort_values("rang")
    return [(json.loads(r.signal_json), json.loads(r.risk_json), json.loads(r.ispolnenie_json)) for r in g.itertuples()]


def proverit(papka, ceny=None, bumagi=None, log=print):
    """Возвращает (совпало клеток, всего, список расхождений). Клетка совпала, если позиция и валовая доходность года равны."""
    papka = Path(papka)
    par = pd.read_csv(papka / "A2_PARAMETRY.csv")
    ank = {v: pd.read_parquet(papka / f"positions_{v}.parquet") for v in VARIANTY}
    ceny = dannye.zagruzit_ceny() if ceny is None else ceny
    swf, _ = pozicii_a.zagruzit_kod()
    ok, vsego, bad = 0, 0, []
    for t in (bumagi or pozicii_a.spisok_bumag()):
        a = dvizhok.massivy(t, ceny)
        for s in dvizhok.STRATEGII:
            kesh = {}
            for var in VARIANTY:
                for god in dannye.GODA:
                    ks = _kombinacii(par, var, s, t, god)
                    st = []
                    for sp, rm, ep in ks:
                        key = json.dumps([sp, rm, ep], sort_keys=True)
                        if key not in kesh:
                            kesh[key] = dvizhok.pozicija_odnoj(s, a, sp, rm, ep)
                        st.append(kesh[key])
                    pos = dvizhok.golos(st)
                    ys, ye = swf._year_bounds(a["dates"], god)[0], swf._year_bounds(a["dates"], god + 1)[0]
                    ref = ank[var][(ank[var].strategy == s) & (ank[var].ticker == t) & (ank[var].year == god)].sort_values("date")
                    mine_p = np.round(pos[ys:ye], 6)
                    mine_g = np.round(pos[ys:ye] * a["lr"][ys:ye], 8)
                    sov = (len(ks) == 10 and len(ref) == ye - ys and np.array_equal(mine_p, ref["position"].values)
                           and np.array_equal(mine_g, ref["daily_gross_return"].values))
                    vsego += 1
                    ok += bool(sov)
                    if not sov:
                        bad.append((var, s, t, god, len(ks), len(ref), ye - ys))
        log(f"  {t}: накоплено {ok} из {vsego}")
    return ok, vsego, bad


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--anchors", required=True)
    ap.add_argument("--ticker", default=None)
    a = ap.parse_args(argv)
    ok, vsego, bad = proverit(a.anchors, bumagi=[a.ticker] if a.ticker else None)
    print(f"якорь: {ok} из {vsego}")
    for b in bad[:20]:
        print("  расхождение:", b)
    return 0 if ok == vsego == (272 if not a.ticker else vsego) else 1


if __name__ == "__main__":
    sys.exit(main())
