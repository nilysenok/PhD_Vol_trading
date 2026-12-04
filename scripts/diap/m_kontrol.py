"""M1: контроль кэша m_kesh.py. (1) 30 случайных (стратегия, бумага, конфигурация): ряд из кэша = прямой вызов исходных
функций без общих кэшей; (2) ансамбли V0 и V1 листа L7 воспроизводятся из кэша: большинство голосов 10 конфигураций
(V41:352-356, 567-570) = позиции pozicii_A_varianty.parquet, годы 2022–2025; (3) --daty: дат после 03.02.2026 нет.
Запуск: python3 scripts/diap/m_kontrol.py --vyhod docs/plany/diap/vyhod/m [--daty]
"""
import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import l7_raschet as R  # noqa: E402
import m_kesh as K  # noqa: E402
from m_chtenie import GRANITSA, Kesh  # noqa: E402
from m_otbor import golos, okrug8  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
L7 = ROOT / "docs/plany/diap/vyhod/l7"
SEMYA = 20261204


def pryamoj_vyzov(strat, d, sp, rm, ep):
    """Один ряд позиций исходными функциями без кэшей сигналов (V41:222-248, 436-469, 373-383, 556-566; V4:211)."""
    n, v41 = d["n"], K.v41
    if strat == "S5":
        P, S1, S2, R1, R2 = d["pc"][(sp["pivot_period"], sp["pivot_type"])]
        sig, ex = v41.gen_s5_signals_v2(d["close"], d["ind"], P, S1, R1, sp["filter_set"])
        base = v41.precompute_pivot_base_distances(P, S1, S2, R1, R2)
        raw = v41._run_s5_bt(rm, sig, ex, d["close"], d["high"], d["low"], d["ind"], base, n)
        span = np.abs(R1 - S1)
        dist = np.minimum(np.abs(d["close"] - S1), np.abs(d["close"] - R1))
        strength = np.minimum(np.where(np.isnan(dist), 0.0, dist)
                              / np.where(np.isnan(span) | (span < 1e-12), 1e-12, span), 1.0)
    else:
        vwap, dev = d["vc"][sp["vwap_window"]]
        dba = d["db"] if sp["dir_bias"] == "ON" else None
        sig, ex = v41.gen_s6_signals_v2(d["close"], d["ind"], vwap, dev, sp["dev_mult"], sp["filter_set"], dba)
        raw = v41._run_s6_bt(rm, sig, ex, d["close"], d["high"], d["low"], d["ind"], vwap, dev, n)
        strength = np.minimum(np.abs(d["close"] - np.where(np.isnan(vwap), d["close"], vwap))
                              / (2.0 * np.maximum(dev, 1e-12)), 1.0)
    return v41.execution_layer(raw, strength, ep["consec_entry"], ep["min_hold"], ep["cooldown_bars"],
                               ep["min_strength"])


def kontrol_30(kesh, daily, n=30):
    rng = random.Random(SEMYA)
    razn, stroki = 0.0, []
    for _ in range(n):
        s, t = rng.choice(K.STRATEGII), rng.choice(kesh.tikery)
        cfg = rng.randrange(kesh.chislo_konfig(s))
        o = kesh.opisat_konfig(s, cfg)
        pos, index = kesh.poz(s, t)
        d = K.L.podgotovka(t, daily)
        r = np.abs(pryamoj_vyzov(s, d, o["sig"], o["rm"], o["ex"]) - np.asarray(pos[index[cfg]]).astype(float)).max()
        razn = max(razn, float(r))
        stroki.append((s, t, cfg, float(r)))
    return razn, stroki


def _param(js, kesh, s):
    return [kesh.nomer_konfiga(s, sp, rm, ep) for sp, rm, ep in json.loads(js)]


def kontrol_ansambli(kesh):
    """(max разность, число сверенных ключей, число строк позиций). Ключ = (вариант, стратегия, бумага, год)."""
    prm = pd.read_csv(L7 / "parametry_A_varianty.csv")
    poz = pd.read_parquet(L7 / "pozicii_A_varianty.parquet")
    razn, kl, nstr = 0.0, 0, 0
    for r in prm[prm["variant"].isin(["V0", "V1"]) & prm["test_year"].between(2022, 2025)].itertuples():
        s, t = r.strategy[:2], r.ticker
        g = poz[(poz["variant"] == r.variant) & (poz["strategy"] == r.strategy) & (poz["ticker"] == t)
                & (poz["test_year"] == r.test_year)].sort_values("date")
        cfgs = _param(r.parametry_json, kesh, s)
        pos, index = kesh.poz(s, t)
        daty = pd.DatetimeIndex(kesh.daty(t))
        ix = daty.get_indexer(pd.DatetimeIndex(g["date"]))
        if (ix < 0).any():
            raise ValueError(f"{r.variant} {s} {t} {r.test_year}: даты позиций L7 нет в кэше")
        e = golos(np.asarray(pos)[[index[c] for c in cfgs]][:, ix]).astype(float)
        gr = okrug8(e * kesh.lr(t)[ix])
        razn = max(razn, float(np.abs(e - g["position"].values).max()),
                   float(np.abs(gr - g["daily_gross_return"].values).max()))
        kl += 1
        nstr += len(g)
    return razn, kl, nstr


def kontrol_dat(kesh, papka_tablic):
    mx = max(np.datetime64(int(kesh.ryad(t)[0].max()), "D") for t in kesh.tikery)
    for f in sorted(Path(papka_tablic).glob("m_*.csv")):
        c = pd.read_csv(f, nrows=0).columns
        for kol in [k for k in c if k in ("date", "data")]:
            mx = max(mx, np.datetime64(pd.read_csv(f, usecols=[kol])[kol].max()))
    return mx, mx <= GRANITSA


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--vyhod", required=True)
    ap.add_argument("--daty", action="store_true")
    a = ap.parse_args()
    kesh = Kesh(a.vyhod)
    if a.daty:
        mx, ok = kontrol_dat(kesh, ROOT / "docs/plany/diap/tables")
        print(f"макс. дата кэша и выходов: {mx}; ≤ 2026-02-03: {ok}")
        return 0 if ok else 1
    daily = R.chitat_ohlcv()
    K.dv.warmup()
    r30, _ = kontrol_30(kesh, daily)
    print(f"30 случайных рядов: max разность {r30}")
    ra, kl, ns = kontrol_ansambli(kesh)
    print(f"ансамбли V0 и V1 (2022–2025): max разность {ra}; ключей {kl}; строк позиций {ns}")
    return 0 if r30 == 0.0 and ra == 0.0 else 1


if __name__ == "__main__":
    sys.exit(main())
