"""M1, часть 1: кэш позиций всех конфигураций подхода A (S5, S6) на всей истории 09.06.2014…03.02.2026.

Конфигурация = (сигнальная точка, точка управления позицией, точка слоя исполнения): полное декартово
произведение ступеней исходного кода (legacy_c22a4b3/strategies_walkforward_v4_1.py:189-333, 410-526).
Позиции считают функции исходного кода без изменений: v41._run_s5_bt / _run_s6_bt (end_idx = n, непрерывный ход
от WARMUP) и strategies_walkforward_v4.execution_layer. Номер конфигурации = (i_sig·N_rm + i_rm)·N_exec + i_exec.
Хранение: на (стратегию, бумагу) — pos_<S>_<T>.npy (int8, уникальные ряды позиций) и idx_<S>_<T>.npy (int32,
номер конфигурации → строка pos); одинаковые ряды хранятся один раз. ryad_<T>.npy — (3, n): дата (дней от 1970),
close, log_ret[t] = ln(C[t+1]/C[t]) (последний бар 0, как в V41:1166-1167).
Запуск: python3 scripts/diap/m_kesh.py --vyhod docs/plany/diap/vyhod/m [--processy 4]
"""
import argparse
import hashlib
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

import l3_proverka as pr  # noqa: E402
import l7_raschet as R  # noqa: E402
import l7_varianty as L  # noqa: E402

v41, dv = L.v41, L.dv
STRATEGII = ("S5", "S6")
KOD = ["scripts/diap/m_kesh.py", "scripts/diap/l7_varianty.py", "scripts/diap/l7_raschet.py",
       "scripts/diap/l3_dvizhok.py", "scripts/diap/l3_proverka.py"] + \
      [f"scripts/diap/legacy_c22a4b3/{f}" for f in pr.LEGACY]
_G = {}


def setki(strat):
    """(сигнальные точки, точки управления позицией, точки слоя исполнения) — порядок как в approach_a_*_v41."""
    ex = v41.expand_grid(v41.EXEC_GRID_DAILY)
    if strat == "S5":
        sig = v41.expand_grid(v41.S5_SIG_DAILY)
        rm = [dict(r, _rm_type="pivot") for r in v41.expand_grid(v41.S5_RM_PIVOT_DAILY)]
        rm += [dict(r, _rm_type="atr") for r in v41.expand_grid(v41.S5_RM_ATR_DAILY)]
    else:
        sig = v41.expand_grid(v41.S6D_SIG)
        rm = [dict(r, _rm_type="atr") for r in v41.expand_grid(v41.S6_RM_ATR_DAILY)]
        rm += [dict(r, _rm_type="vwap") for r in v41.expand_grid(v41.S6_RM_VWAP_DAILY)]
    return sig, rm, ex


def chislo_konfig(strat):
    sig, rm, ex = setki(strat)
    return len(sig) * len(rm) * len(ex)


def _dig(a):
    return hashlib.blake2b(a.tobytes(), digest_size=12).digest()


def _kak_int8(pe):
    """Позиция исполнения → int8; значение вне {-1, 0, 1} — ошибка, а не округление."""
    p8 = pe.astype(np.int8)
    if not np.array_equal(p8.astype(np.float64), pe):
        raise ValueError("позиция исполнения не из {-1, 0, 1}")
    return p8


def _s5_signal(d, sp, kesh_piv):
    pk = (sp["pivot_period"], sp["pivot_type"])
    P, S1, S2, R1, R2 = d["pc"][pk]
    if pk not in kesh_piv:
        span = np.abs(R1 - S1)
        dist = np.minimum(np.abs(d["close"] - S1), np.abs(d["close"] - R1))
        span_s = np.where(np.isnan(span) | (span < 1e-12), 1e-12, span)  # V41:233-240
        strength = np.minimum(np.where(np.isnan(dist), 0.0, dist) / span_s, 1.0)
        kesh_piv[pk] = (v41.precompute_pivot_base_distances(P, S1, S2, R1, R2), strength)
    sig, ex = v41.gen_s5_signals_v2(d["close"], d["ind"], P, S1, R1, sp["filter_set"])
    return sig, ex, kesh_piv[pk][0], kesh_piv[pk][1], pk


def _s6_signal(d, sp):
    w = sp["vwap_window"]
    vwap, dev = d["vc"][w]
    dba = d["db"] if sp["dir_bias"] == "ON" else None
    sig, ex = v41.gen_s6_signals_v2(d["close"], d["ind"], vwap, dev, sp["dev_mult"], sp["filter_set"], dba)
    strength = np.minimum(np.abs(d["close"] - np.where(np.isnan(vwap), d["close"], vwap))
                          / (2.0 * np.maximum(dev, 1e-12)), 1.0)  # V41:466-469
    return sig, ex, (vwap, dev), strength, w


def _pozicii_raw(strat, d, rm, sig, ex, ctx, n):
    a = (rm, sig, ex, d["close"], d["high"], d["low"], d["ind"])
    if strat == "S5":
        return v41._run_s5_bt(*a, ctx, n)
    return v41._run_s6_bt(*a, ctx[0], ctx[1], n)


def postroit(strat, ticker, daily):
    """(уникальные ряды int8, индекс конфигурации int32, число сырых рядов, число вызовов слоя исполнения)."""
    d = L.podgotovka(ticker, daily)
    n = d["n"]
    sig_g, rm_g, ex_g = setki(strat)
    nrm, nex = len(rm_g), len(ex_g)
    total = len(sig_g) * nrm * nex
    pos = np.empty((total, n), dtype=np.int8)  # верхняя оценка; обрезается после
    index = np.empty(total, dtype=np.int32)
    rows, kesh_piv, exec_kesh, vyzovov = {}, {}, {}, 0
    for si, sp in enumerate(sig_g):
        sig, ex, ctx, strength, skey = _s5_signal(d, sp, kesh_piv) if strat == "S5" else _s6_signal(d, sp)
        for ri, rm in enumerate(rm_g):
            raw = _pozicii_raw(strat, d, rm, sig, ex, ctx, n)
            key = (skey, _dig(raw))
            ids = exec_kesh.get(key)
            if ids is None:
                ids = []
                for ep in ex_g:
                    pe = _kak_int8(v41.execution_layer(raw, strength, ep["consec_entry"], ep["min_hold"],
                                                       ep["cooldown_bars"], ep["min_strength"]))
                    dg = _dig(pe)
                    if dg not in rows:
                        pos[len(rows)] = pe
                        rows[dg] = len(rows)
                    ids.append(rows[dg])
                exec_kesh[key] = ids
                vyzovov += nex
            base = (si * nrm + ri) * nex
            index[base:base + nex] = ids
    return pos[:len(rows)], index, len(exec_kesh), vyzovov


def ryad_bumagi(ticker, daily):
    d = L.podgotovka(ticker, daily)
    dni = (d["dates"].values.astype("datetime64[D]") - np.datetime64("1970-01-01")).astype(np.int64)
    return np.vstack([dni.astype(np.float64), d["close"], d["log_ret"]])


def _init():
    _G["daily"] = R.chitat_ohlcv()
    dv.warmup()


def _sha_fajla(p):
    return pr.sha256(p)


def _rabotnik(zadanie):
    strat, ticker, vyhod = zadanie
    t0 = time.time()
    pos, index, nraw, nex = postroit(strat, ticker, _G["daily"])
    vyhod = Path(vyhod)
    np.save(vyhod / f"pos_{strat}_{ticker}.npy", pos)
    np.save(vyhod / f"idx_{strat}_{ticker}.npy", index)
    info = {"strategiya": strat, "ticker": ticker, "konfiguracij": int(len(index)), "unikalnyh_ryadov": int(len(pos)),
            "syryh_unikalnyh_s_siloj": nraw, "vyzovov_sloya_ispolneniya": nex, "bar": int(pos.shape[1]),
            "sha256_pos": _sha_fajla(vyhod / f"pos_{strat}_{ticker}.npy"),
            "sha256_idx": _sha_fajla(vyhod / f"idx_{strat}_{ticker}.npy")}
    return info, time.time() - t0


def sobrat(vyhod, processy):
    daily = R.chitat_ohlcv()  # отказ (OtkazVhoda) при датах после 03.02.2026 — до запуска процессов
    vyhod = Path(vyhod)
    vyhod.mkdir(parents=True, exist_ok=True)
    tikery = dv.tickers()
    for t in tikery:
        np.save(vyhod / f"ryad_{t}.npy", ryad_bumagi(t, daily))
    zadaniya = [(s, t, str(vyhod)) for s in STRATEGII for t in tikery]
    infos, vremya = [], {}
    with mp.get_context("spawn").Pool(processy, _init) as pool:
        for info, dt in pool.imap_unordered(_rabotnik, zadaniya):
            infos.append(info)
            vremya[f"{info['strategiya']}_{info['ticker']}"] = round(dt, 1)
            print(f"  {info['strategiya']} {info['ticker']}: {dt:.0f} с, уник. {info['unikalnyh_ryadov']} из "
                  f"{info['konfiguracij']}", flush=True)
    infos.sort(key=lambda x: (x["strategiya"], x["ticker"]))
    manifest = {"max_data": str(daily["date"].max().date()), "granitsa_dat": str(pr.POSLEDNYAYA_DATA.date()),
                "sha256_ohlcv": pr.sha256(pr.OHLCV),
                "sha256_kod": {k: pr.sha256(pr.ROOT / k) for k in KOD},
                "sha256_ryady": {t: pr.sha256(vyhod / f"ryad_{t}.npy") for t in tikery},
                "konfiguracij_na_bumagu": {s: chislo_konfig(s) for s in STRATEGII}, "ryady": infos}
    (vyhod / "manifest.json").write_text(json.dumps(manifest, indent=1, sort_keys=True, ensure_ascii=False) + "\n")
    (vyhod / "vremya_postroeniya.json").write_text(json.dumps(vremya, indent=1, sort_keys=True) + "\n")
    return manifest, vremya


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--vyhod", required=True)
    ap.add_argument("--processy", type=int, default=4)
    a = ap.parse_args()
    t0 = time.time()
    m, _ = sobrat(a.vyhod, a.processy)
    print(f"готово за {time.time() - t0:.0f} с; рядов: {sum(i['unikalnyh_ryadov'] for i in m['ryady'])}")


if __name__ == "__main__":
    main()
