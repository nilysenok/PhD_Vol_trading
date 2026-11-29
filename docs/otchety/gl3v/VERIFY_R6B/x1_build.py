"""Р5-VER6B: пересчёт из рядов для таблиц 3.1, 3.4, 3.5, 3.6 и рисунков 3.1, 3.2, 3.4, 3.5, 3.6.
Ядро — VERIFY_R6/w1_core.py (свои функции; модули tab3, fig4, stat, svod не импортируются; роли — прямо из FIX/FIX_h*.json).
Даны: срез 2019 (даты 2019-01-01 … 2019-12-31, rv > 0) рекомендованной и точной версий; М17 full на общих ключах семи рядов и на своих ключах точной версии.
Результат -> x1_result.pkl. Запуск: python3 -W ignore x1_build.py"""
import pickle
import sys
from pathlib import Path

import numpy as np

H = Path(__file__).resolve().parent
sys.path.insert(0, str(H.parent / "VERIFY_R6"))
import w1_core as C  # noqa: E402

MODELS = ["HAR-J", "XGBoost", "LightGBM", "GJR-GARCH", "LSTM", "GRU"]


def get(model, h):
    if model in C.M7N:
        return C.load_m7(model, h)
    return C.load_ver(C.rec(h, model))


def hyb19(h):
    """Гибрид в тесте 2019: h1 — ряд T2019.HYB.d1_h1 (f_s0); h5, h22 — резерв (рекомендованные HAR-C, LightGBM)."""
    if h == 1:
        d = C.rd("data/regen/gl3v/T2019/T2019.HYB.d1_h1.parquet")
        return d[["date", "ticker", "rv"]].reset_index(drop=True), [d["f_s0"].to_numpy()]
    return C.load_ver(C.rec(5, "HAR-C")) if h == 5 else C.load_ver(C.rec(22, "LightGBM"))


def slice19(b, fs):
    y = b.rv.to_numpy()
    q = np.mean([y / f - np.log(y / f) - 1 for f in fs], axis=0)
    d = b.assign(q=q)
    d = d[(d.date >= "2019-01-01") & (d.date <= "2019-12-31") & (d.rv > 0)]
    assert not d.duplicated(["date", "ticker"]).any()
    return float(d.groupby("ticker").q.mean().mean()), len(d), d.ticker.nunique()


if __name__ == "__main__":
    s19, full = {}, {}
    for h in (1, 5, 22):
        fr = {}
        for m in MODELS + ["Гибрид"]:
            b, fs = hyb19(h) if m == "Гибрид" else get(m, h)
            s19[(m, h)] = slice19(b, fs)
            if m == "Гибрид":   # для полной М17 (таблица 3.6) — ряд full, а не срез 2019
                b, fs = C.load_hyb(h)
            fr[m] = C.loss_frame(b, fs)
        keys = C.common_keys(list(fr.values()))
        C.check_rv(list(fr.values()), keys)
        print(f"h={h}: общих ключей {len(keys)}")
        for m, own in fr.items():
            f = C.restrict(own, keys)
            full[(m, h)] = dict(m17=C.m17(f), n=len(f), own_m17=C.m17(own), own_n=len(own))
        for m in ("HAR-J", "XGBoost", "LightGBM"):
            v = C.exact(h, m)
            b, fs = C.load_ver(v)
            s19[(m + "-exact", h)] = slice19(b, fs)
            fe = C.loss_frame(b, fs)
            full[(m + "-exact", h)] = dict(m17=C.m17(fe), n=len(fe), sid=v["series_id"], kl=v["kl"])
        # гибрид: точная колонка таблицы 3.5 — то же, что рекомендованная
        print("   версии:", {m: C.rec(h, m)["series_id"] + "/" + C.rec(h, m)["kl"] for m in ("HAR-J", "XGBoost", "LightGBM")},
              {m + "-exact": C.exact(h, m)["series_id"] for m in ("HAR-J", "XGBoost", "LightGBM")})
    print("срез 2019 (n, бумаг):", sorted({(v[1], v[2]) for v in s19.values()}))
    for k, v in sorted(s19.items(), key=lambda kv: (kv[0][1], kv[0][0])):
        print(f"  {k[0]:16s} h{k[1]:<2d} {v[0]:.6f}")
    pickle.dump((s19, full), open(H / "x1_result.pkl", "wb"))
