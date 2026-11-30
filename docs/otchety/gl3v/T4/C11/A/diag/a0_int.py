"""C11-A, диагностика А0 (потолок, dev): почему INT цикла 10 не дал прироста к HH½ при +5,71 % диагностики ARH10.

Только чтение сохранённых единиц dev (`c9_common.unit` — сторож t⁺, d ≤ 2021-12-31) и панели dev (`c10_common`, сторож внутри);
full не читается; пишет только stdout. Числа — «потолок / просмотр» (71), не выбор.

Ряды: K — ядро HAR-J FINAL КЛ1; B0c8 — цепочка D1 над LightGBM (B0 цикла 8); LIN — C7 LIN над ядром, восстановлен как
ln LIN = 2·ln HH½ − ln B0c8 (HH½ = ½ ln B0c8 + ½ ln LIN, ARH8 разд. 3); INT, INTl, HG, F1 — ряды цикла 10.
Разделы: (1) М17 по годам; (2) INT против трёх баз (K, LIN, HH½) и подстановка INT вместо LIN в пул; (3) корреляции ошибок
и поправок; (4) INT с опорой HH½ вместо ядра в неактивных годах; (5) точки R и средние G по λ из снимков C10;
(6) коэффициенты INT при ℓ в сырых единицах (переподгонка на пуле t⁺ < 2021-01-01, λ = 0,01 — точка R 2021) против
веса ℓ, неявного в HH½.
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[6]
sys.path.insert(0, str(ROOT / "docs/otchety/gl3v/T4/C9/diag"))
sys.path.insert(0, str(ROOT / "docs/otchety/gl3v/T4/C10/diag"))
import c9_common as C  # noqa: E402  (сторож dev: unit/_guard)

warnings.filterwarnings("ignore", category=RuntimeWarning)
END = pd.Timestamp("2021-12-31")


def _guard(k: pd.DataFrame) -> None:
    if pd.to_datetime(k["tp"]).max() > END or pd.to_datetime(k["date"]).max() > END:
        raise SystemExit("сторож dev: кадр выходит за 2021-12-31")


def load():
    u8, u10 = C.unit("T4C8H1.unit_h1_O.pkl"), C.unit("T4C10H1.unit_h1_O.pkl")
    k8, k10 = u8["key"], u10["key"]
    _guard(k8), _guard(k10)
    if not (k8[["date", "ticker"]].astype(str).equals(k10[["date", "ticker"]].astype(str))):
        raise SystemExit("ключи C8 и C10 различаются")
    if not np.allclose(k8["y"].to_numpy(), k10["y"].to_numpy(), rtol=0, atol=0):
        raise SystemExit("y C8 ≠ y C10")
    s = {n: C.as_ln(u10["series"][n]) for n in ("K", "INT", "INTl", "INTn", "INTp", "HG", "F1", "B0")}
    s["B0c8"] = C.as_ln(u8["series"]["B0"])
    hh8 = C.as_ln(u8["series"]["HH½"])
    if np.nanmax(np.abs(hh8 - s["B0"])) > 1e-12:
        raise SystemExit("HH½ C8 ≠ B0 C10")
    s["HH½"] = s.pop("B0")
    s["LIN"] = 2 * s["HH½"] - s["B0c8"]
    s["√(B0c8·INT)"] = 0.5 * (s["B0c8"] + s["INT"])
    return k10.copy(), k10["y"].to_numpy(), s, u10


def yrs_table(key, y, s, names):
    yr = pd.to_datetime(key["date"]).dt.year.to_numpy()
    print("ряд | " + " | ".join(str(Y) for Y in range(2017, 2022)) + " | dev 2017–21 | 2018–21")
    for n in names:
        l = C.qlike(y, s[n])
        cells = [f"{C.m17(key, l, yr == Y):.4f}" for Y in range(2017, 2022)]
        print(f"{n} | " + " | ".join(cells) + f" | {C.m17(key, l):.4f} | {C.m17(key, l, yr >= 2018):.4f}")


def rows(key, y, s, pairs, mask=None, tag=""):
    km = key if mask is None else key[mask].reset_index(drop=True)
    ym = y if mask is None else y[mask]
    for a, b in pairs:
        va, vb = (s[a], s[b]) if mask is None else (s[a][mask], s[b][mask])
        r = C.row(km, ym, vb, va, 1, a, b)
        print(f"{tag}{a} к {b}: М17 {r['m17']:.5f} / {r['m17_base']:.5f}, Δ {r['adv_pct']:+.2f} %, SE {r['se_pct']}, MDE {r['mde_pct']}, "
              f"p {r['p']}, лет лучше {r['years_better']}, худший год {r['worst']:+.2f} %, бумаг {r['tickers']}; годы {r['years']}")


def corr_block(key, y, s):
    ly = np.log(y)
    e = {n: ly - s[n] for n in ("K", "LIN", "B0c8", "HH½", "INT", "HG")}
    tk = key["ticker"].to_numpy()

    def dm(v):
        return v - pd.Series(v).groupby(tk).transform("mean").to_numpy()
    print("корреляция ошибок ln(y/F) после вычета среднего бумаги:")
    for a, b in (("INT", "LIN"), ("INT", "B0c8"), ("INT", "HH½"), ("LIN", "B0c8"), ("INT", "HG"), ("HG", "HH½")):
        print(f"  {a}–{b}: {np.corrcoef(dm(e[a]), dm(e[b]))[0, 1]:.4f}")
    gK = {n: s[n] - s["K"] for n in ("INT", "LIN", "B0c8", "HH½")}
    act = pd.to_datetime(key["date"]).dt.year.to_numpy() >= 2018
    print("поправки к ядру (ln F − ln K), 2018–2021:")
    for a, b in (("INT", "LIN"), ("INT", "HH½"), ("INT", "B0c8"), ("LIN", "B0c8")):
        print(f"  corr {a}–{b}: {np.corrcoef(gK[a][act], gK[b][act])[0, 1]:.4f}")
    x, z = gK["INT"][act], gK["HH½"][act]
    beta = float(np.dot(x - x.mean(), z - z.mean()) / np.dot(x - x.mean(), x - x.mean()))
    r2 = np.corrcoef(x, z)[0, 1] ** 2
    print(f"  регрессия (HH½ − K) на (INT − K): наклон {beta:.3f}, R² {r2:.3f}; sd(INT − K) {x.std():.4f}, sd(HH½ − K) {z.std():.4f}, "
          f"sd(LIN − K) {gK['LIN'][act].std():.4f}")


def fallback(key, y, s, u10):
    sn = u10["snaps"]["INT"]
    yr = pd.to_datetime(key["date"]).dt.year.to_numpy()
    print("снимки R INT: год, активен, дат пула, точка λ, блоков выиграно, средний G по λ (минус — выигрыш):")
    for _, r in sn.iterrows():
        print(f"  {int(r['year'])} | {bool(r['active'])} | {r['n_dates']} | {r['point']} | {r.get('won', '')} | {r['g_mean']}")
    v = s["INT"].copy()
    weak = [int(r["year"]) for _, r in sn.iterrows() if (not r["active"]) or float(r["point"]) in (0.0, 10.0)]
    m = np.isin(yr, weak)
    v[m] = s["HH½"][m]
    s["INT→HH½ (неакт./λ=10)"] = v
    print(f"годы, где INT ≈ ядро (неактивен или λ = 10): {weak}")


def coef_ell():
    import c10_common as K
    import e1_resid as E1
    m, _, hy = E1.frame(1)
    K.guard(m)
    y, lk = m["y"].to_numpy(), m["lk"].to_numpy()
    cols = ["ellL", "ellX", "r1", "r5", "r22", "rn1", "rn5", "rn22", "vol22", "vol250", "neg_sh", "morn_sh", "even_sh", "bv_rv",
            "rskew", "e", "e5", "e22", "z2", "z3", "xD", "xWs", "lg"]
    X = m[cols].to_numpy(float)
    tk = m["ticker"].to_numpy()
    pool = m["tp"].to_numpy() < np.datetime64("2021-01-01")
    st = E1.std_fit(X, tk, pool)
    Z = E1.std_apply(X, tk, st)
    print("коэффициенты при ℓ: θ стандартизованный → сырой наклон (θ/sd, среднее по бумагам), λ:")
    for lam in (10.0, 1.0, 0.1, 0.01, 0.001):
        b = E1.glm_fit(Z[pool], lk[pool], y[pool], E1.wts(tk[pool]), lam)
        raw = {c: float(np.mean([b[j] / st[t][1][j] for t in st])) for j, c in enumerate(cols[:2])}
        print(f"  λ {lam:g}: θ_ellL {b[0]:+.4f}, θ_ellX {b[1]:+.4f}; сырой ellL {raw['ellL']:+.3f}, ellX {raw['ellX']:+.3f}; "
              f"‖θ‖ {np.linalg.norm(b):.3f}")
    hhK = hy["HH½"] - lk
    ok = pool & np.isfinite(hhK)
    A = np.column_stack([m["ellL"].to_numpy()[ok], m["ellX"].to_numpy()[ok]])
    A = np.nan_to_num(A)
    coef, *_ = np.linalg.lstsq(np.column_stack([A, np.ones(ok.sum())]), hhK[ok], rcond=None)
    print(f"  неявный вес ℓ в HH½ (МНК HH½ − K на ℓ_L, ℓ_X, пул < 2021): ellL {coef[0]:+.3f}, ellX {coef[1]:+.3f}, своб. {coef[2]:+.4f}")


def main():
    key, y, s, u10 = load()
    print(f"кадр dev: {len(key)} строк, t⁺ ≤ {pd.to_datetime(key['tp']).max().date()}")
    fallback(key, y, s, u10)
    print("\n### (1) М17 по годам")
    yrs_table(key, y, s, ["K", "LIN", "B0c8", "HH½", "INT", "INTl", "INTn", "HG", "F1", "√(B0c8·INT)", "INT→HH½ (неакт./λ=10)"])
    print("\n### (2) сравнения, dev 2017–2021")
    rows(key, y, s, [("INT", "K"), ("INT", "LIN"), ("INT", "HH½"), ("√(B0c8·INT)", "HH½"), ("INT→HH½ (неакт./λ=10)", "HH½"),
                     ("HG", "HH½"), ("F1", "HH½"), ("LIN", "K"), ("B0c8", "K"), ("HH½", "K")])
    act = pd.to_datetime(key["date"]).dt.year.to_numpy() >= 2020
    print("\n### (2б) окно 2020–2021 (пул ≥ 757 дат)")
    rows(key, y, s, [("INT", "HH½"), ("HG", "HH½"), ("INT", "HG")], mask=act, tag="[2020–21] ")
    e = pd.to_datetime(key["date"]).dt.year.isin([2018, 2019]).to_numpy()
    rows(key, y, s, [("INT", "HH½"), ("HG", "HH½")], mask=e, tag="[2018–19] ")
    print("\n### (3) корреляции")
    corr_block(key, y, s)
    print("\n### (6) коэффициенты ℓ")
    coef_ell()
    print("OK a0")


if __name__ == "__main__":
    sys.exit(main())
