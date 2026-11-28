"""Р5-VER6: под подписью «HAR-J» в таблицах и рисунках — модель со скачками, а не HAR-RV (толкование (101), (107)).
(1) Тексты таблиц 3.2, 3.3, 3.7, 3.8, 3.9 и CSV рисунков 3.7–3.9: id рядов HAR-J — только роли exact / recommended манифеста с признаками скачков,
    ни один id роли «контроль HAR-RV» не встречается.
(2) По рядам: разность ln F(HAR-J) − ln F(контрольный HAR-RV) регрессируется на ln RVd, ln RVw, ln RVm и ln J_t (столбец jump панели, дата <= t);
    у рядов со скачками коэффициент при ln J значим и R² прибавки заметен; у пары двух HAR-RV (S1 против S2.R1) — нет.
Запуск: python3 -W ignore w7_harj.py"""
import re

import numpy as np
import pandas as pd

import w1_core as C

CTRL_IDS = [v["series_id"] for h in (1, 5, 22) for v in C.FIX[h]["versions"] if v["role"].startswith("extra:контроль HAR-RV")]
HJ_OK = {C.rec(h, "HAR-J")["series_id"] for h in (1, 5, 22)} | {C.exact(h, "HAR-J")["series_id"] for h in (1, 5, 22)}
print("роли «контроль HAR-RV» в манифесте:", CTRL_IDS)
print("допустимые id под подписью HAR-J (recommended / exact):", sorted(HJ_OK))
files = [C.TAB / f"TAB_ITOG_3.{i}.{e}" for i in (2, 3, 7, 8, 9) for e in ("csv", "md")] + [C.FIG / f"FIG_ITOG_3.{i}.csv" for i in (7, 8, 9)]
hit_ctrl = hit_ok = 0
for p in files:
    s = p.read_text(encoding="utf-8")
    # HAR-RV-контроли не должны упоминаться как id ряда вообще (id в манифесте уникальны: «T1U.K6x0», «T1S.S1», «T1S2.R1», «T1-U5-K6x0»)
    for i in CTRL_IDS:
        n = len(re.findall(re.escape(i) + r"(?![\w.])", s))
        if n:
            hit_ctrl += n
            print("   ВСТРЕЧАЕТСЯ контроль HAR-RV", i, "в", p.name, n)
    for i in HJ_OK:
        hit_ok += len(re.findall(re.escape(i) + r"(?![\w.])", s))
print(f"(1) файлов {len(files)}; упоминаний допустимых id HAR-J: {hit_ok}; упоминаний id «контроль HAR-RV»: {hit_ctrl}")

# (2) разность рядов и скачки
P = pd.read_parquet(C.R / "moex_volatility/data/features/features_all.parquet", columns=["date", "ticker", "rv", "jump"],
                    filters=[("date", "<", pd.Timestamp("2026-03-01"))])
P["date"] = pd.to_datetime(P["date"])
P = P[P.ticker.isin(C.TK)].sort_values(["ticker", "date"]).reset_index(drop=True)
g = P.groupby("ticker").rv
P["x_d"] = np.log(P.rv.clip(lower=1e-10))
P["x_w"] = np.log(g.transform(lambda s: s.rolling(5).mean()).clip(lower=1e-10))
P["x_m"] = np.log(g.transform(lambda s: s.rolling(22).mean()).clip(lower=1e-10))
P["x_j"] = np.log(P["jump"].clip(lower=1e-10))
P = P.dropna(subset=["x_w", "x_m"])


def one(a, b):
    """a, b — id версий (h, series_id, kl)."""
    fa = C.load_ver(C.ver(*a))
    fb = C.load_ver(C.ver(*b))
    da = fa[0].assign(fa_=np.mean(fa[1], axis=0))[["date", "ticker", "fa_"]]
    db = fb[0].assign(fb_=np.mean(fb[1], axis=0))[["date", "ticker", "fb_"]]
    m = da.merge(db, on=["date", "ticker"]).merge(P[["date", "ticker", "x_d", "x_w", "x_m", "x_j"]], on=["date", "ticker"])
    m = m[(m.date >= C.BEG) & (m.date <= C.END)]
    y = np.log(m.fa_ / m.fb_).to_numpy()
    X0 = np.column_stack([np.ones(len(m)), m.x_d, m.x_w, m.x_m])
    X1 = np.column_stack([X0, m.x_j])
    r0 = y - X0 @ np.linalg.lstsq(X0, y, rcond=None)[0]
    be = np.linalg.lstsq(X1, y, rcond=None)[0]
    r1 = y - X1 @ be
    s2 = r1 @ r1 / (len(y) - 5)
    se = np.sqrt(s2 * np.linalg.inv(X1.T @ X1)[4, 4])
    return len(y), float(np.abs(y).mean()), float(y.std()), be[4], be[4] / se, 1 - (r1 @ r1) / (r0 @ r0)


print("(2) ln F(A) − ln F(B) на [1, ln RVd, ln RVw, ln RVm] и ln J: n, среднее |Δ|, sd(Δ), коэффициент при ln J, t, прирост R² от ln J")
pairs = [
    ("h1 HAR-J рекомендованная T1S4.h1.R1  против HAR-RV T1S.S1", (1, "T1S4.h1.R1", "KL1"), (1, "T1S.S1", "KL1")),
    ("h1 HAR-J рекомендованная T1S4.h1.R1  против HAR-RV T1S2.R1", (1, "T1S4.h1.R1", "KL1"), (1, "T1S2.R1", "KL1")),
    ("h1 HAR-J точная FINAL KL1            против HAR-RV T1S.S1", (1, "T1-FULL-FINAL", "KL1"), (1, "T1S.S1", "KL1")),
    ("h1 КОНТРОЛЬ: HAR-RV T1S.S1           против HAR-RV T1S2.R1", (1, "T1S.S1", "KL1"), (1, "T1S2.R1", "KL1")),
    ("h5 HAR-J рекомендованная T1S4.h5.Cjfe против HAR-RV K6x0", (5, "T1S4.h5.Cjfe", "KL1"), (5, "T1-U5-K6x0", "KL1")),
    ("h5 HAR-J точная FINAL KL1             против HAR-RV K6x0", (5, "T1-FULL-FINAL", "KL1"), (5, "T1-U5-K6x0", "KL1")),
]
for name, a, b in pairs:
    n, mad, sd, be, t, dr2 = one(a, b)
    print(f"   {name}: n {n}, |Δ| {mad:.4f}, sd {sd:.4f}, γ(ln J) {be:+.4f}, t {t:+.1f}, ΔR² {dr2:.3f}")
