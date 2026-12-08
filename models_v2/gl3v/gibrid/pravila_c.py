"""Правила калибровки C1–C4 и C-мета (Z05, лист К, карточка К03): множитель уровня к прогнозу основы A2, оценённый шагом вперёд.

Основа — A2 (равные веса в логарифмах трёх базовых компонент). Множитель m — QLIKE-оптимальный на наборе строк: среднее rv/f; стягивание
m̂ = 1 + n/(n + k)·(m − 1). На дату d в оценку входят только строки с `tp` ≤ d (`smes.chislo_izvestnyh` — единственное место решения «известно»)
и признаки, известные на d. Правила: C1 (по бумаге, окна 66/252/расширяющееся, два вида), C2 (ячейка состояния), C3 (непрерывный, ридж-QLIKE,
пересчёт 1 января), C4 (границы по RV бумаги за 252 известные строки). C-мета — раз в месяц вариант с наименьшим прошлым М17; до 126 дат — A2.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import metr, smes
from .pravila_a import vybor_meta
from .smes import MIN_ISTORIYA, Ryad

META = "C_meta"
K_C1, K_C2 = 50.0, 200.0
USECH = 10.0  # усечение rv/f сверху в C1 («усечённый» вид)
OKNA_C1 = (66, 252, None)
RIDGE = 1.0  # штраф на стандартизованные признаки C3 при сумме (не среднем) потерь строк
OKNO_C4 = 252
C4 = (("C4_1_1", 1.0, 1.0), ("C4_0.5_2", 0.5, 2.0))
PRIZNAKI_C3 = ("s_ur22", "s_ur252", "s_rynok_otkl", "s_skachok_flag", "vyh_d", "vyh_tp", "s_razbros")
KOLONKI = ("ticker", "date", "tp", "rv", "f_harj", "f_lgbm", "f_xgb") + PRIZNAKI_C3


def styagivanie(m, n, k):
    """m̂ = 1 + n/(n + k)·(m − 1); без известных строк (n = 0) — 1."""
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(n > 0, 1.0 + n / (n + k) * (m - 1.0), 1.0)


def poryadok_tp(R: Ryad):
    """Строки панели по возрастанию tp (ничьи — бумага, дата) и число известных строк на каждую дату календаря: строки order[:cnt[j]] известны на D[j]."""
    order = np.lexsort((R.dj, R.ti, R.tp))
    return order, smes.chislo_izvestnyh(R.tp[order], R.D)


def mnozhiteli_c1(R: Ryad, r) -> dict:
    """C1: имя → (m̂ (T, nt), число строк (T, nt)); последние W известных строк бумаги, k = 50; два вида — простое среднее rv/f и усечённое сверху на 10."""
    cs = R.kumsumma(np.column_stack([r, np.minimum(r, USECH)]))
    out = {}
    for W in OKNA_C1:
        sredn, chislo = R.okno_srednie(cs, np.arange(R.T), W)
        for v, vid in enumerate(("prost", "usech")):
            out[f"C1_W{'exp' if W is None else W}_{vid}"] = (styagivanie(sredn[..., v], chislo, K_C1), chislo)
    return out


def imya_yachejki(c: int) -> str:
    return f"vyh{c // 6}_terc{(c // 2) % 3}_skachok{c % 2}"


def yachejki(vyh, rynok, flag, q1, q2):
    """Номер ячейки 0…11 = выходной день цели × треть отклонения рынка (границы q1, q2) × флаг скачка; строки с неизвестным признаком — −1."""
    with np.errstate(invalid="ignore"):
        ok = np.isfinite(vyh) & np.isfinite(rynok) & np.isfinite(flag)
        c = (np.nan_to_num(vyh) > 0.5) * 6 + ((rynok > q1).astype(int) + (rynok > q2)) * 2 + (np.nan_to_num(flag) > 0.5)
    return np.where(ok, c, -1)


def vyborka_granic(rynok, order, nj):
    """Значения s_rynok_otkl по известным строкам (первые nj по tp): по ним — границы третей."""
    return rynok[order[:nj]]


def mnozhiteli_c2(R: Ryad, r, vyh, rynok, flag, k=K_C2):
    """C2: множитель на строку (n,) и таблица (j0, m̂ (12,), n (12,)) на первый день месяца. Границы третей — квантили 1/3, 2/3 s_rynok_otkl по известным строкам первого дня месяца."""
    order, cnt = poryadok_tp(R)
    rowm0 = R.m0[R.dj]
    out, tab = np.ones(len(r)), []
    for j0 in np.unique(R.m0):
        x = vyborka_granic(rynok, order, cnt[j0])
        x = x[np.isfinite(x)]
        if len(x) == 0:
            continue
        q1, q2 = np.quantile(x, [1 / 3, 2 / 3])
        cell = yachejki(vyh, rynok, flag, q1, q2)
        js = np.flatnonzero(R.m0 == j0)
        last = int(cnt[js].max())
        ic = cell[order[:last]]
        hot = np.zeros((last + 1, 12))
        v = np.flatnonzero(ic >= 0)
        hot[1:][v, ic[v]] = 1.0
        S = np.cumsum(hot * np.r_[0.0, r[order[:last]]][:, None], axis=0)
        N = np.cumsum(hot, axis=0)
        n, s = N[cnt[js]], S[cnt[js]]
        with np.errstate(invalid="ignore", divide="ignore"):
            mh = styagivanie(s / n, n, k)
        rows = np.flatnonzero(rowm0 == j0)
        c = cell[rows]
        out[rows] = np.where(c >= 0, mh[R.dj[rows] - js[0], np.maximum(c, 0)], 1.0)
        tab.append((int(j0), mh[0], n[0]))
    return out, tab


def minimum_c3(Z, r, lam=RIDGE, iters=60):
    """Минимум Σ[r·e^(−η) + η] + lam·Σβ², η = β0 + Z·β (метод Ньютона с делением шага); β0 не штрафуется. Возвращает (β0, β)."""
    n, p = Z.shape
    A = np.column_stack([np.ones(n), Z])
    pen = np.r_[0.0, np.full(p, lam)]
    b = np.zeros(p + 1)
    b[0] = np.log(r.mean())

    def cel(b):
        eta = np.einsum("ij,j->i", A, b)
        return float((r * np.exp(-eta) + eta).sum() + (pen * b * b).sum())

    for _ in range(iters):
        eta = np.einsum("ij,j->i", A, b)
        w = r * np.exp(-eta)
        g = np.einsum("ij,i->j", A, 1.0 - w) + 2.0 * pen * b
        H = np.einsum("ij,i,ik->jk", A, w, A) + 2.0 * np.diag(pen)
        step = np.linalg.solve(H, g)
        t, c0 = 1.0, cel(b)
        while t > 1e-10 and cel(b - t * step) > c0:
            t /= 2
        b = b - t * step
        if np.abs(t * step).max() < 1e-11:
            break
    return float(b[0]), b[1:].copy()


def mnozhiteli_c3(R: Ryad, r, X):
    """C3: множитель exp(β0 + β·z) на строку (n,) и таблица (дата 1 января, β0, β, n). Пересчёт в первый день года по известным строкам; до 126 известных дат множитель 1; строки с неизвестным признаком — 1."""
    order, cnt = poryadok_tp(R)
    god = pd.DatetimeIndex(R.D).year.to_numpy()
    fin = np.isfinite(X).all(axis=1)
    out, tab = np.ones(len(r)), []
    for y in np.unique(god):
        j0 = int(np.flatnonzero(god == y)[0])
        kn = order[: cnt[j0]]
        kn = kn[fin[kn]]
        if R.nk[j0] < MIN_ISTORIYA or len(kn) == 0:
            continue
        mu, sd = X[kn].mean(axis=0), X[kn].std(axis=0)
        sd = np.where(sd > 0, sd, 1.0)
        b0, beta = minimum_c3((X[kn] - mu) / sd, r[kn])
        rows = np.flatnonzero((god[R.dj] == y) & fin)
        out[rows] = np.exp(b0 + np.einsum("ij,j->i", (X[rows] - mu) / sd, beta))
        tab.append((j0, b0, beta, len(kn)))
    return out, tab


def granicy_c4(R: Ryad, W=OKNO_C4):
    """Минимум и максимум rv бумаги по последним W известным строкам (tp ≤ d) на каждую дату: (T, nt), NaN — известных строк нет."""
    lo, hi = np.full((R.T, R.nt), np.nan), np.full((R.T, R.nt), np.nan)
    for i, (a, b) in enumerate(R.sl):
        s = pd.Series(R.rv[a:b])
        mn, mx = s.rolling(W, min_periods=1).min().to_numpy(), s.rolling(W, min_periods=1).max().to_numpy()
        k = R.k[:, i]
        ok = k > 0
        lo[ok, i], hi[ok, i] = mn[k[ok] - 1], mx[k[ok] - 1]
    return lo, hi


def primenit_c4(f, lo, hi, a, b):
    """f ∈ [a·min, b·max]; границ нет (NaN) — прогноз без изменений."""
    return np.where(np.isnan(lo), f, np.minimum(np.maximum(f, a * lo), b * hi))


@dataclass
class Itog:
    R: Ryad
    imena: list
    F: np.ndarray  # прогнозы вариантов (n, 27)
    M: dict  # основа → множитель на строку (n,)
    f_meta: np.ndarray
    vybor: np.ndarray  # номер варианта по датам календаря
    sel: dict
    m17: dict
    tab: dict  # справочные таблицы множителей: c1, c2, c3

    def panel(self) -> pd.DataFrame:
        """Строки панели со столбцами f_<вариант> и f_C_meta."""
        cols = {f"f_{p}": self.F[:, q] for q, p in enumerate(self.imena)}
        cols[f"f_{META}"] = self.f_meta
        d = self.R.df.copy()
        d["god"] = d["date"].dt.year
        return pd.concat([d, pd.DataFrame(cols, index=d.index)], axis=1)


def schitat(df: pd.DataFrame) -> Itog:
    """Девять основ (A2, C1 ×6, C2, C3) × {без C4, две границы} = 27 вариантов и C-мета на строках `df` (колонки `KOLONKI`; один прогон по календарю панели)."""
    R = Ryad(df)
    f0 = np.exp(R.LF.mean(axis=1))
    r = R.rv / f0
    X = R.df[list(PRIZNAKI_C3)].to_numpy(float)
    col = lambda c: R.df[c].to_numpy(float)  # noqa: E731
    M = {"A2": np.ones(len(r))}
    c1 = mnozhiteli_c1(R, r)
    M.update({k: m[R.dj, R.ti] for k, (m, _) in c1.items()})
    M["C2"], t2 = mnozhiteli_c2(R, r, col("vyh_tp"), col("s_rynok_otkl"), col("s_skachok_flag"))
    M["C3"], t3 = mnozhiteli_c3(R, r, X)
    lo, hi = granicy_c4(R)
    LO, HI = lo[R.dj, R.ti], hi[R.dj, R.ti]
    imena, cols = [], []
    for k, m in M.items():
        f1 = f0 * m
        imena.append(k)
        cols.append(f1)
        for sufiks, a, b in C4:
            imena.append(f"{k}_{sufiks}")
            cols.append(primenit_c4(f1, LO, HI, a, b))
    F = np.column_stack(cols)
    vyb, sel, m17 = vybor_meta(R, metr.qlike(F, R.rv[:, None]), imena)
    f_meta = F[np.arange(len(F)), vyb[R.dj]]
    return Itog(R, imena, F, M, f_meta, vyb, sel, m17, dict(c1=c1, c2=t2, c3=t3))


def proverka_utechki(df: pd.DataFrame, daty) -> dict:
    """Подмена всех rv со строк tp > d и всех признаков состояния со строк date > d: множители, прогнозы всех вариантов и выбор C-меты на датах ≤ d не должны измениться (макс. |Δ|)."""
    a = schitat(df)
    out = {"mnozh": 0.0, "prognoz": 0.0, "meta": 0}
    for d in daty:
        d = np.datetime64(pd.Timestamp(d))
        d2 = df.copy()
        d2[list(PRIZNAKI_C3)] = d2[list(PRIZNAKI_C3)].astype(float)
        m = d2["tp"].to_numpy("datetime64[ns]") > d
        d2.loc[m, "rv"] = d2.loc[m, "rv"] * 3.7 + 0.01
        pozzhe = d2["date"].to_numpy("datetime64[ns]") > d
        d2.loc[pozzhe, list(PRIZNAKI_C3)] = d2.loc[pozzhe, list(PRIZNAKI_C3)] * 3.7 + 0.5
        b = schitat(d2)
        j = int(np.searchsorted(a.R.D, d, side="right")) - 1
        ok = a.R.dj <= j
        out["prognoz"] = max(out["prognoz"], float(np.abs(a.F[ok] - b.F[ok]).max()), float(np.abs(a.f_meta[ok] - b.f_meta[ok]).max()))
        out["mnozh"] = max(out["mnozh"], max(float(np.abs(a.M[k][ok] - b.M[k][ok]).max()) for k in a.M))
        out["meta"] += int((a.vybor[: j + 1] != b.vybor[: j + 1]).sum())
    return out
