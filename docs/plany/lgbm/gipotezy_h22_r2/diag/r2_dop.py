"""Дополнение диагностики В4-H22R2: календарь даты цели, линейный стек якорей относительной части, сочетания слоёв. Только dev, обучений нет.

Таблица R8_dop: (1) относительная часть как PIT-регрессия на несколько якорей (шире среза с одним якорем); (2) слой «календарь даты цели»
(день недели t⁺, рабочая суббота, день квартальной и месячной экспирации — известны заранее по календарю торгов); (3) потолок после затухания всплеска;
(4) их сочетания поверх S3 и поверх ансамблей; условие (д) по зёрнам.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import r2_lib as L
import r2_ryady as RY
import r2_skhema as SK

M = L.M
GG = (0.0, 0.5, 1.0)  # сетка доли календарной поправки (0 — без изменения)
NO_MON = ("MON", "M22", "ME22", "MQ22", "MEQ22")


def rel(D: pd.DataFrame, v) -> np.ndarray:
    s = pd.Series(np.log(np.asarray(v, float)), index=D.index)
    return (s - s.groupby(D["date"]).transform("mean")).to_numpy()


def rel_stack(D: pd.DataFrame, C, cols: list, minp: int = 200) -> tuple:
    """Относительная часть = Σ b_k · (относительная часть якоря k); b — МНК в логарифмах по закрытым парам (t⁺ ≤ d), расширяющееся окно; рыночная часть F3 сохраняется.
    Меньше minp закрытых пар — b = (1, 0, …), то есть F3."""
    Z = np.column_stack([rel(D, D[c]) for c in cols])
    y, k = rel(D, D["rv"]), len(cols)
    ZZ = np.concatenate([np.zeros((1, k, k)), np.einsum("ij,ik->ijk", Z, Z)[C.o].cumsum(0)])[C.n]
    Zy = np.concatenate([np.zeros((1, k)), (Z * y[:, None])[C.o].cumsum(0)])[C.n]
    b = np.zeros((len(D), k))
    b[:, 0] = 1.0
    ok = C.n >= minp
    sol = {u: np.linalg.solve(ZZ[np.flatnonzero(C.n == u)[0]], Zy[np.flatnonzero(C.n == u)[0]]) for u in np.unique(C.n[ok])}
    b[ok] = np.array([sol[u] for u in C.n[ok]])
    return np.exp(L.mk_part(D, "f") + (Z * b).sum(1)), b


def cal_cat(d: pd.DatetimeIndex) -> np.ndarray:
    """Категория даты по календарю, известному заранее: рабочая суббота; третий четверг месяца (квартальный / прочий) — день экспирации; иначе день недели."""
    tt = (d.dayofweek == 3) & (d.day >= 15) & (d.day <= 21)
    wd = np.array(["wd" + str(x) for x in d.dayofweek])
    return np.where(d.dayofweek >= 5, "sat", np.where(tt & np.isin(d.month, [3, 6, 9, 12]), "expq", np.where(tt, "expm", wd)))


def cal_coef(D: pd.DataFrame, X: pd.DataFrame) -> np.ndarray:
    """Календарный коэффициент строки: среднее отклонение рыночной ln RV (от среднего 22 предыдущих дат) в датах категории t⁺ минус общее среднее — только по рыночным датам ≤ d.
    Меньше трёх прошлых дат категории — 0. Дата t⁺ берётся из календаря торгов (на dev совпадает с фактической)."""
    xd, dev = X.index.to_numpy("datetime64[ns]"), X["dev"].to_numpy()
    cx, ct = cal_cat(X.index), cal_cat(pd.DatetimeIndex(D["tp"]))
    dd, fin = D["date"].to_numpy("datetime64[ns]"), np.isfinite(dev)
    ca = np.concatenate([[0.0], np.cumsum(dev[fin])])
    pa = np.searchsorted(xd[fin], dd, side="right")
    out = np.zeros(len(D))
    for c in np.unique(ct):
        m = (cx == c) & fin
        cs, pos = np.concatenate([[0.0], np.cumsum(dev[m])]), np.searchsorted(xd[m], dd, side="right")
        v = np.where(pos >= 3, cs[pos] / np.maximum(pos, 1) - ca[pa] / np.maximum(pa, 1), 0.0)
        out[ct == c] = v[ct == c]
    return out


def h_cal(D, C, base: str, coef: np.ndarray, gamma=None) -> tuple:
    b = D[base].to_numpy()
    if gamma is not None:
        return b * np.exp(gamma * coef), np.full(len(D), gamma)
    f, i = L.pit_pick(C, [b * np.exp(g * coef) for g in GG])
    return f, np.array(GG)[i]


def h_cap(D, C, base: str, k: float = 2.0, mem: str = "mk_mx66", lev: str = "mk_L504") -> tuple:
    """Потолок после затухания рыночного всплеска: режим — за mem дат рынок (5 дней) был выше k × L504, а сейчас не выше; в режиме рыночная часть ≤ ln β + lev; β PIT."""
    mk = L.mk_part(D, base)
    fade = ((D[mem] - D["mk_L504"]).to_numpy() > np.log(k)) & ((D["mk_s5"] - D["mk_L504"]).to_numpy() <= np.log(k))
    a = D[lev].to_numpy()
    f, i = L.pit_pick(C, [L.shift_mk(D, base, np.where(fade & np.isfinite(a) & np.isfinite(b), np.minimum(mk, np.log(b) + a), mk)) for b in SK.GB])
    return f, np.array(SK.GB)[i], fade


def seed_files(i: str, D: pd.DataFrame) -> dict:
    return {s: L.read_series(L.T3 + f"{i}.h22.s{s}.parquet", D) for s in M.SEEDS}


def t_dop(D: pd.DataFrame, C, X: pd.DataFrame) -> pd.DataFrame:  # xtask: длинная — линейный перечень строк таблицы
    R = []
    add = lambda *a, **k: R.append(L.row2(C, *a, **k))  # noqa: E731
    g5 = np.nan_to_num(D["g504"].to_numpy(), nan=0.0)
    add("S3 (база)", D["s3"].to_numpy(), "база")
    # (1) стек якорей относительной части
    for cols in (["f", "m252"], ["f", "m252", "g504"], ["f", "m252", "a22"], ["f", "m252", "a66", "g504"], ["f", "m252", "a22", "a66", "g504", "m504"]):
        x, b = rel_stack(D, C, cols)
        k = C.pit(lambda kk: np.maximum(x, kk * g5), M.GK)
        add(f"относительная часть: МНК по якорям {' + '.join(cols)} (PIT) → пол", np.maximum(x, k * g5), "PIT", note="; ".join(f"b[{c}] {L.by_year(b[:, j], D)}" for j, c in enumerate(cols)))
    # (2) календарь даты цели
    coef = cal_coef(D, X)
    ct = cal_cat(pd.DatetimeIndex(D["tp"]))
    cm = pd.Series(coef).groupby(ct).agg(["mean", "size"])
    cnote = "коэффициент (среднее по dev; строк): " + "; ".join(f"{k} {v['mean']:+.3f} ({int(v['size'])})" for k, v in cm.iterrows())
    for g in (0.5, 1.0):
        add(f"календарь даты цели, доля {g} фикс.", h_cal(D, C, "s3", coef, g)[0], "PIT коэф.", note=cnote)
    fc, gg = h_cal(D, C, "s3", coef)
    add("календарь даты цели, доля PIT", fc, "PIT", note=f"доля по годам {L.by_year(gg, D)}; по зёрнам {L.seeds_vs(C, lambda b: h_cal(D, C, b, coef)[0])}")
    only = np.isin(ct, ["sat", "expq"])
    add("календарь: только рабочая суббота и квартальная экспирация, доля 1", D["s3"].to_numpy() * np.exp(np.where(only, coef, 0.0)), "PIT коэф.", note=f"строк с поправкой {int(only.sum())}")
    cats = np.unique(ct)
    perm = dict(zip(cats, np.random.default_rng(0).permutation(cats)))
    mp = pd.Series(coef).groupby(ct).mean()
    add("контроль календаря: коэффициенты категорий переставлены (seed 0)", D["s3"].to_numpy() * np.exp(0.5 * np.array([mp[perm[c]] for c in ct])), "контроль")
    # (3) потолок после затухания всплеска
    fcap, bb, fade = h_cap(D, C, "s3")
    add("потолок после затухания всплеска (k = 2, память 66, уровень L504), β PIT", fcap, "PIT",
        note=f"β по годам {L.by_year(np.where(np.isinf(bb), 9, bb), D)} (9 — без потолка); доля строк в режиме по годам {L.by_year(fade, D)}; по зёрнам {L.seeds_vs(C, lambda b: h_cap(D, C, b)[0])}")
    sh = lambda c: D["date"].map(X[c].shift(252)).to_numpy()  # noqa: E731
    lag = ((sh("mx66") - sh("L504")) > np.log(2.0)) & ((sh("s5") - sh("L504")) <= np.log(2.0))
    mk = L.mk_part(D, "s3")
    fl, _ = L.pit_pick(C, [L.shift_mk(D, "s3", np.where(lag & np.isfinite(b), np.minimum(mk, np.log(b) + D["mk_L504"].to_numpy()), mk)) for b in SK.GB])
    add("контроль потолка: режим затухания, сдвинутый на 252 даты назад", fl, "PIT контроль", note=f"доля строк в режиме {lag.mean():.3f}")
    fa, _ = L.pit_pick(C, [L.shift_mk(D, "s3", np.where(np.isfinite(b), np.minimum(mk, np.log(b) + D["mk_L504"].to_numpy()), mk)) for b in SK.GB])
    add("контроль потолка: без условия режима (всегда)", fa, "PIT контроль")

    # (4) сочетания: S4 = потолок → календарь на произвольной базе
    def s4(base):
        D["_c"] = h_cap(D, C, base)[0]
        return h_cal(D, C, "_c", coef)[0]

    def s4v(v):
        D["_b"] = v
        return s4("_b")
    add("S4: S3 → потолок после затухания → календарь даты цели (всё PIT)", s4("s3"), "PIT", note=f"по зёрнам {L.seeds_vs(C, s4)}")
    D["_k"] = h_cal(D, C, "s3", coef)[0]
    add("обратный порядок: S3 → календарь → потолок", h_cap(D, C, "_k")[0], "PIT")
    out_m = ((D["date"] < "2020-02-01") | (D["date"] > "2020-04-30")).to_numpy()
    f = D["f"].to_numpy()
    noes = {s: D[f"s{s}"].to_numpy() for s in M.SEEDS}

    def combo(name, pre, pre_seed, note=""):
        """pre — ряд до слоёв (геом. среднее зёрен); pre_seed — то же по зёрнам (или None). Строки: → срез → пол; → срез → пол → потолок → календарь."""
        la = L.layers(C, D, pre)
        for tag, v, fn in (("→ срез → пол", la, lambda x: x), ("→ срез → пол → потолок → календарь", s4v(la), s4v)):
            nt = note + f"без дат прогноза 2020-02…04 к S3: {RY.sub_eff(D, v, 's3', out_m):+.2f} %"
            if pre_seed is not None:
                es = {s: fn(L.layers(C, D, pre_seed[s])) for s in M.SEEDS}
                nt += "; по зёрнам к S3 зерна " + " / ".join(f"{C.row('', es[s], '', base=f's3_{s}')['эффект_%']:+.2f}" for s in M.SEEDS)
                nt += "; к NOES зерна " + " / ".join(f"{C.row('', es[s], '', base=f's{s}')['эффект_%']:+.2f}" for s in M.SEEDS)
            add(f"{name} {tag}", v, "PIT", note=nt)
    mon = seed_files("T3c11.M22", D)
    for w in (0.25, 0.5):
        combo(f"ансамбль F3^{1 - w} × MON^{w}", RY.gmix(f, D["mon"].to_numpy(), w), {s: RY.gmix(noes[s], mon[s], w) for s in M.SEEDS}, note=RY.NOTE_MON + "; ")
    combo("MON", D["mon"].to_numpy(), mon, note=RY.NOTE_MON + "; ")
    for i in ("T3c11.EQ22", "T3c11.Q22", "T3c11.E22"):
        sf = seed_files(i, D)
        combo(f"(F3 × {i})^½", np.sqrt(f * np.exp(np.mean([np.log(v) for v in sf.values()], axis=0))), {s: np.sqrt(noes[s] * sf[s]) for s in M.SEEDS})
    S = RY.stored(D)
    nm = [i for i in S if not any(k in i for k in NO_MON)]
    combo(f"геом. среднее F3 и всех {len(nm)} сохранённых рядов без монотонности", np.exp(np.mean([np.log(f)] + [np.log(S[i]) for i in nm], axis=0)), None, note="без выбора рядов; ")
    return pd.DataFrame(R)


def build(D, C, X) -> dict:
    return {"R8_dop.csv": t_dop(D, C, X)}
