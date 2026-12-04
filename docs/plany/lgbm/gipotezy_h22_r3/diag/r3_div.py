"""П. 1 листа В6-H22R3: дивидендный сигнал для h22. Только dev, обучений нет.

E1_div_dannye   — какие данные есть: события, строки t⁺ = дата гэпа, известность за 22 сессии (announce_pit ≤ d), запас по дате объявления, класс источника.
E2_div_dolya    — доля М17, приходящаяся на строки вокруг дня гэпа (день гэпа, ± 1 сессия, гэп во входах дня d), по рядам F3, S3, S4, ансамбль.
E3_div_popravki — поправки дня гэпа поверх S4 и ансамбля: слой K1 (g², параметров 0), множители по прошлым гэпам (PIT), контроли (дата ± 1, + 10 сессий,
                  19 перестановок дат событий внутри года), сдвиг даты объявления, оракул; переоценка слоёв без строк гэпа.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import r3_lib as R

L, M, DP = R.L, R.M, R.DP
H = R.H
GC = (0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0)  # сетка множителя c при g² (0 — без изменения)
NPERM = 19
BASES = (("s4", "S4"), ("ens", "ENS"))


def lag_sessions(ev: pd.DataFrame, cal: np.ndarray) -> np.ndarray:
    """Сессий от объявления до гэпа: номер даты гэпа минус номер первой сессии не раньше announce_pit. ≥ 22 — событие известно в день d = гэп − 22 сессии."""
    return np.searchsorted(cal, ev["gap"].to_numpy("datetime64[ns]")) - np.searchsorted(cal, ev["announce_pit"].to_numpy("datetime64[ns]"))


def in_frame(D: pd.DataFrame, ev: pd.DataFrame) -> pd.DataFrame:
    """События, чей день гэпа — день цели хотя бы одной строки кадра dev (той же бумаги)."""
    return ev[np.asarray(pd.MultiIndex.from_frame(ev[["ticker", "gap"]]).isin(pd.MultiIndex.from_frame(D[["ticker", "tp"]])))].reset_index(drop=True)


def t_dannye(D, ev: pd.DataFrame, cal: np.ndarray, cl) -> pd.DataFrame:
    rows = []
    ev = ev.assign(lag=lag_sessions(ev, cal))
    for nm, e in (("свод Д8 как есть", ev), ("строгий набор (без «только агрегаторы»)", ev[ev["strict"] == 1])):
        f = in_frame(D, e)
        g_pit, g_all = R.g2(D, e, cl), R.g2(D, e, cl, pit=False)
        r = {"набор": nm, "событий_с_гэпом_≤2021": len(e), "из_них_2015_2016_(до_окна_цели)": int((e["gap"] < D["tp"].min()).sum()), "событий_в_окне_цели_dev": len(f),
             "строк_t+=гэп_без_условия_PIT": int((g_all > 0).sum()), "строк_t+=гэп_announce_pit≤d": int((g_pit > 0).sum()),
             "доля_известных_за_22_сессии_%": 100 * float((f["lag"] >= H).mean()), "лаг_сессий_мин": int(f["lag"].min()), "лаг_q10": float(f["lag"].quantile(0.1)),
             "лаг_медиана": float(f["lag"].median()), "событий_с_лагом_<27": int((f["lag"] < 27).sum()), "событий_с_лагом_<32": int((f["lag"] < 32).sum()),
             "событий_с_лагом_<44": int((f["lag"] < 44).sum())}
        for k in ("первичный", "неагрегатор", "только агрегаторы", "нет строки сверки"):
            r[f"источник: {k}"] = int((f["klass"] == k).sum())
        for k in ("yes", "rashozhdenie", "net_istochnika"):
            r[f"сверка второй даты объявления: {k}"] = int((f["verified"] == k).sum())
        rows.append(r)
    return pd.DataFrame(rows)


def masks(D, ev: pd.DataFrame, cal: np.ndarray, cl) -> dict:
    """Наборы строк вокруг гэпа (строгий набор; день цели — только события, известные на d)."""
    e = ev[ev["strict"] == 1]
    known = R.g2(D, e, cl) > 0
    k = lambda s: pd.DataFrame({"ticker": e["ticker"].to_numpy(), "date": R.shift_cal(e["gap"], cal, s)}).dropna()  # noqa: E731
    return {"t⁺ = день гэпа (известен на d)": known,
            "t⁺ = день гэпа, свод как есть": R.g2(D, ev, cl) > 0,
            "t⁺ = гэп − 1 сессия": R.rows_on(D, k(-1)) & ~known,
            "t⁺ = гэп + 1 сессия": R.rows_on(D, k(1)) & ~known,
            "t⁺ = гэп + 2…5 сессий": np.any([R.rows_on(D, k(s)) for s in (2, 3, 4, 5)], axis=0) & ~known,
            "d = день гэпа … + 4 сессии (гэп во входах)": np.any([R.rows_on(D, k(s), "date") for s in range(5)], axis=0),
            "d = гэп + 5 … + 21 сессия (гэп в месячном окне входов)": np.any([R.rows_on(D, k(s), "date") for s in range(5, 22)], axis=0)}


def t_dolya(D, mk: dict) -> pd.DataFrame:
    rows = []
    for col, nm in (("f", "F3"), ("s3", "S3"), ("s4", "S4"), ("ens", "ансамбль F3×MON под слоями")):
        q, r = R.ql(D["rv"], D[col]), (D["rv"] / D[col]).to_numpy()
        for k, m in mk.items():
            rows.append({"ряд": nm, "строки": k, "строк": int(m.sum()), "доля_строк_%": 100 * float(m.mean()), "доля_М17_%": R.share(D, D[col], m),
                         "потеря_строки_в_наборе": float(q[m].mean()), "потеря_прочих_строк": float(q[~m].mean()), "RV/F_среднее": float(r[m].mean()),
                         "RV/F_медиана": float(np.median(r[m])), "bias_ln(RV/F)_в_наборе": float(np.log(r[m]).mean()), "bias_прочих": float(np.log(r[~m]).mean())})
    return pd.DataFrame(rows)


def mult_closed(D, b: np.ndarray, gap: np.ndarray, own: bool, minp: int = 3) -> np.ndarray:
    """Множитель дня гэпа по прошлым гэпам: среднее RV/F закрытых пар-гэпов (t⁺ ≤ d) своей бумаги (≥ minp, иначе всех бумаг; всех < 5 — множитель 1)."""
    r = (D["rv"] / b).to_numpy()
    Sp, Np = R.closed(D, r, gap)
    m = np.where(Np >= 5, Sp / np.maximum(Np, 1), 1.0)
    if own:
        So, No = R.closed(D, r, gap, D["ticker"].to_numpy())
        m = np.where(No >= minp, So / np.maximum(No, 1), m)
    return np.where(gap, b * m, b)


def mult_panel(D, P, e: pd.DataFrame, b: np.ndarray, gap: np.ndarray, own: bool, minp: int = 3) -> np.ndarray:
    """Множитель по панели RV с 2015 года: среднее по прошлым гэпам (дата гэпа ≤ d) отношения RV дня гэпа к средней RV 22 предыдущих сессий бумаги."""
    Pp = P.sort_values(["ticker", "date"])
    base = Pp.groupby("ticker")["rv"].transform(lambda s: s.shift(1).rolling(22).mean())
    rat = (Pp["rv"] / base).rename("rat")
    x = e[["ticker", "gap"]].merge(pd.concat([Pp[["ticker", "date"]], rat], axis=1), left_on=["ticker", "gap"], right_on=["ticker", "date"], how="left").dropna(subset=["rat"]).sort_values("gap")
    d = D["date"].to_numpy("datetime64[ns]")
    n = np.searchsorted(x["gap"].to_numpy("datetime64[ns]"), d, side="right")
    m = np.where(n >= 5, np.concatenate([[0.0], np.cumsum(x["rat"].to_numpy())])[n] / np.maximum(n, 1), 1.0)
    if own:
        for t, g in x.groupby("ticker"):
            sel = (D["ticker"] == t).to_numpy()
            k = np.searchsorted(g["gap"].to_numpy("datetime64[ns]"), d, side="right")
            mo = np.concatenate([[0.0], np.cumsum(g["rat"].to_numpy())])[k] / np.maximum(k, 1)
            m = np.where(sel & (k >= minp), mo, m)
    return np.where(gap, b * m, b)


def shift_events(e: pd.DataFrame, cal: np.ndarray, k: int) -> pd.DataFrame:
    """Событие на k сессий общего календаря (контроль даты); дата объявления сдвигается на тот же интервал; за краем — событие отброшено."""
    g = R.shift_cal(e["gap"], cal, k)
    out = e.assign(announce_pit=e["announce_pit"] + (g - e["gap"]), gap=g)
    return out[out["gap"].notna()].reset_index(drop=True)


def permute_events(e: pd.DataFrame, cal: np.ndarray, seed: int) -> pd.DataFrame:
    """Контроль перестановкой дат событий: событие — в случайную сессию того же года (той же бумаги), дата объявления — с тем же сдвигом; без `np.roll`."""
    rng, ci = np.random.default_rng(seed), pd.DatetimeIndex(cal)
    g = []
    for d in e["gap"]:
        yr = cal[ci.year == d.year]
        g.append(pd.Timestamp(yr[int(rng.integers(len(yr)))]))
    g = pd.DatetimeIndex(g)
    return e.assign(announce_pit=e["announce_pit"] + (g - e["gap"]), gap=g)


def delay_announce(e: pd.DataFrame, cal: np.ndarray, k: int) -> pd.DataFrame:
    """Дата объявления на k сессий позже (запас PIT): событие известно в день d, только если announce_pit + k сессий ≤ d."""
    i = np.minimum(np.searchsorted(cal, e["announce_pit"].to_numpy("datetime64[ns]")) + k, len(cal) - 1)
    return e.assign(announce_pit=pd.DatetimeIndex(cal[i]))


def pit_w(C, cols: list, wgt: np.ndarray) -> np.ndarray:
    """Как `r2_lib.pit_pick`, но потери закрытых пар взвешены wgt (0 — пара не участвует в выборе параметра). Меньше MINP пар — вариант 0."""
    S = np.column_stack([C.csum(R.ql(C.D["rv"], f) * wgt) for f in cols])
    i = np.where(C.n >= M.MINP, np.argmin(S, axis=1), 0)
    return np.column_stack(cols)[np.arange(len(i)), i]


def s4_w(D, C, X, v: np.ndarray, wgt: np.ndarray) -> np.ndarray:
    """Слои S4 (срез → пол → потолок → календарь) по правилам диагностики второго набора (`r2_lib.layers`, `r2_dop.h_cap`, `h_cal`), но параметры w, κ, β, γ
    выбираются по закрытым парам с весом wgt. Вес 1 всем — S4 диагностики (сверка в таблице); вес 0 строкам дня гэпа — их потеря принадлежит слою K1, а не уровню."""
    g5, a2 = np.nan_to_num(D["g504"].to_numpy(), nan=0.0), D["m252"].to_numpy()
    Dv = D.assign(_v=v)
    x = pit_w(C, [M.xs(Dv, a2, w, "_v") for w in L.GW9], wgt)
    x = pit_w(C, [np.maximum(x, k * g5) for k in M.GK], wgt)
    Dx = D.assign(_b=x)
    mk = L.mk_part(Dx, "_b")
    fade = ((D["mk_mx66"] - D["mk_L504"]).to_numpy() > np.log(2.0)) & ((D["mk_s5"] - D["mk_L504"]).to_numpy() <= np.log(2.0))
    a = D["mk_L504"].to_numpy()
    x = pit_w(C, [L.shift_mk(Dx, "_b", np.where(fade & np.isfinite(a) & np.isfinite(b), np.minimum(mk, np.log(b) + a), mk)) for b in DP.SK.GB], wgt)
    coef = DP.cal_coef(D, X)
    return pit_w(C, [x * np.exp(g * coef) for g in DP.GG], wgt)


def t_popravki(D, C, P, X, ev: pd.DataFrame, cal: np.ndarray, cl) -> pd.DataFrame:  # xtask: длинная — линейный перечень строк таблицы
    es = ev[ev["strict"] == 1].reset_index(drop=True)
    gs, gv, gn = R.g2(D, es, cl), R.g2(D, ev, cl), R.g2(D, es, cl, pit=False)
    gap = gs > 0
    rows = []
    add = lambda *a, **k: rows.append(R.row(C, *a, **k))  # noqa: E731
    key = lambda s: pd.DataFrame({"ticker": es["ticker"].to_numpy(), "date": R.shift_cal(es["gap"], cal, s)}).dropna()  # noqa: E731
    nxt, prv = R.rows_on(D, key(1)) & ~gap, R.rows_on(D, key(-1)) & ~gap
    inp = np.any([R.rows_on(D, key(s), "date") for s in range(5)], axis=0) & ~gap
    for base, _ in BASES:
        b = D[base].to_numpy()
        k1 = b + gs
        rk = (D["rv"] / k1).to_numpy()
        add("K1: F + g² на строке t⁺ = день гэпа, строгий набор, announce_pit ≤ d (параметров 0)", k1, base, "PIT, без параметров", seeds=lambda c: D[c].to_numpy() + gs,
            note=f"строк с поправкой {int(gap.sum())}; доля М17 базы в этих строках {R.share(D, b, gap):.2f} %")
        add("K1v: то же, свод Д8 как есть (чувствительность к строгому Д8)", b + gv, base, "PIT, без параметров", note=f"строк {int((gv > 0).sum())}")
        add("K1 без условия объявления (мутант PIT: все события)", b + gn, base, "контроль PIT", note=f"строк {int((gn > 0).sum())}; на dev неотличим: все события объявлены за ≥ 22 сессии")
        for k in (5, 10, 22):
            g = R.g2(D, delay_announce(es, cal, k), cl)
            add(f"K1, дата объявления на {k} сессий позже (запас PIT)", b + g, base, "PIT, устойчивость", note=f"строк с поправкой {int((g > 0).sum())} из {int(gap.sum())}")
        f, i = L.pit_pick(C, [b + c * gs for c in GC])
        add("K1c: F + c·g², c PIT из сетки по закрытым парам", f, base, "PIT", note=f"c по годам {L.by_year(np.array(GC)[i], D)}")
        for c in (0.5, 0.75):
            add(f"F + {c}·g² (доля фиксирована, выбрана по dev)", b + c * gs, base, "фикс.")
        add("множитель дня гэпа: среднее RV/F прошлых гэпов всех бумаг (закрытые пары)", mult_closed(D, b, gap, False), base, "PIT")
        add("множитель дня гэпа: среднее RV/F прошлых гэпов своей бумаги (≥ 3, иначе всех)", mult_closed(D, b, gap, True), base, "PIT")
        add("множитель дня гэпа по панели с 2015: RV гэпа / средняя RV 22 сессий до него, все бумаги", mult_panel(D, P, es, b, gap, False), base, "PIT")
        add("то же, своя бумага (≥ 3 прошлых гэпов, иначе все)", mult_panel(D, P, es, b, gap, True), base, "PIT")
        add("max(K1, множитель своей бумаги по закрытым парам)", np.maximum(k1, mult_closed(D, b, gap, True)), base, "PIT")
        # соседние дни цели и гэп во входах — поверх K1: множитель набора относительно прочих строк, по закрытым парам
        for nm, m, minn, oth in (("t⁺ = гэп + 1 сессия", nxt, 5, ~gap), ("t⁺ = гэп − 1 сессия", prv, 5, ~gap), ("d = день гэпа … + 4 сессии (гэп во входах дня d)", inp, 30, ~gap & ~inp)):
            Sp, Np = R.closed(D, rk, m)
            Sa, Na = R.closed(D, rk, oth)
            mm = np.where(Np >= minn, (Sp / np.maximum(Np, 1)) / np.where(Na > 0, Sa / np.maximum(Na, 1), 1.0), 1.0)
            f = np.where(m, k1 * mm, k1)
            add(f"K1 + множитель строк «{nm}» (относительно прочих, закрытые пары)", f, base, "PIT",
                note=f"строк {int(m.sum())}; доля М17 базы {R.share(D, b, m):.2f} %; средний множитель {float(mm[m].mean()):.3f}; эффект сверх K1 {R.eff(D, f, k1):+.3f} %")
        add("оракул: потеря строк дня гэпа = 0 (верхняя граница любой поправки дня гэпа)", np.where(gap, D["rv"].to_numpy(), b), base, "оракул")
        add("оракул: то же по своду как есть без условия объявления", np.where(R.g2(D, ev, cl, pit=False) > 0, D["rv"].to_numpy(), b), base, "оракул")
        for k, nm in ((-1, "K1m1: дата гэпа − 1 сессия"), (1, "K1p1: дата гэпа + 1 сессия"), (10, "K1p10: дата гэпа + 10 сессий")):
            add(f"контроль {nm} (g² тот же)", b + R.g2(D, shift_events(es, cal, k), cl), base, "контроль")
        rows.append(R.perm_row(f"контроль: {NPERM} перестановок дат событий внутри года (seed 1…{NPERM})", base, D, b, k1,
                               [b + R.g2(D, permute_events(es, cal, s), cl) for s in range(1, NPERM + 1)]))
    # порядок слоёв и переоценка слоёв без строк гэпа (база — S4 кодом диагностики)
    f3, s4d, one = D["f"].to_numpy(), D["s4d"].to_numpy(), np.ones(len(D))
    chk = float(np.abs(np.log(s4_w(D, C, X, f3, one) / s4d)).max())
    s4x = s4_w(D, C, X, f3, (~gap).astype(float))
    add("S4 кодом диагностики + K1 (опорная строка для переоценки слоёв)", s4d + gs, "s4d", "PIT", note=f"сверка своей сборки слоёв с диагностикой второго набора: max |Δ ln F| {chk:.1e}")
    add("слои S4 оценены без строк дня гэпа (вес 0 в выборе w, κ, β, γ), затем K1", s4x + gs, "s4d", "PIT",
        note=f"эффект сверх «S4 диагн. + K1»: {R.eff(D, s4x + gs, s4d + gs):+.3f} %; без K1 сверху: {R.eff(D, s4x, s4d):+.3f} %; без t⁺ 2020-02…04 сверх K1: {R.eff(D, s4x + gs, s4d + gs, R.no_spike(D)):+.3f} %")
    add("K1 под слоями: слои S4 над рядом F3 + g² (неверный порядок — справочно)", s4_w(D, C, X, f3 + gs, one), "s4d", "PIT")
    return pd.DataFrame(rows)


def build(D, C, P, X, ev, cal, cl) -> dict:
    return {"E1_div_dannye.csv": t_dannye(D, ev, cal, cl), "E2_div_dolya.csv": t_dolya(D, masks(D, ev, cal, cl)), "E3_div_popravki.csv": t_popravki(D, C, P, X, ev, cal, cl)}
