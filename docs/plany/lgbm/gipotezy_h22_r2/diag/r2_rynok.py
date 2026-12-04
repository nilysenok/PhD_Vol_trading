"""П. 1 задания В4-H22R2: рыночная (общая по дате) часть прогноза. Только dev, без обучения бустинга; линейные оценки — PIT расширяющимся окном.

Таблицы: R1_rynok_oshibka (ошибка рыночной части по годам), R1b_prediktory (кто лучше знает рыночный уровень t+22), R1c_sostoyaniya (реакция на всплеск, возврат к среднему),
R2_rynok_gipotezy (гипотезы (а), (б), (в) поверх ряда «срез → пол», эффект к F3 и к S3).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import r2_lib as L

M = L.M
GD = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5)  # сетка сдвига δ (ln) для рыночного якоря
GWM = (0.25, 0.5, 0.75, 1.0)  # сетка веса рыночного якоря (0 — вариант «без изменения», стоит первым)
GA = (0.5, 0.75, 1.0, 1.25, 1.5, 2.0)  # сетка α затвора


def har_pit(X: pd.DataFrame, extra: pd.Series | None = None, minp: int = 250) -> pd.Series:
    """Линейная HAR рыночного уровня на 22 даты: x_{d+22} ~ 1 + x_d + s5 + s22 + L504 (+ extra). Оценка на дату d — МНК по парам (j, j+22) с j+22 ≤ d
    (расширяющееся окно с начала панели, пересчёт на каждую дату). Прогноз использует только ряды дней ≤ d."""
    F = X[["x", "s5", "s22", "L504"]].copy()
    if extra is not None:
        F["e"] = extra.reindex(X.index)
    A = np.column_stack([np.ones(len(F)), F.to_numpy()])
    y = X["x"].shift(-M.H).to_numpy()
    ok = np.isfinite(A).all(axis=1)
    out = np.full(len(X), np.nan)
    for n in range(len(X)):
        j = np.arange(0, n - M.H + 1)
        j = j[ok[j] & np.isfinite(y[j])] if len(j) else j
        if len(j) >= minp and ok[n]:
            out[n] = A[n] @ np.linalg.lstsq(A[j], y[j], rcond=None)[0]
    return pd.Series(out, index=X.index)


def daily(D: pd.DataFrame, X: pd.DataFrame) -> pd.DataFrame:
    """Ряд по датам прогноза dev: рыночная цель my (среднее ln RV цели по бумагам), рыночные части рядов, состояния дня d."""
    g = D.groupby("date")
    T = pd.DataFrame({"yr": g["yr"].first(), "my": np.log(D["rv"]).groupby(D["date"]).mean()})
    for c, nm in (("f", "F3"), ("s3", "S3"), ("mon", "MON"), ("y1", "Y1"), ("harj", "HARJ"), ("gru", "GRU")):
        T["M_" + nm] = np.log(D[c]).groupby(D["date"]).mean()
    T = T.join(X[["x", "s5", "s22", "s66", "L252", "L504", "L1008", "mx66", "mx126"]])
    T["har"] = har_pit(X).reindex(T.index)
    T["har_M"] = har_pit(X, T["M_F3"]).reindex(T.index)  # бустинг остаётся одним из входов линейной модели
    return T


def acf(v: np.ndarray, k: int) -> float:
    v = v[np.isfinite(v)]
    return float(np.corrcoef(v[k:], v[:-k])[0, 1]) if len(v) > k + 5 else float("nan")


def t_err(D: pd.DataFrame, T: pd.DataFrame) -> pd.DataFrame:
    rows = []
    e3, es = np.log(D["rv"] / D["f"]), np.log(D["rv"] / D["s3"])
    for nm, ix in [(str(y), T["yr"] == y) for y in L.YEARS] + [("dev", T["yr"] > 0)]:
        t = T[ix]
        dx = D["date"].isin(t.index)
        r = {"окно": nm, "дат": len(t), "ср_ln_рын_цели": t["my"].mean(), "sd_ln_рын_цели": t["my"].std()}
        for tag, e in (("F3", e3), ("S3", es)):
            em = t["my"] - t["M_" + tag]
            r[f"{tag}_смещение_рын_части"], r[f"{tag}_sd_ошибки_рын_части"] = em.mean(), em.std()
            r[f"{tag}_acf1_ошибки"], r[f"{tag}_acf22_ошибки"] = acf(em.to_numpy(), 1), acf(em.to_numpy(), 22)
            r[f"{tag}_corr_рын_части_с_целью"] = float(np.corrcoef(t["M_" + tag], t["my"])[0, 1])
            ee = e[dx]
            r[f"{tag}_var_ошибки"] = ee.var()
            r[f"{tag}_доля_общей_по_дате"] = ee.groupby(D.loc[dx, "date"]).transform("mean").var() / ee.var()
        rows.append(r)
    return pd.DataFrame(rows)


def t_pred(T: pd.DataFrame) -> pd.DataFrame:
    """Кто лучше знает рыночный уровень t+22: корреляции и RMSE (после вычета общего / годового среднего ошибки — оракул уровня, только описание)."""
    rows = []
    for c, nm in (("M_F3", "рыночная часть F3"), ("M_S3", "рыночная часть S3"), ("M_MON", "рыночная часть MON"), ("M_Y1", "рыночная часть Y1"),
                  ("M_HARJ", "рыночная часть HAR-J (справочно, не LightGBM)"), ("M_GRU", "рыночная часть GRU (справочно)"),
                  ("x", "рыночная RV дня d"), ("s5", "рыночная RV 5 дней"), ("s22", "рыночная RV 22 дней"), ("s66", "рыночная RV 66 дней"),
                  ("L252", "долгий уровень 252"), ("L504", "долгий уровень 504"), ("L1008", "долгий уровень 1008 (не меньше 504 дат)"),
                  ("har", "линейная HAR рынка, PIT"), ("har_M", "линейная HAR рынка + рыночная часть F3, PIT")):
        t = T[np.isfinite(T[c])]
        e = t["my"] - t[c]
        ey = e - e.groupby(t["yr"]).transform("mean")
        cy = np.corrcoef(t[c] - t[c].groupby(t["yr"]).transform("mean"), t["my"] - t["my"].groupby(t["yr"]).transform("mean"))[0, 1]
        rows.append({"предиктор": nm, "дат": len(t), "corr_с_рын_целью": float(np.corrcoef(t[c], t["my"])[0, 1]), "corr_внутри_года": float(cy),
                     "смещение": e.mean(), "RMSE_после_вычета_общего_среднего": float(np.sqrt(((e - e.mean()) ** 2).mean())),
                     "RMSE_после_вычета_среднего_года": float(np.sqrt((ey ** 2).mean()))})
    return pd.DataFrame(rows)


def t_state(T: pd.DataFrame) -> pd.DataFrame:
    """Реакция на всплеск и возврат к среднему (описание по всему dev, не прогноз)."""
    rows = []
    em = T["my"] - T["M_S3"]
    z5, z22 = T["s5"] - T["L504"], T["s22"] - T["L504"]
    for nm, z in (("квинтиль s5 − L504 (рынок 5 дней к долгому уровню)", z5), ("квинтиль s22 − L504", z22)):
        q = pd.qcut(z, 5, labels=False)
        for k in range(5):
            ix = q == k
            rows.append({"разрез": nm, "группа": k, "дат": int(ix.sum()), "ср_состояние": z[ix].mean(), "ошибка_рын_части_S3": em[ix].mean(), "sd": em[ix].std(),
                         "ср_(цель − L504)": (T["my"] - T["L504"])[ix].mean(), "ср_(M_S3 − L504)": (T["M_S3"] - T["L504"])[ix].mean()})
    for k in (1.5, 2.0, 3.0):
        for W, c in ((66, "mx66"), (126, "mx126")):
            sp = (T[c] - T["L504"]) > np.log(k)
            now = z5 > np.log(k)
            for nm, ix in (("идёт всплеск", now), (f"всплеск был за {W} дат, сейчас нет", sp & ~now), ("всплеска не было", ~sp)):
                rows.append({"разрез": f"всплеск: рынок 5 дней > {k} × долгого уровня, память {W}", "группа": nm, "дат": int(ix.sum()), "ср_состояние": z5[ix].mean(),
                             "ошибка_рын_части_S3": em[ix].mean(), "sd": em[ix].std(), "ср_(цель − L504)": (T["my"] - T["L504"])[ix].mean(),
                             "ср_(M_S3 − L504)": (T["M_S3"] - T["L504"])[ix].mean()})
    for nm, yv in (("цель − L504", T["my"] - T["L504"]), ("M_F3 − L504", T["M_F3"] - T["L504"]), ("M_S3 − L504", T["M_S3"] - T["L504"]), ("M_MON − L504", T["M_MON"] - T["L504"])):
        for zn, z in (("s22 − L504", z22), ("s5 − L504", z5)):
            b = float(np.cov(z, yv)[0, 1] / z.var())
            rows.append({"разрез": f"наклон: {nm} на {zn} (1 — без возврата, 0 — полный возврат к долгому уровню)", "группа": "dev", "дат": len(T), "ср_состояние": b,
                         "ошибка_рын_части_S3": float(np.corrcoef(z, yv)[0, 1])})
    return pd.DataFrame(rows)


# --- гипотезы поверх base (ряд «срез → пол» или он же по зерну); каждая функция возвращает ряд F ---
def h_floor(D, C, base, lev, grid=M.GK):
    """(а) пол рыночной части: M' = max(M, ln κ + долгий рыночный уровень), κ PIT."""
    m, a = L.mk_part(D, base), D[lev].to_numpy()
    cols = [L.shift_mk(D, base, np.where(np.isfinite(a) & (k > 0), np.maximum(m, np.log(max(k, 1e-12)) + a), m)) for k in grid]
    f, i = L.pit_pick(C, cols)
    return f, np.array(grid)[i]


def h_mix(D, C, base, anc, ws=GWM, ds=GD):
    """(а) срез / (б) замена рыночной части: M' = (1 − w)·M + w·(якорь + δ); (w, δ) PIT; вариант 0 — без изменения."""
    m, a = L.mk_part(D, base), D[anc].to_numpy() if isinstance(anc, str) else anc
    par = [(0.0, 0.0)] + [(w, d) for w in ws for d in ds]
    cols = [L.shift_mk(D, base, np.where(np.isfinite(a), (1 - w) * m + w * (a + d), m)) for w, d in par]
    f, i = L.pit_pick(C, cols)
    return f, np.array(par)[i]


def h_gate(D, C, base, k, mem, lev, per_ticker=False, always=False):
    """(в) затвор: если за mem дат рынок (5 дней) был выше k × долгого уровня — рыночная часть не ниже ln α + lev (α PIT); per_ticker — пол α·a22 своей бумаги."""
    m = L.mk_part(D, base)
    on = np.ones(len(D), bool) if always else ((D[mem] - D["mk_L504"]).to_numpy() > np.log(k))
    a = D[lev].to_numpy()
    cols = [D[base].to_numpy()]
    for al in GA:
        if per_ticker:
            cols.append(np.where(on & np.isfinite(D["a22"].to_numpy()), np.maximum(D[base].to_numpy(), al * D["a22"].to_numpy()), D[base].to_numpy()))
        else:
            cols.append(L.shift_mk(D, base, np.where(on & np.isfinite(a), np.maximum(m, np.log(al) + a), m)))
    f, i = L.pit_pick(C, cols)
    return f, np.array((0.0,) + GA)[i], float(on.mean())


def t_hyp(D: pd.DataFrame, C, T: pd.DataFrame) -> pd.DataFrame:  # xtask: длинная — линейный перечень строк таблицы
    R = []
    add = lambda *a, **k: R.append(L.row2(C, *a, **k))  # noqa: E731
    D["mk_har"], D["mk_har_M"] = D["date"].map(T["har"]).to_numpy(), D["date"].map(T["har_M"]).to_numpy()
    D["mk_my"] = D["date"].map(T["my"]).to_numpy()
    for lag in (252,):  # контроль: якорь, сдвинутый на год назад (без переноса)
        D[f"mk_L504_lag{lag}"] = D["date"].map(T["L504"].shift(lag)).to_numpy()
        D[f"mk_har_lag{lag}"] = D["date"].map(T["har"].shift(lag)).to_numpy()
        D[f"mk_s22_lag{lag}"] = D["date"].map(T["s22"].shift(lag)).to_numpy()
        D[f"mk_mx66_lag{lag}"] = D["date"].map(T["mx66"].shift(lag)).to_numpy()
    add("S3 (ряд «срез → пол»)", D["s3"].to_numpy(), "база")
    # оракулы рыночной части (описание потолка, не кандидаты)
    m, e = L.mk_part(D, "s3"), D["mk_my"].to_numpy()
    for d0 in (0.0, 0.2, 0.3, 0.4):
        add(f"оракул: рыночная часть = рыночная цель + {d0}", L.shift_mk(D, "s3", e + d0), "оракул", note="потолок знания рыночного уровня t+22")
    em = pd.Series(e - m).groupby(D["yr"].to_numpy()).transform("mean").to_numpy()
    add("оракул: рыночная часть S3 + средняя ошибка года", L.shift_mk(D, "s3", m + em), "оракул")
    add("оракул: рыночная часть S3 + средняя ошибка года + 0,2", L.shift_mk(D, "s3", m + em + 0.2), "оракул")
    # (а) пол и срез рыночной части по долгому рыночному уровню
    for lev in ("mk_L504", "mk_L1008", "mk_L252"):
        f, k = h_floor(D, C, "s3", lev)
        add(f"(а) пол рыночной части по {lev[3:]}, κ PIT", f, "PIT", note=f"κ по годам {L.by_year(k, D)}; по зёрнам {L.seeds_vs(C, lambda b, lev=lev: h_floor(D, C, b, lev)[0])}")
        f, p = h_mix(D, C, "s3", lev)
        add(f"(а) срез рыночной части к {lev[3:]} + δ, (w, δ) PIT", f, "PIT",
            note=f"w по годам {L.by_year(p[:, 0], D)}; δ {L.by_year(p[:, 1], D)}; по зёрнам {L.seeds_vs(C, lambda b, lev=lev: h_mix(D, C, b, lev)[0])}")
    for w in (0.25, 0.5):
        for d0 in (0.2, 0.4):
            add(f"(а) срез рыночной части к L504 + {d0}, w = {w} фикс.", L.shift_mk(D, "s3", (1 - w) * m + w * (D["mk_L504"].to_numpy() + d0)), "фикс.")
    f, p = h_mix(D, C, "s3", "mk_L504_lag252")
    add("контроль (а): срез к L504, сдвинутому на 252 даты назад", f, "PIT контроль", note=f"w {L.by_year(p[:, 0], D)}")
    # (б) линейная HAR рыночного уровня
    for anc, nm in (("mk_har", "HAR рынка"), ("mk_har_M", "HAR рынка + рыночная часть F3 входом")):
        f, p = h_mix(D, C, "s3", anc)
        add(f"(б) рыночная часть → {nm}, (w, δ) PIT", f, "PIT",
            note=f"w по годам {L.by_year(p[:, 0], D)}; δ {L.by_year(p[:, 1], D)}; по зёрнам {L.seeds_vs(C, lambda b, anc=anc: h_mix(D, C, b, anc)[0])}")
        f, p = h_mix(D, C, "s3", anc, ws=(1.0,))
        add(f"(б) рыночная часть = {nm} + δ (полная замена, w = 1), δ PIT", f, "PIT", note=f"δ по годам {L.by_year(p[:, 1], D)}; от бустинга остаётся только межбумажная часть")
        for w in (0.25, 0.5):
            add(f"(б) {nm}: w = {w}, δ = 0,3 фикс.", L.shift_mk(D, "s3", (1 - w) * m + w * (D[anc].to_numpy() + 0.3)), "фикс.")
    f, p = h_mix(D, C, "s3", "mk_har_lag252")
    add("контроль (б): HAR рынка, сдвинутая на 252 даты назад", f, "PIT контроль", note=f"w {L.by_year(p[:, 0], D)}")
    # (в) асимметричный затвор после рыночного всплеска
    for k in (1.5, 2.0, 3.0):
        for mem in ("mk_mx22", "mk_mx66", "mk_mx126"):
            f, a, sh = h_gate(D, C, "s3", k, mem, "mk_s22")
            add(f"(в) затвор: всплеск > {k} × L504 за {mem[5:]} дат → рыночная часть ≥ α × рынок 22 дней, α PIT", f, "PIT", note=f"α по годам {L.by_year(a, D)}; доля строк в режиме {sh:.3f}")
    for lev, nm in (("mk_mx66", "пик 5-дневной рыночной RV за 66 дат"), ("mk_s66", "рынок 66 дней"), ("mk_s5", "рынок 5 дней")):
        f, a, sh = h_gate(D, C, "s3", 2.0, "mk_mx66", lev)
        add(f"(в) затвор k = 2, память 66: рыночная часть ≥ α × {nm}, α PIT", f, "PIT", note=f"α по годам {L.by_year(a, D)}; доля строк {sh:.3f}")
    f, a, sh = h_gate(D, C, "s3", 2.0, "mk_mx66", "mk_s22", per_ticker=True)
    add("(в) затвор k = 2, память 66: F ≥ α × RV своей бумаги за 22 дня, α PIT", f, "PIT", note=f"α по годам {L.by_year(a, D)}; доля строк {sh:.3f}")
    f, a, sh = h_gate(D, C, "s3", 2.0, "mk_mx66", "mk_s22", always=True)
    add("контроль (в): то же без условия всплеска (всегда) — рыночная часть ≥ α × рынок 22 дней", f, "PIT контроль", note=f"α по годам {L.by_year(a, D)}")
    f, a, sh = h_gate(D, C, "s3", 2.0, "mk_mx66_lag252", "mk_s22_lag252")
    add("контроль (в): затвор k = 2, память 66, состояние и уровень сдвинуты на 252 даты назад", f, "PIT контроль", note=f"α по годам {L.by_year(a, D)}; доля строк {sh:.3f}")
    for al in (0.75, 1.0, 1.5):
        on = (D["mk_mx66"] - D["mk_L504"]).to_numpy() > np.log(2.0)
        add(f"(в) затвор k = 2, память 66, α = {al} фикс.", L.shift_mk(D, "s3", np.where(on, np.maximum(m, np.log(al) + D["mk_s22"].to_numpy()), m)), "фикс.")
    return pd.DataFrame(R)


def build(D, C, X) -> dict:
    T = daily(D, X)
    return {"R1_rynok_oshibka.csv": t_err(D, T), "R1b_prediktory.csv": t_pred(T), "R1c_sostoyaniya.csv": t_state(T), "R2_rynok_gipotezy.csv": t_hyp(D, C, T)}
