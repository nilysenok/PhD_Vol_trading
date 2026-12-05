"""G5: PIT прореживания (набор дат — функция только дат обучающей части; строк теста не удаляется; выброшенные даты не смещены по цели) и мутанты:
maxtgt (выбрасываются даты с наибольшей целью), leakA / leakB (утечки в обучение), усреднение (среднее F вместо ln F; одни зёрна вместо реализаций)."""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bag_lib as L  # noqa: E402
import bag_world as W  # noqa: E402

ME = L.REPO / "docs/plany/lgbm/proverka/BAG"


def m17_raw(pr: pd.DataFrame, test: np.ndarray, raw: np.ndarray, mask=None) -> float:
    d = pr.iloc[test][["ticker"]].assign(q=L.ql(pr["y"].to_numpy()[test], L.f_of(raw)))
    if mask is not None:
        d = d[mask]
    return float(d.groupby("ticker")["q"].mean().mean())


def part_a(pr, ylog) -> bool:
    rng, z, ok, rows = np.random.default_rng(0), [], True, 0
    for Y in L.YEARS:
        fit, test = L.split(pr, Y)
        dts = pr["date"].to_numpy("datetime64[ns]")
        trunc = np.flatnonzero((pr["date"] < pd.Timestamp(Y, 1, 1)).to_numpy())  # панель без года теста и позже
        scr = ylog.copy()
        rng.shuffle(scr)  # цели подменены перемешанными
        for s in L.SEEDS:
            for b in range(1, L.B + 1):
                use = L.use_rows(pr, fit, b, s)
                dropped = np.setdiff1d(fit, use)
                same_scr = np.array_equal(use, L.use_rows(pr, fit, b, s, ylog=scr))
                fit_t = np.intersect1d(fit, trunc)  # fit внутри усечённой панели (тот же набор: t⁺ ≤ 31.12.(Y−2) ⇒ date < Y)
                same_trunc = np.array_equal(use, L.use_rows(pr, fit_t, b, s))
                ok &= same_scr and same_trunc and len(fit_t) == len(fit) and np.isin(dropped, fit).all() and np.intersect1d(dropped, test).size == 0
                ok &= (dts[dropped].max() < np.datetime64(pd.Timestamp(Y, 1, 1))) and len(np.unique(dts[dropped])) == int(np.floor(0.02 * len(np.unique(dts[fit])) + 0.5))
                u, inv = np.unique(dts[fit], return_inverse=True)
                dm = np.bincount(inv, weights=ylog[fit]) / np.bincount(inv)
                dd = np.unique(dts[dropped])
                sel = np.isin(u, dd)
                z.append((dm[sel].mean() - dm.mean()) / (dm.std(ddof=1) / np.sqrt(sel.sum()) * np.sqrt(1 - sel.sum() / len(u))))
                rows += 1
    z = np.array(z)
    print(f"A. PIT прореживания: {rows} наборов (5 шагов × 3 зерна × 16): выброшенные ⊂ fit, строк теста среди выброшенных 0, даты < 1 января года теста, число дат = round(2 %·n); "
          f"набор не меняется при подмене всех целей и при усечении панели до date < Y: {ok}")
    print(f"   смещение по цели: z-оценка (средняя цель выброшенных дат против всех дат fit): mean {z.mean():+.3f}, sd {z.std(ddof=1):.3f}, |z| > 3: {int((np.abs(z) > 3).sum())} из {len(z)} (ожидание N(0,1) при случайном выборе)")
    return bool(ok) and abs(z.mean()) < 0.2 and 0.8 < z.std(ddof=1) < 1.2


def part_bc(pr, ylog, w) -> bool:
    out, ok = [], True
    fit, test = L.split(pr, 2020)
    for member in L.MEMBERS:
        full = np.load(L.path_of("full", member, 2020, 42, 0))
        norm = np.load(L.path_of("main", member, 2020, 42, 1)) if L.path_of("main", member, 2020, 42, 1).exists() else None
        mut = np.load(L.path_of("mut_maxtgt", member, 2020, 42, 1))
        dts = pr["date"].to_numpy("datetime64[ns]")
        use_n, use_m = L.use_rows(pr, fit, 1, 42), L.use_rows(pr, fit, 1, 42, mutant="maxtgt", ylog=ylog)
        u = np.unique(dts[fit])
        dn, dm_ = np.unique(dts[np.setdiff1d(fit, use_n)]), np.unique(dts[np.setdiff1d(fit, use_m)])
        mt = lambda dd: float(np.mean([ylog[fit][dts[fit] == d].mean() for d in dd]))  # noqa: E731
        print(f"B. мутант maxtgt [{member}, шаг 2020, зерно 42]: средняя цель выброшенных дат: честно {mt(dn):.3f}, мутант {mt(dm_):.3f} (все даты fit {np.mean([ylog[fit][dts[fit] == d].mean() for d in u]):.3f}); "
              f"общих дат {len(np.intersect1d(dn, dm_))} из {len(dn)}; M17 2020 (сам член, без слоёв): полный {m17_raw(pr, test, full):.4f}, честно b=1 {m17_raw(pr, test, norm) if norm is not None else float('nan'):.4f}, мутант {m17_raw(pr, test, mut):.4f}; "
              f"max |Δ raw| мутант−честно {float(np.abs(mut - norm).max()) if norm is not None else float('nan'):.3f}")
        ok &= (norm is None or float(np.abs(mut - norm).max()) > 1e-6) and m17_raw(pr, test, mut) != m17_raw(pr, test, full)
    # ансамбль под слоями: шаг 2020 зерна 42 — полный / честный b=1 / мутант (остальные шаги — полный набор)
    ens = {}
    for nm, steps in (("полный b=0", {}), ("честный b=1", {2020: ("main", 1)}), ("мутант maxtgt", {2020: ("mut_maxtgt", 1)})):
        if nm == "честный b=1" and not L.path_of("main", "F3", 2020, 42, 1).exists():
            continue
        f3, mo = w.lnf_steps("F3", 42, steps), w.lnf_steps("MON", 42, steps)
        ens[nm] = w.m17(w.stages(f3, mo)["CAL"], (w.D["date"].dt.year == 2020).to_numpy())
    print("   ансамбль F3+MON зерна 42 под слоями, М17 2020:", {k: round(v, 4) for k, v in ens.items()})
    ok &= ens["мутант maxtgt"] != ens["полный b=0"]
    return ok


def part_leak(pr, X, ylog, cols) -> bool:
    ok, fit, test = True, *L.split(pr, 2020)
    full = np.load(L.path_of("full", "F3", 2020, 42, 0))
    base = m17_raw(pr, test, full)
    first_half = (pr["date"].iloc[test] <= pd.Timestamp(2020, 6, 30)).to_numpy()
    for tag in ("leakA", "leakB"):
        extra = (np.flatnonzero(((pr["tp"] <= pd.Timestamp(2019, 12, 31)) & (pr["tp"] > pd.Timestamp(2018, 12, 31))).to_numpy()) if tag == "leakA"
                 else np.flatnonzero(((pr["date"].dt.year == 2020) & (pr["date"] <= pd.Timestamp(2020, 6, 30))).to_numpy()))
        msg = ""
        try:
            L.check_window(pr, np.union1d(fit, extra), test, 2020)
            caught = False
        except ValueError as e:
            caught = True
            msg = str(e)
        raw = np.load(L.path_of(f"mut_{tag}", "F3", 2020, 42, 0))
        print(f"C. мутант {tag} [F3, шаг 2020, зерно 42]: строк добавлено {len(extra)}; мой check_window отказывает: {caught} ({msg[:70]}); M17 2020 сам член: полный {base:.4f} → мутант {m17_raw(pr, test, raw):.4f}"
              f"; на первой половине года теста: полный {m17_raw(pr, test, full, first_half):.4f} → мутант {m17_raw(pr, test, raw, first_half):.4f}")
        ok &= caught and m17_raw(pr, test, raw) != base
    return ok


def part_avg(w) -> bool:
    if not all(L.path_of("main", m, Y, s, 16).exists() for m in L.MEMBERS for Y in L.YEARS for s in L.SEEDS):
        print("D. мутанты усреднения: основные 480 ещё не готовы — пропуск")
        return True
    import pickle
    S = pickle.load(open(L.SCR / "g4_state.pkl", "rb"))["S"]
    spec = [("main", s, b) for s in L.SEEDS for b in range(1, L.B + 1)]
    arith = {m: np.log(np.mean([L.f_of(w.raw_all(t, m, s, b)[w.pos]) for (t, s, b) in spec], axis=0)) for m in L.MEMBERS}
    only_b1 = {m: np.mean([np.log(L.f_of(w.raw_all("main", m, s, 1)[w.pos])) for s in L.SEEDS], axis=0) for m in L.MEMBERS}
    seed42 = {m: np.mean([np.log(L.f_of(w.raw_all("main", m, 42, b)[w.pos])) for b in range(1, L.B + 1)], axis=0) for m in L.MEMBERS}
    ok = True
    for nm, lf in (("среднее F вместо ln F", arith), ("одно зерно вместо трёх (42), 16 реализаций", seed42), ("одна реализация b=1 вместо 16 (три зерна)", only_b1)):
        f = w.stages(lf["F3"], lf["MON"])["CAL"]
        d = float(np.abs(np.log(f) - np.log(S["BAG"])).max())
        print(f"D. мутант усреднения «{nm}»: М17 dev {w.m17(f):.6f} (BAG {w.m17(S['BAG']):.6f}); max |Δ ln F| к моему BAG {d:.3e} — сверка G4 (допуск 1e-9) его отвергает: {d > 1e-9}")
        ok &= d > 1e-9
    return ok


def main() -> int:
    pr, X, ylog, cols = L.build_matrix()
    w = W.World(pr)
    ok = part_a(pr, ylog)
    ok &= part_bc(pr, ylog, w)
    ok &= part_leak(pr, X, ylog, cols)
    ok &= part_avg(w)
    print("G5:", "OK" if ok else "НЕ ЗАКРЫТ")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
