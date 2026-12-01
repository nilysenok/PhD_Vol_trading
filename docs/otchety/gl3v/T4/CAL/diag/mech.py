"""Р8c-CAL: механизмы календаря над гибридом + K1 на dev (h1, h5, h22) → `MECH_CAL.csv`, `WIN_CAL.csv`, `NIGHT_CAL.csv`; stdout.

Для каждого механизма и h (строки K1 с g² > 0 исключены из класса и из пула оценки):
- n — строк класса, share_rows_pct; share_m17_pct — доля М17 на строках класса (= ORy, потолок любой поправки этих строк);
- mean_lnu_ev / mean_lnu_rest — средняя ошибка уровня ln(y/F) на строках класса / прочих; ratio = r̄_ev / r̄_rest (r = y/F);
- orc_pct — оракул класса (общий множитель r̄_ev в выборке dev);
- pit_pct (основной: среднее ln, как HG1 C9) и pit_a_pct (отношение средних) — PIT-слой класса по закрытым парам до месяца строки;
  p_dm, se_pct, mde50_pct, mde80_pct — пара «PIT-слой против базы» (`t4k1.dec.mde_row`, STAT_CARD);
- pit_nopit_pct — тот же слой без условия известности события на d (только для сверки: мутант № 35/94).
Запуск из корня копии: OMP_NUM_THREADS=2 CAL_CACHE=<каталог> python3 -W ignore docs/otchety/gl3v/T4/CAL/diag/mech.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import callib as C  # noqa: E402
import mechs as MX  # noqa: E402
from models_v2.gl3v.t4k1 import dec as DEC  # noqa: E402

MDE_CARD = {1: (1.63, 2.70), 5: (0.91, 1.51), 22: (1.47, 2.44)}   # T4/MOSHCHNOST.md, гибрид против B0
WIN_J = {5: (0, 1, 2, 3, 4, 5), 22: (0, 1, 2, 3, 4, 5, 10, 21)}


def pct(a, b):
    return 100.0 * (1.0 - a / b)


def stats_row(fr, lnf, m, M0):
    y = fr["y"].to_numpy(float)
    u = np.log(y) - lnf
    r = np.exp(u)
    n = int(m.sum())
    if n == 0:
        return dict(n=0)
    return dict(n=n, share_rows_pct=100 * n / len(fr), share_m17_pct=100 * C.m17(fr, lnf, m) / M0,
                mean_lnu_ev=float(u[m].mean()), mean_lnu_rest=float(u[~m].mean()), ratio=float(r[m].mean() / r[~m].mean()),
                orc_pct=pct(C.m17(fr, MX.oracle_class(fr, lnf, m)), M0))


def years(fr, lnf, alt) -> dict:
    """R1 (б) для PIT-слоя: Δ М17 по годам dev 2017–2021 (внутри года — бумага), число лет лучше (Δ > 0) и худший год, %."""
    y = fr["y"].to_numpy(float)
    yr, tk = fr["date"].dt.year.to_numpy(), fr["ticker"].to_numpy()
    out = []
    for lf in (lnf, alt):
        q = MX.qlike(y, lf)
        out.append(pd.DataFrame({"yr": yr, "tk": tk, "q": q}).groupby(["yr", "tk"])["q"].mean().groupby("yr").mean())
    d = (1 - out[1] / out[0]) * 100
    d = d[(d.index >= 2017) & (d.index <= 2021)]
    return dict(pit_years=" ".join(f"{v:+.2f}" for v in d), years_better=int((d > 1e-12).sum()), worst_year_pct=float(d.min()))


def run_h(h: int, rows: list, win: list, verbose=True):
    fr = C.base(h)
    lnf = fr["lnf"].to_numpy(float)
    k1 = fr["g2"].to_numpy(float) > 0
    pool = ~k1
    M0 = C.m17(fr, lnf)
    tp = fr["tp"].to_numpy("datetime64[ns]")
    if verbose:
        print(f"\n######## h{h}: база гибрид + K1, М17 dev {M0:.5f}, строк {len(fr)}, строк K1 {int(k1.sum())}")
    pit_all = lnf.copy()
    orc_all = lnf.copy()
    for mid, (grp, desc, f) in MX.MECHS.items():
        m = f(fr, tp) & pool
        mn = f(fr, tp, pit=False) & pool
        s = stats_row(fr, lnf, m, M0)
        row = dict(h=h, mech=mid, group=grp, desc=desc, m17_base=M0, n_nopit=int(mn.sum()), **s)
        if s["n"] > 0:
            lp = MX.pit_shift(fr, lnf, m, "l", pool)
            la = MX.pit_shift(fr, lnf, m, "a", pool)
            ln_ = MX.pit_shift(fr, lnf, mn, "l", pool)
            mr = DEC.mde_row(fr, h, lnf, lp)
            row.update(pit_pct=pct(C.m17(fr, lp), M0), pit_a_pct=pct(C.m17(fr, la), M0), pit_nopit_pct=pct(C.m17(fr, ln_), M0),
                       n_pit_active=int(((lp != lnf) & m).sum()), p_dm=mr["p_dm"], se_pct=mr["se_pct"], mde50_pct=mr["mde50_pct"], mde80_pct=mr["mde80_pct"],
                       mde50_card=MDE_CARD[h][0], mde80_card=MDE_CARD[h][1], **years(fr, lnf, lp))
            if mid not in ("EXPI_CAL", "BRK4NY", "BRK4O"):     # объединение: без дублей (EXPI_CAL ≈ EXPI; BRK4 = NY + O)
                pit_all = MX.pit_shift(fr, pit_all, m, "l", pool)
                orc_all = MX.oracle_class(fr, orc_all, m)
        rows.append(row)
        if verbose:
            print(f"{mid:8s} n {s['n']:5d} доля М17 {s.get('share_m17_pct', 0):5.2f} % lnu {s.get('mean_lnu_ev', np.nan):+.3f}/{s.get('mean_lnu_rest', np.nan):+.3f} "
                  f"ORc {s.get('orc_pct', 0):+.2f} PIT {row.get('pit_pct', 0):+.2f} (a {row.get('pit_a_pct', 0):+.2f}) p {row.get('p_dm', np.nan):.3f} MDE {row.get('mde50_pct', np.nan):.2f}")
    # HG1 над HGT + K1 (класс перерыва 1 / 3 / иначе на всех строках)
    lh = MX.class_layer_hg1(fr, lnf)
    lh = np.where(k1, lnf, lh)
    mr = DEC.mde_row(fr, h, lnf, lh)
    rows.append(dict(h=h, mech="HG1", group="а", desc="HG1 (C9) над гибридом + K1: класс перерыва 1 / 3 / иначе, среднее ln, PIT", m17_base=M0, n=int(pool.sum()),
                     pit_pct=pct(C.m17(fr, lh), M0), p_dm=mr["p_dm"], se_pct=mr["se_pct"], mde50_pct=mr["mde50_pct"], mde80_pct=mr["mde80_pct"],
                     mde50_card=MDE_CARD[h][0], mde80_card=MDE_CARD[h][1], **years(fr, lnf, lh)))
    mr = DEC.mde_row(fr, h, lnf, pit_all)
    rows.append(dict(h=h, mech="ALL", group="все", desc="все механизмы вместе (PIT-слои последовательно; оракул — множители классов)", m17_base=M0,
                     n=int(((pit_all != lnf)).sum()), orc_pct=pct(C.m17(fr, orc_all), M0), pit_pct=pct(C.m17(fr, pit_all), M0), p_dm=mr["p_dm"], se_pct=mr["se_pct"],
                     mde50_pct=mr["mde50_pct"], mde80_pct=mr["mde80_pct"], mde50_card=MDE_CARD[h][0], mde80_card=MDE_CARD[h][1], **years(fr, lnf, pit_all)))
    if verbose:
        print(f"HG1      PIT {rows[-2]['pit_pct']:+.2f} p {rows[-2]['p_dm']:.3f};  ALL ORc {rows[-1]['orc_pct']:+.2f} PIT {rows[-1]['pit_pct']:+.2f} p {rows[-1]['p_dm']:.3f}")
    if h in WIN_J:
        for mid in MX.WIN_MECHS:
            f = MX.MECHS[mid][2]
            m0 = f(fr, tp) & pool
            for j in WIN_J[h]:
                tj = C.shift_sessions(tp, j) if j else tp
                mj = f(fr, tj) & pool & (~m0 if j else True)
                s = stats_row(fr, lnf, mj, M0)
                keep = (tp < np.datetime64("2020-02-01")) | (tp > np.datetime64("2020-04-30"))
                fk = fr[keep].reset_index(drop=True)
                mk = mj[keep]
                s["orc_nostress_pct"] = pct(C.m17(fk, MX.oracle_class(fk, lnf[keep], mk)), C.m17(fk, lnf[keep])) if mk.any() else 0.0
                win.append(dict(h=h, mech=mid, j=j, inside=bool(0 < j < h), **s))


def night_table(out: list):
    """h1: ночной член r_on² и y на строках по классу перерыва перед t⁺ (бары dev)."""
    fr = C.base(1)
    db = C.day_bars()[["ticker", "date", "r_on", "rv_all", "n_main"]].rename(columns={"date": "tp"})
    m = fr.merge(db, on=["ticker", "tp"], how="left", validate="one_to_one")
    k = MX.brk_days(m["tp"].to_numpy("datetime64[ns]"))
    m["cls"] = np.select([k == 1, k == 2, k == 3, k >= 4], ["1", "2", "3", ">=4"], "na")
    m = m[m["g2"] <= 0]
    m["on_share"] = m["r_on"] ** 2 / m["y"]
    m["yF"] = m["y"] / np.exp(m["lnf"])
    m["match"] = np.isclose(m["rv_all"], m["y"], rtol=1e-6)
    extra = m[(m["cls"] == ">=4") & (m["tp"] != pd.Timestamp("2020-03-10"))].assign(cls=">=4 без 2020-03-10")
    for c, g in pd.concat([m, extra]).groupby("cls"):
        out.append(dict(cls=c, n=len(g), on_share_median=float(g["on_share"].median()), on2_mean_x1e4=float(1e4 * (g["r_on"] ** 2).mean()),
                        y_mean_x1e4=float(1e4 * g["y"].mean()), yF_mean=float(g["yF"].mean()), lnu_mean=float(np.log(g["yF"]).mean()),
                        rv_match_share=float(g["match"].mean()), n_main_median=float(g["n_main"].median())))


def main():
    rows, win, night = [], [], []
    for h in C.HS:
        run_h(h, rows, win)
    night_table(night)
    pd.DataFrame(rows).to_csv(C.OUT / "MECH_CAL.csv", index=False, float_format="%.6g")
    pd.DataFrame(win).to_csv(C.OUT / "WIN_CAL.csv", index=False, float_format="%.6g")
    pd.DataFrame(night).to_csv(C.OUT / "NIGHT_CAL.csv", index=False, float_format="%.6g")
    print("\nNIGHT h1:\n" + pd.DataFrame(night).to_string(index=False))


if __name__ == "__main__":
    main()
