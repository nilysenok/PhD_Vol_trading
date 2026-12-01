"""Р8c-CAL: устойчивость механизма (а) «длинный перерыв» и теоретические формулы без подгонки → `ROB_CAL.csv`, `BRK_DATES.csv`; stdout.

1. Даты t⁺ класса BRK4 (перерыв ≥ 4 календарных дней) по вкладу в М17 (h1, h5, h22).
2. Годы: Δ М17 оракула класса и PIT-слоя BRK4 / BRK4O к базе по годам dev.
3. Без даты 2020-03-10 (перерыв 07–09.03.2020, обвал нефти 09.03): Δ на ключе без этой даты t⁺ (и база, и слой).
4. Формулы без параметров (вложение: нет пропущенных будних дней → база побитно):
   - BRKon: F = F⁰ + n_miss · v_on — n_miss = будних дней (пн–пт) строго между предыдущей сессией и t⁺; v_on — PIT-среднее r_on²
     бумаги за 252 прошлые сессии ≤ d с перерывом 1 день (минимум 60, иначе слой 0). Теория: ночной член накапливается по пропущенным
     торговым дням мира как ночь обычного дня;
   - BRKday: F = F⁰ · (1 + n_miss) — пропущенный день несёт дисперсию полного дня (верхняя теоретическая граница).
Запуск: OMP_NUM_THREADS=2 CAL_CACHE=<каталог> python3 -W ignore docs/otchety/gl3v/T4/CAL/diag/rob.py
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

SHOCK = np.datetime64("2020-03-10")


def pct(a, b):
    return 100.0 * (1.0 - a / b)


def n_missed(target: np.ndarray) -> np.ndarray:
    p = C.prev_session(target)
    ok = ~np.isnat(p)
    out = np.zeros(len(target), int)
    pd_ = p[ok].astype("datetime64[D]")
    td = target[ok].astype("datetime64[D]")
    out[ok] = np.busday_count(pd_ + 1, td)      # будни строго между p и t⁺
    return out


def v_on_pit() -> pd.DataFrame:
    """(ticker, date) → v_on: среднее r_on² сессий бумаги ≤ date с перерывом 1 день, окно 252 сессии, минимум 60."""
    db = C.day_bars()[["ticker", "date", "r_on"]].copy()
    db["date"] = pd.to_datetime(db["date"])
    k = MX.brk_days(db["date"].to_numpy("datetime64[ns]"))
    db["x"] = np.where(k == 1, db["r_on"] ** 2, np.nan)
    db = db.sort_values(["ticker", "date"])
    db["v_on"] = db.groupby("ticker")["x"].transform(lambda s: s.rolling(252, min_periods=60).mean())
    return db[["ticker", "date", "v_on"]]


def m17_years(fr, lnf):
    y = fr["y"].to_numpy(float)
    r = y / np.exp(lnf)
    q = r - np.log(r) - 1
    d = pd.DataFrame({"yr": fr["date"].dt.year, "tk": fr["ticker"], "q": q})
    return d.groupby(["yr", "tk"])["q"].mean().groupby("yr").mean()


def main():
    rows, dates = [], []
    von = v_on_pit()
    for h in C.HS:
        fr = C.base(h)
        lnf = fr["lnf"].to_numpy(float)
        pool = fr["g2"].to_numpy(float) <= 0
        tp = fr["tp"].to_numpy("datetime64[ns]")
        M0 = C.m17(fr, lnf)
        y = fr["y"].to_numpy(float)
        q0 = MX.qlike(y, lnf)
        ntk = fr.groupby("ticker")["ticker"].transform("size").to_numpy()
        for mid in ("BRK4", "BRK4O"):
            m = MX.MECHS[mid][2](fr, tp) & pool
            lo, lp = MX.oracle_class(fr, lnf, m), MX.pit_shift(fr, lnf, m, "l", pool)
            if mid == "BRK4":
                g = pd.DataFrame({"tp": tp[m], "c": (q0 / ntk / 17)[m], "u": (np.log(y) - lnf)[m]}).groupby("tp").agg(n=("c", "size"), contrib=("c", "sum"), lnu=("u", "mean"))
                g["share_class_pct"] = 100 * g["contrib"] / g["contrib"].sum()
                g["share_m17_pct"] = 100 * g["contrib"] / M0
                g = g.sort_values("contrib", ascending=False).reset_index()
                g.insert(0, "h", h)
                dates.append(g)
                print(f"\nh{h} BRK4: дат {len(g)}; топ-5 по вкладу в М17:\n" + g.head(5).to_string(index=False))
            yb, yo, yp = m17_years(fr, lnf), m17_years(fr, lo), m17_years(fr, lp)
            for yr in yb.index:
                rows.append(dict(h=h, row=mid, cut=f"год {yr}", orc_pct=pct(yo[yr], yb[yr]), pit_pct=pct(yp[yr], yb[yr])))
            keep = tp != SHOCK
            fk = fr[keep].reset_index(drop=True)
            Mk = C.m17(fk, lnf[keep])
            mr = DEC.mde_row(fk, h, lnf[keep], lp[keep])
            rows.append(dict(h=h, row=mid, cut="без t⁺ = 2020-03-10", orc_pct=pct(C.m17(fk, lo[keep]), Mk), pit_pct=pct(C.m17(fk, lp[keep]), Mk), p_dm=mr["p_dm"], mde50_pct=mr["mde50_pct"]))
            # оракул класса, оценённый без 2020-03-10 (множитель не видит шока), применённый ко всем строкам
            mm = m & keep
            r = (y / np.exp(lnf))[mm].mean()
            lo2 = np.where(m, lnf + np.log(r), lnf)
            rows.append(dict(h=h, row=mid, cut="оракул без 2020-03-10 в оценке, все строки", orc_pct=pct(C.m17(fr, lo2), M0)))
            rows.append(dict(h=h, row=mid, cut="всё dev", orc_pct=pct(C.m17(fr, lo), M0), pit_pct=pct(C.m17(fr, lp), M0)))
            print(f"h{h} {mid}: всё ORc {pct(C.m17(fr, lo), M0):+.2f} PIT {pct(C.m17(fr, lp), M0):+.2f}; без 2020-03-10 ORc {rows[-3]['orc_pct']:+.2f} PIT {rows[-3]['pit_pct']:+.2f} p {mr['p_dm']:.3f}; "
                  f"оракул без шока в оценке {rows[-2]['orc_pct']:+.2f}; годы PIT {[round(r_['pit_pct'], 2) for r_ in rows if r_['h'] == h and r_['row'] == mid and r_['cut'].startswith('год')]}")
        # формулы без параметров
        nm = n_missed(tp)
        v = fr[["ticker", "date"]].merge(von, on=["ticker", "date"], how="left")["v_on"].to_numpy(float)
        act = (nm > 0) & pool & np.isfinite(v)
        for name, lf in (("BRKon", np.where(act, np.log(np.exp(lnf) + nm * np.nan_to_num(v)), lnf)),
                         ("BRKday", np.where((nm > 0) & pool, lnf + np.log1p(nm), lnf))):
            mr = DEC.mde_row(fr, h, lnf, lf)
            keep = tp != SHOCK
            fk = fr[keep].reset_index(drop=True)
            mk = DEC.mde_row(fk, h, lnf[keep], lf[keep])
            yb, yl = m17_years(fr, lnf), m17_years(fr, lf)
            rows.append(dict(h=h, row=name, cut="всё dev", n=int(((lf != lnf)).sum()), pit_pct=pct(C.m17(fr, lf), M0), p_dm=mr["p_dm"], mde50_pct=mr["mde50_pct"], mde80_pct=mr["mde80_pct"],
                             years=" ".join(f"{pct(yl[k], yb[k]):+.2f}" for k in yb.index)))
            rows.append(dict(h=h, row=name, cut="без t⁺ = 2020-03-10", pit_pct=pct(C.m17(fk, lf[keep]), C.m17(fk, lnf[keep])), p_dm=mk["p_dm"], mde50_pct=mk["mde50_pct"]))
            print(f"h{h} {name}: строк {rows[-2]['n']}, Δ {rows[-2]['pit_pct']:+.2f} % p {mr['p_dm']:.3f} MDE50 {mr['mde50_pct']:.2f}; годы {rows[-2]['years']}; без 2020-03-10 {rows[-1]['pit_pct']:+.2f} p {mk['p_dm']:.3f}")
        print(f"h{h}: n_miss по строкам {dict(zip(*np.unique(nm[pool], return_counts=True)))}")
        # все механизмы: без t⁺ в окне шока 2020-02-01…2020-04-30 (историческая стресс-проверка — изученный период)
        keep = (tp < np.datetime64("2020-02-01")) | (tp > np.datetime64("2020-04-30"))
        fk = fr[keep].reset_index(drop=True)
        Mk = C.m17(fk, lnf[keep])
        pa, oa = lnf.copy(), lnf[keep].copy()
        for mid, (_, _, f) in MX.MECHS.items():
            m = f(fr, tp) & pool
            if not m.any():
                continue
            if mid not in ("EXPI_CAL", "BRK4NY", "BRK4O"):
                pa = MX.pit_shift(fr, pa, m, "l", pool)
                oa = MX.oracle_class(fk, oa, (m & keep)[keep])
            lo, lp = MX.oracle_class(fr, lnf, m), MX.pit_shift(fr, lnf, m, "l", pool)
            mo = m & keep
            lo2 = MX.oracle_class(fk, lnf[keep], mo[keep])
            rows.append(dict(h=h, row=mid, cut="без t⁺ 2020-02…04", n=int(mo.sum()), orc_pct=pct(C.m17(fk, lo2), Mk), pit_pct=pct(C.m17(fk, lp[keep]), Mk),
                             share_m17_pct=100 * C.m17(fk, lnf[keep], mo[keep]) / Mk))
        mr = DEC.mde_row(fk, h, lnf[keep], pa[keep])
        rows.append(dict(h=h, row="ALL", cut="без t⁺ 2020-02…04", n=int((oa != lnf[keep]).sum()), orc_pct=pct(C.m17(fk, oa), Mk), pit_pct=pct(C.m17(fk, pa[keep]), Mk), p_dm=mr["p_dm"], mde50_pct=mr["mde50_pct"]))
        print(pd.DataFrame([r for r in rows if r["h"] == h and r["cut"] == "без t⁺ 2020-02…04"])[["row", "n", "share_m17_pct", "orc_pct", "pit_pct"]].round(2).to_string(index=False))
    pd.DataFrame(rows).to_csv(C.OUT / "ROB_CAL.csv", index=False, float_format="%.6g")
    pd.concat(dates).to_csv(C.OUT / "BRK_DATES.csv", index=False, float_format="%.6g")


if __name__ == "__main__":
    main()
