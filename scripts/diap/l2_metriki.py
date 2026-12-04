"""L2: пересчёт показателей S5/S6 из сохранённых позиций и сверка с напечатанным и файлами диссертации.

python3 scripts/diap/l2_metriki.py --check [--podhody ABCD] [--pisat]
  --pisat: записать docs/plany/diap/tables/l2_svod.csv, l2_po_bumagam_godam.csv, l2_sdelki.csv, l2_sdelki_svod.csv.
Код возврата 0 — расчёт исполнен и совпал с файлами диссертации; расхождение с напечатанным — строка таблицы.
"""
import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import l2_sdelki as K  # noqa: E402
import l2_vesa as V  # noqa: E402
import l2_yadro as Y  # noqa: E402

warnings.filterwarnings("ignore", category=RuntimeWarning)  # RP на вырожденной ковариации (см. отчёт)
OUT = Y.ROOT / "docs/plany/diap/tables"
# Напечатано (слова владельца, L2_metriki.md): Шарп по подходам и показатели подхода A.
PRINT_SH = {"S5": {"A": 1.28, "B": 1.23, "C": 1.39, "D": 1.39}, "S6": {"A": 2.06, "B": 2.03, "C": 2.31, "D": 2.47}}
PRINT_A = {"S5": {"ann_ret_pct": 1.8, "exposure": 1.1, "trades_yr": 0.7, "max_dd_pct": -1.9, "win_rate": 57.8},
           "S6": {"ann_ret_pct": 3.7, "exposure": 3.1, "trades_yr": 2.0, "max_dd_pct": -4.7, "win_rate": 61.4}}
PRINT_CORR = 0.21
# Схема весов, давшая напечатанное (perstrat_results.csv, best_weight по sharpe_trading; B — W1)
SCHEME = {"S5": {"A": "W2_InvVol", "B": "W1_EW", "C": "W3_RiskParity", "D": "W3_RiskParity"},
          "S6": {a: "W1_EW" for a in "ABCD"}}
W3_CAUSE = ("схема весов W3_RiskParity численно неустойчива (ранг ковариации 7–10 из 17): значение зависит от порядка вычислений; "
            "у проверяющего та же формула даёт C 1,388, при шуме 1e-15 — 0,73…1,22 (C) и 1,00…1,36 (D)")
CAUSE_SH = {"S5": "печать = лучшая по sharpe_trading схема весов из perstrat_results.csv (A: W2_InvVol, C/D: W3_RiskParity; B: W1_EW); "
                  "msp_results.csv (равные веса) даёт 1,217/1,230/1,182/1,221",
            "S6": "печать = равные веса (msp_results.csv, level per_strategy)"}


def read_files():
    f = Y.STR
    return {"msp": pd.read_csv(f / "msp/msp_results.csv"), "pers": pd.read_csv(f / "msp/perstrat_results.csv"),
            "ptk": pd.read_csv(f / "descriptive/per_ticker_stats.csv")}


def compute(strat, app, rf):
    d = Y.load_pos(app, strat)
    ew = Y.portfolio_ew(d, rf)
    res = {"d": d, "ew": ew, "m_ew": Y.metrics(ew), "w": {}}
    for s in Y.SCHEMES:
        p = V.portfolio_weighted(d, rf, s)
        res["w"][s] = (p, Y.metrics(p))
    res["tbl"] = Y.stats_table(d)
    res["tr"], res["parts"] = K.journal(d)
    return res


def stored_series_sharpe(strat, app, scheme):
    """Шарп из сохранённого ряда perstrat_daily_returns (excess_ret / std(total_ret)) и макс. расхождение с нашим рядом по годам."""
    f = Y.STR / f"msp/perstrat_daily_returns/{strat}_{app}_{scheme}_inst.csv"
    o = pd.read_csv(f, index_col=0, parse_dates=True)
    return float(o["excess_ret"].mean() * np.sqrt(Y.BPY) / o["total_ret"].std(ddof=1)), o


def rank_cause(printed, got, cause):
    return "в пределах округления печати до 0,01" if abs(printed - got) <= 0.0055 else cause


def def_rows(st, a, r, pr, sch):
    """Д7: два определения равных весов рядом (П2 п. 1); какое из двух вошло в печать."""
    e5, e5b = r["m_ew"]["sharpe"], r["w"]["W1_EW"][1]["sharpe"]
    taken = {"W1_EW": "печать S6 — stage5b (msp_results и perstrat_results совпадают до округления)"}.get(sch, f"печать — схема {sch}, не равные веса")
    return [[f"Шарп {st} {a}, равные веса, определение stage5 (среднее по бумагам со строкой на дату)", pr, round(e5, 3), round(e5 - pr, 3),
             "msp_results.csv; в таблице устойчивости (l2_ustojch_*.csv) взято ЭТО определение; " + taken],
            [f"Шарп {st} {a}, равные веса, определение stage5b (пропуск = 0, делитель 17)", pr, round(e5b, 3), round(e5b - pr, 3),
             "perstrat_results.csv, W1_EW; в таблицу устойчивости не взято"]]


def pozicii_rows(R, podhody):
    """П2 п. 3: доля прибыльных дней — среднее по бумагам, у которых были позиции; число бумаг без позиций."""
    rows = []
    for st in ("S5", "S6"):
        for a in podhody:
            t = R[(st, a)]["tbl"]
            w = t[t["exposure"] > 0]
            rows.append([f"win_rate {st} {a}, среднее по бумагам с позициями (без бумаг без позиций)", "", round(w.win_rate.mean(), 2), "",
                         f"{len(w)} из {len(t)} бумаг; бумаги без позиций: {', '.join(sorted(t[t['exposure'] == 0].ticker)) or 'нет'}"
                         + ("; печать 57,8 % включает их нулями" if (st, a) == ("S5", "A") else "")])
            rows.append([f"Бумаг без позиций {st} {a}", "", len(t) - len(w), "", "из 17; входят в среднее показателей нулями"])
    return rows


def svod_rows(R, rf, podhody):
    rows = []
    for st in ("S5", "S6"):
        for a in podhody:
            r = R[(st, a)]
            sch = SCHEME[st][a]
            got = r["w"][sch][1]["sharpe"]
            sser = stored_series_sharpe(st, a, sch)[0]
            pr = PRINT_SH[st][a]
            cause = rank_cause(pr, got, CAUSE_SH[st])
            if sch == "W3_RiskParity":
                cause = W3_CAUSE + f"; сохранённый ряд даёт {sser:.3f}; наш расчёт по формуле {got:.3f} (см. l2_w3_neustojchivost.csv)"
            rows.append([f"Шарп {st} {a} ({sch})", pr, round(got, 3), round(got - pr, 3), cause])
            rows += def_rows(st, a, r, pr, SCHEME[st][a])
        if "A" in podhody:
            A = R[(st, "A")]
            t = A["tbl"]
            mean = {"ann_ret_pct": t.ann_ret_pct.mean(), "exposure": t.exposure.mean(), "trades_yr": t.trades_yr.mean(),
                    "max_dd_pct": -t.max_dd_pct.mean(), "win_rate": t.win_rate.mean()}
            why = {"ann_ret_pct": "среднее по 17 бумагам годовой чистой доходности бумаги (per_ticker_stats.csv); портфельная доходность с ставкой — 15,67 %/17,27 % (ann_ret в msp_results)",
                   "exposure": "среднее |позиция| по бумагам; совпадает с портфельной экспозицией",
                   "trades_yr": "среднее по 17 бумагам числа входов (из нуля в позицию) в год на бумагу; бумаги без сделок входят нулями",
                   "max_dd_pct": "печать = среднее по 17 бумагам просадки бумаги (знак минус), не просадка портфеля (портфель: "
                                 f"−{A['m_ew']['max_dd']:.2f} %, msp_results.csv max_dd)",
                   "win_rate": "доля прибыльных ДНЕЙ среди дней с позицией (не сделок), среднее по бумагам, нули включены"}
            for k, pv in PRINT_A[st].items():
                rows.append([f"{k} {st} A", pv, round(mean[k], 2), round(mean[k] - pv, 2), why[k] if abs(mean[k] - pv) <= 0.06 else "не воспроизведено"])
    if "A" in podhody:
        rows.append(["Корреляция S5–S6 (A)", PRINT_CORR] + corr_row(R))
    rows += pozicii_rows(R, podhody)
    return pd.DataFrame(rows, columns=["pokazatel", "napechatano", "vosproizvedeno", "rashozhdenie", "prichina"])


def corr_row(R):
    a, b = R[("S5", "A")]["ew"], R[("S6", "A")]["ew"]
    c = {k: float(a[k].corr(b[k])) for k in ("portfolio_return", "portfolio_total", "excess")}
    best = min(c, key=lambda k: abs(c[k] - PRINT_CORR))
    text = "; ".join(f"{k} {v:.3f}" for k, v in c.items())
    return [round(c[best], 3), round(c[best] - PRINT_CORR, 3), f"по дневным рядам EW: {text}"]


def check_files(R, files, podhody):
    bad = []
    ohlcv = pd.read_parquet(Y.STR / "data/ohlcv_daily_full.parquet")
    for (st, a), r in R.items():
        err = np.abs(Y.gross_from_prices(r["d"], ohlcv) - r["d"]["daily_gross_return"].values).max()
        if err > 1e-6:  # сохранённые доходности округлены (наблюдено: до 1,03e-7, S5 B)
            bad.append(f"{st} {a}: daily_gross_return ≠ позиция·ln(C[t+1]/C[t]), макс. {err:.2e}")
        m = files["msp"]
        row = m[(m.strategy == st) & (m.approach == a) & (m.comm == Y.COMM) & (m.level == "per_strategy")].iloc[0]
        for k_f, k_m in (("sharpe", "sharpe"), ("sharpe_trading", "sharpe_trading"), ("max_dd", "max_dd"), ("exposure", "exposure")):
            if abs(row[k_f] - r["m_ew"][k_m]) > (0.0055 if k_f == "max_dd" else 0.0015) + (0.05 if k_f == "exposure" else 0):
                bad.append(f"{st} {a} {k_f}: файл {row[k_f]} ≠ {r['m_ew'][k_m]:.3f}")
        pt = files["ptk"]
        pt = pt[(pt.strategy == st) & (pt.approach == a) & (pt.comm == Y.COMM)].set_index("ticker")
        t = r["tbl"].set_index("ticker")
        for k in ("trades_yr", "max_dd_pct", "win_rate", "ann_ret_pct"):
            if (pt[k] - t[k].round(2)).abs().max() > 0.06:
                bad.append(f"{st} {a} per_ticker {k}")
        pers = files["pers"]
        for s in ("W1_EW", "W2_InvVol", "W3_RiskParity"):
            f = pers[(pers.strategy == st) & (pers.approach == a) & (pers.comm == Y.COMM) & (pers.weight_scheme == s)].iloc[0]
            if s != "W3_RiskParity" and abs(f.sharpe_excess - r["w"][s][1]["sharpe"]) > 0.0015:
                bad.append(f"{st} {a} {s}: файл {f.sharpe_excess} ≠ {r['w'][s][1]['sharpe']:.3f}")
    return bad


def write_tables(R, rf, podhody, svod):
    OUT.mkdir(parents=True, exist_ok=True)
    svod.to_csv(OUT / "l2_svod.csv", index=False)
    po, tr_all, sv = [], [], []
    for (st, a), r in R.items():
        by = Y.stats_table(r["d"], by_year=True)
        for k, v in (("strategiya", st), ("podhod", a)):
            by.insert(0, k, v)
        po.append(by)
        t = r["tr"].copy()
        t.insert(0, "podhod", a)
        t.insert(0, "strategiya", st)
        tr_all.append(t)
        sv += K.svod_sdelok(st, a, r["d"], r["tr"])
    pd.concat(po).round(4).to_csv(OUT / "l2_po_bumagam_godam.csv", index=False)
    pd.concat(tr_all).round(6).to_csv(OUT / "l2_sdelki.csv", index=False)
    pd.DataFrame(sv).to_csv(OUT / "l2_sdelki_svod.csv", index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--podhody", default="ABCD")
    ap.add_argument("--pisat", action="store_true")
    args = ap.parse_args()
    rf = Y.load_rf_stored()
    pods = args.podhody
    R = {(st, a): compute(st, a, rf) for st in ("S5", "S6") for a in pods}
    svod = svod_rows(R, rf, pods)
    bad = check_files(R, read_files(), pods)
    if args.pisat:
        write_tables(R, rf, pods, svod)
    print(svod.to_string(index=False, max_colwidth=60))
    print("\n".join(bad) if bad else "OK")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
