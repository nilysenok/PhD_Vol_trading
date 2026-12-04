"""L6: справочные строки и сверка П1 с файлами печати (per_ticker_stats, msp_results, perstrat_results, l2_ustojch_bumagi)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import l6_dop as Dop  # noqa: E402
import l6_raschet as R  # noqa: E402
import l6_vhod as I  # noqa: E402
from l6_stavka import EW, W2, slit, stroki_hvosta, stroki_klyuch  # noqa: E402
from l6_stavka import stroka as _stroka  # noqa: E402

Y = R.Y


def _bez_pechat(d, rf, per, st):
    """S5 без каждой бумаги по схеме печати W2_InvVol: веса пересчитываются без исключённой по той же формуле (stage5b)."""
    yrs = Y.OOS_YEARS if per == "P1" else R.YEARS
    base = Y.metrics(R.portfel_pechat(st, d, rf, yrs))
    rows = [_stroka("baza_skhema_pechati", per, st, W2, "", base, base)]
    for tk in sorted(d["ticker"].unique()):
        m = Y.metrics(R.portfel_pechat(st, d[d["ticker"] != tk], rf, yrs))
        rows.append(_stroka("bez_bumagi", per, st, W2, tk, m, base))
    return rows


def _stage5(d, rf, tk=None):
    """Определение stage5 (среднее по бумагам со строкой на дату) — только для сверки с msp_results и l2_ustojch_bumagi."""
    return Y.metrics(Y.portfolio_ew(d if tk is None else d[d["ticker"] != tk], rf))


def _stroki(dd, rf):
    """(а) равные веса W1_EW (делитель 17); (б) без каждой бумаги — равные веса (делитель 16) и для S5 схема печати W2_InvVol;
    диагностика ставки по датам вступления (ряд `rf` до 2025, основной — после); ставка хвоста как в конце 2025 (l6_stavka). Всё —
    при одном ряду `rf`. stage5 — отдельный столбец."""
    rows, rf_diag = [], I.stavka_diagnostika(rf)
    for per in ("P1", "P2"):
        for st in ("S5", "S6"):
            d = dd[per][st]
            base = Y.metrics(R.portfel_ravnye(d, rf))
            rows.append(_stroka("ravnye_17", per, st, EW, "", base, base, _stage5(d, rf)))
            rows += [_stroka("bez_bumagi", per, st, EW, tk, R.bez_bumagi(d, rf, tk), base, _stage5(d, rf, tk),
                             *Dop.primechanie_bez_pozicij(d, rf, tk)) for tk in sorted(d["ticker"].unique())]
            rows += _bez_pechat(d, rf, per, st) if st == "S5" else []  # у S6 «без бумаги» — только равные веса, как в L6
    for st in ("S5", "S6"):
        d = dd["P1"][st]
        schemes = [(EW, lambda r: R.portfel_ravnye(d, r))]
        if st == "S5":  # у S6 схема печати = равные веса (строка выше)
            schemes.append((W2, lambda r: R.portfel_pechat(st, d, r, Y.OOS_YEARS)))
        for sk, f in schemes:
            rows.append(_stroka("diagnostika_stavka_vstuplenie", "P1", st, sk, "", Y.metrics(f(rf_diag)), Y.metrics(f(rf))))
    return rows + stroki_hvosta(dd, rf)


def spravochnye(dd, rf, rf2):
    """Справочная таблица: каждая строка — при основном ряду `rf` и при ряде диссертации `rf2` (двойники `*_ryad_dissertacii`, slit);
    строки «основной ряд против ряда диссертации» (stroki_klyuch) — в конце."""
    osn, dis = _stroki(dd, rf), _stroki(dd, rf2)
    if len(osn) != len(dis):
        raise ValueError(f"справочных строк при двух рядах разное число: {len(osn)} и {len(dis)}")
    return pd.DataFrame([slit(a, b) for a, b in zip(osn, dis)] + stroki_klyuch(dd, rf, rf2))


def _ok(mine, theirs, dec):
    return abs(mine - theirs) <= 0.5 * 10 ** (-dec) + 1e-9


def sverit_per_ticker(tbl, st):
    bad = []
    pt = pd.read_csv(I.F_PTK)
    pt = pt[(pt.strategy == st) & (pt.approach == "A") & (pt.comm == Y.COMM)].set_index("ticker")
    cols = {"sharpe_trading": ("sharpe_trading", 3), "ann_ret_pct": ("ann_ret_pct", 2), "exposure": ("exposure", 1),
            "trades_yr": ("trades_yr", 1), "max_dd_pct": ("max_dd_pct", 2), "win_rate": ("win_rate_dney", 1)}
    t = tbl.set_index("ticker")
    if set(pt.index) != set(t.index):
        bad.append(f"{st} per_ticker: набор бумаг {sorted(set(pt.index) ^ set(t.index))}")
    for tk in t.index.intersection(pt.index):
        if int(pt.loc[tk, "n_days"]) != int(t.loc[tk, "n_days"]):
            bad.append(f"{st} {tk} n_days: файл {pt.loc[tk, 'n_days']} ≠ {t.loc[tk, 'n_days']}")
        for k, (c, dec) in cols.items():
            if not _ok(float(t.loc[tk, c]), float(pt.loc[tk, k]), dec):
                bad.append(f"{st} {tk} {k}: файл {pt.loc[tk, k]} ≠ {t.loc[tk, c]:.4f}")
    return bad


def sverit_msp(st, d, rf):
    m = pd.read_csv(I.F_MSP)
    row = m[(m.strategy == st) & (m.approach == "A") & (m.comm == Y.COMM) & (m.level == "per_strategy")].iloc[0]
    me = Y.metrics(Y.portfolio_ew(d, rf))
    pairs = (("sharpe", "sharpe", 3), ("sharpe_trading", "sharpe_trading", 3), ("max_dd", "max_dd", 2),
             ("ann_ret", "ann_ret", 2), ("ann_vol", "ann_vol", 2), ("exposure", "exposure", 1))
    return [f"{st} msp_results {a}: файл {row[a]} ≠ {me[b]:.4f}" for a, b, dec in pairs if not _ok(me[b], float(row[a]), dec)]


def sverit_perstrat(st, d, rf):
    f = pd.read_csv(I.F_PERSTRAT)
    bad = []
    for s in ("W1_EW", "W2_InvVol"):
        row = f[(f.strategy == st) & (f.approach == "A") & (f.comm == Y.COMM) & (f.weight_scheme == s)].iloc[0]
        me = Y.metrics(R.portfel_vesa(d, rf, s, Y.OOS_YEARS))
        for a, b, dec in (("sharpe_excess", "sharpe", 2), ("sharpe_trading", "sharpe_trading", 2), ("ann_ret", "ann_ret", 2),
                          ("max_dd", "max_dd", 2), ("exposure", "exposure", 1)):
            if not _ok(me[b], float(row[a]), dec):
                bad.append(f"{st} perstrat {s} {a}: файл {row[a]} ≠ {me[b]:.4f}")
    return bad


def sverit_skhema_pechati(st, port):
    """Шарп в своде (портфель схемы печати) = строка perstrat_results.csv своей схемы: S5 W2_InvVol, S6 W1_EW."""
    f = pd.read_csv(I.F_PERSTRAT)
    row = f[(f.strategy == st) & (f.approach == "A") & (f.comm == Y.COMM) & (f.weight_scheme == R.SHEMA_PECHATI[st])].iloc[0]
    me = Y.metrics(port)["sharpe"]
    return [] if _ok(me, float(row["sharpe_excess"]), 2) else [f"{st} Шарп схемы печати {me:.4f} ≠ perstrat {row['sharpe_excess']}"]


def sverit_ustojch(sprav):
    """П1: «без бумаги» из spravochnye совпадает с l2_ustojch_bumagi.csv (5 знаков)."""
    u = pd.read_csv(I.F_USTOJ)
    u = u[(u.podhod == "A") & (u.tip == "bez_odnoj_bumagi") & (u.klyuch != "svodka")]
    bad = []
    for st in ("S5", "S6"):
        sel = (sprav.tip == "bez_bumagi") & (sprav.period == "P1") & (sprav.strategiya == st) & (sprav.skhema == EW)
        mine = sprav[sel].set_index("isklyucheno")["sharpe_srednee_ryad_dissertacii"]  # stage5 при ряде диссертации, как в l2_ustojch
        th = u[u.strategiya == st].set_index("klyuch")["sharpe"]
        if set(mine.index) != set(th.index):
            bad.append(f"{st} l2_ustojch: набор бумаг")
        bad += [f"{st} l2_ustojch без {tk}: файл {th[tk]} ≠ {mine[tk]:.5f}" for tk in mine.index.intersection(th.index)
                if abs(mine[tk] - th[tk]) > 1.5e-5]
    return bad


def sverit_delitel(sprav):
    """«Без бумаги без позиций» (равные веса): Шарп строки = Шарп базового портфеля × n/(n−1) (число в столбце chislo)."""
    s = sprav[sprav["primechanie"].fillna("").str.startswith(Dop.NET_POZ) & (sprav["skhema"] == EW)]
    return [f"{r.period} {r.strategiya} без {r.isklyucheno}: Шарп {r.sharpe_stavka:.6f} ≠ базовый × n/(n−1) {r.chislo:.6f}"
            for r in s.itertuples() if not abs(r.sharpe_stavka - r.chislo) <= 1e-9]


def sverit_p1_p2(p1, p2):
    """П2 на 2022–2025 совпадает с wf_positions_A: те же (бумага, дата), позиция, daily_gross_return."""
    bad, info = [], []
    for st in ("S5", "S6"):
        b = p2[st][p2[st]["date"] <= I.P1_END]
        m = p1[st].merge(b, on=["ticker", "date"], how="outer", suffixes=("_wf", "_l4"), indicator=True)
        n_both = int((m["_merge"] == "both").sum())
        dp = float((m["position_wf"] - m["position_l4"]).abs().max())
        dg = float((m["daily_gross_return_wf"] - m["daily_gross_return_l4"]).abs().max())
        info.append(f"{st}: общих строк {n_both}, только wf {int((m['_merge'] == 'left_only').sum())}, "
                    f"только L4 {int((m['_merge'] == 'right_only').sum())}, max|Δpos| {dp:.1e}, max|Δgross| {dg:.1e}")
        if n_both != len(p1[st]) or len(m) != n_both or dp > 0 or dg > 0:
            bad.append(f"{st}: П2 на 2022–2025 ≠ wf_positions_A ({info[-1]})")
    return bad, info


def sverit_ceny(dd):
    """daily_gross_return = позиция·ln(C[t+1]/C[t]) (docs/fastbt_spec.md:69); цены только ≤ 03.02.2026."""
    oh, bad, info = I.ceny(), [], []
    for per in ("P1", "P2"):
        for st in ("S5", "S6"):
            d = dd[per][st]
            err = float(np.abs(Y.gross_from_prices(d, oh) - d["daily_gross_return"].values).max())
            info.append(f"{per} {st}: max|gross − pos·ln(C[t+1]/C[t])| = {err:.2e}")
            if err > 1e-6:
                bad.append(info[-1])
    return bad, info
