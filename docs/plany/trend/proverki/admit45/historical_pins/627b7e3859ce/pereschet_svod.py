"""Л7б: сводка пересчёта формулой диссертации (stage5c через sharpe_pech_lib) и сравнение с базой.

Импортирует sharpe_pech_lib, metriki_lib, pereschet_lib без правок. Читает только позиции (данные ≤ 27.02.2026).
Портфельные показатели — вариант ALL/EW (17 бумаг, равные веса), 2022–2025, ставка — ряд `sharpe_pech_lib` («macro»).
"""
import hashlib
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pereschet_lib as P  # noqa: E402
import pereschet_vhod as V  # noqa: E402
import sharpe_pech_lib as SP  # noqa: E402

KR_KIND = "macro"
COMM_LABEL = "inst"  # 0,05 %
START, END = pd.Timestamp("2022-01-01"), pd.Timestamp("2025-12-31")
PERIOD = "2022-2025"
POTOLOK_NOTE = "потолок: вариант выбран на тех же 2022–2025"
B_NOTE = "B: V4, с напечатанным несопоставим"
KEY = ["strategy", "approach"]
FULL_NAME = {"S3": "S3_Donchian", "S4": "S4_Supertrend"}
NET_COL = "sharpe_trading_net_all_ew_s5c"  # суффикс _s5c: определение stage5c/этого модуля; ≠ sharpe_portfolio (metriki_lib, Л2)
EW_COLS = ["sharpe_excess_all_ew", NET_COL, "sharpe_trading_gross_all_ew", "exposure_pct_all_ew"]
POT_COLS = ["potolok_variant", "potolok_sharpe_trading_gross_max15", "potolok_sharpe_excess_at_variant"]
NOTE_COLS = ["potolok_pometka", "primechanie_B"]
NEW_COLS = EW_COLS + POT_COLS + NOTE_COLS
NO_PORTFOLIO = ("портфельные показатели формулой диссертации не выведены: нужны все 17 бумаг, в позициях "
                "{n} ({have})")
L4_COLS = {"sharpe_excess_all_ew": "sharpe_excess", "sharpe_trading_gross_all_ew": "sharpe_trading",
           "exposure_pct_all_ew": "exposure"}


def is_full(pos):
    return set(pos["ticker"].unique()) == set(V.TICKERS)


def read_positions_dir(d):
    """Позиции из каталога: daily_positions.parquet (выход pereschet) или pos_<БУМАГА>.parquet (Л3; sha по c22a_sha.json)."""
    d = Path(d)
    f = d / "daily_positions.parquet"
    if f.is_file():
        pos = pd.read_parquet(f, filters=[("date", "<=", V.CUT)])
        pos["date"] = pd.to_datetime(pos["date"])
        return pos
    files = sorted(d.glob("pos_*.parquet"))
    if not files:
        raise P.PereschetError(f"{d}: нет ни daily_positions.parquet, ни pos_*.parquet")
    if d.resolve() == P.C22A.resolve():
        return P.load_c22a(V.TICKERS)
    pos = pd.concat([pd.read_parquet(x) for x in files], ignore_index=True)
    pos["date"] = pd.to_datetime(pos["date"])
    return P.L.clip_date(pos, "date")


def to_pech(pos):
    """Формат sharpe_pech_lib.read_c22a: по подходу, S3/S4, 2022-01-01 … 2025-12-31."""
    d = pos[(pos["tf"] == "daily") & (pos["date"] >= START) & (pos["date"] <= END)]
    d = d.assign(strategy=d["strategy"].map(SP.V4NAME), year=d["test_year"])
    d = d[d["strategy"].isin(SP.STRATS)]
    cols = ["date", "ticker", "strategy", "year", "position", "daily_gross_return"]
    return {a: d[d["approach"] == a][cols].reset_index(drop=True) for a in SP.APPS}


def rate_info():
    kr = SP.kr_series(KR_KIND)
    ser = hashlib.sha256(kr.to_csv().encode()).hexdigest()
    return kr, {"kind": KR_KIND, "file": str(SP.KR_MACRO.relative_to(SP.ROOT)), "file_sha256": SP.sha256(SP.KR_MACRO),
                "series_sha256": ser, "rows": len(kr), "last_date": str(kr.index.max().date()),
                "note": "ряд ставки из репозитория, как в sharpe_pech_lib; исходного файла ставки диссертации нет"}


def stage5c_variants(pech_pos, kr):
    """15 вариантов (3 выбора × 5 весов), комиссия inst, S3/S4 × A–D кодом stage5c (импорт без правки)."""
    with tempfile.TemporaryDirectory() as td:
        m = SP.load_stage5c(td)
        m.COMM_DAILY = {COMM_LABEL: m.COMM_DAILY[COMM_LABEL]}  # только inst (0,0005): строки «std» не нужны
        res, _ = m.run_part1(pech_pos, kr)
    return res


def net_trading_sharpe_ew(df, comm=0.0005):
    """Торговый Шарп после комиссии, ALL/EW: mean(net)·√252/std(net, ddof=1), net = Σ w_i (g_i − c·|Δp_i|), без ставки."""
    out = {}
    for s, g in df.groupby("strategy"):
        ret = g.pivot(index="date", columns="ticker", values="daily_gross_return").reindex(columns=V.TICKERS).fillna(0.0)
        pos = g.pivot(index="date", columns="ticker", values="position").reindex(columns=V.TICKERS).fillna(0.0)
        dp = np.abs(np.diff(pos.to_numpy(), axis=0, prepend=0.0))
        port = ((ret.to_numpy() - dp * comm) @ np.full(len(V.TICKERS), 1.0 / len(V.TICKERS)))
        sd = np.std(port, ddof=1)
        out[s] = float(np.mean(port) * np.sqrt(252) / sd) if sd > 1e-12 else 0.0
    return out


def portfolio_table(pos):
    """По (стратегия, подход): показатели ALL/EW и потолок. Бросает PereschetError, если бумаг не 17."""
    if not is_full(pos):
        have = sorted(pos["ticker"].unique())
        raise P.PereschetError(NO_PORTFOLIO.format(n=len(have), have=",".join(have)))
    kr, _ = rate_info()
    pech = to_pech(pos)
    var = stage5c_variants(pech, kr)
    var = var[var["comm_label"] == COMM_LABEL]
    rows = []
    for a in SP.APPS:
        net = net_trading_sharpe_ew(pech[a])
        for s in SP.STRATS:
            v = var[(var["strategy"] == s) & (var["approach"] == a)]
            ew = v[(v["selection"] == "ALL") & (v["weight_scheme"] == "EW")].iloc[0]
            best = v.loc[v["sharpe_trading"].idxmax()]
            rows.append({"strategy": FULL_NAME[s], "approach": a,
                         "sharpe_excess_all_ew": ew["sharpe_excess"], NET_COL: net[s],
                         "sharpe_trading_gross_all_ew": ew["sharpe_trading"], "exposure_pct_all_ew": ew["exposure"],
                         "potolok_variant": f"{best['selection']}/{best['weight_scheme']}",
                         "potolok_sharpe_trading_gross_max15": best["sharpe_trading"],
                         "potolok_sharpe_excess_at_variant": best["sharpe_excess"],
                         "potolok_pometka": POTOLOK_NOTE, "primechanie_B": B_NOTE if a == "B" else ""})
    return pd.DataFrame(rows)


def build_summary(pos):
    """Сводка Л6 (metriki_lib) + портфельные показатели диссертации на строке периода 2022-2025.
    Возвращает (summary, сообщение_о_пропуске | None)."""
    s = P.summary(pos)
    if not is_full(pos):
        have = sorted(pos["ticker"].unique())
        return s, NO_PORTFOLIO.format(n=len(have), have=",".join(have))
    t = portfolio_table(pos)
    t.insert(2, "period", PERIOD)
    return s.merge(t, on=KEY + ["period"], how="left"), None


def manifest_part(pos, skipped):
    m = {"sharpe_pech": {"formula": SP.DEFINITION, "variant": "ALL/EW, комиссия inst 0,05 %, период 2022-2025",
                         "potolok": POTOLOK_NOTE, "B": B_NOTE, "rate": rate_info()[1] if not skipped else None}}
    if skipped:
        m["sharpe_pech"]["skipped"] = skipped
    return m


def check_notes(s):
    """Пометки обязательны: потолок — «потолок: вариант выбран на тех же 2022–2025»; B — «с напечатанным несопоставим»."""
    if "potolok_variant" not in s.columns:
        return []
    pot = s[s["potolok_variant"].notna()]
    err = [f"потолок без пометки: {r.strategy} {r.approach}" for r in pot.itertuples() if r.potolok_pometka != POTOLOK_NOTE]
    err += [f"B без пометки о несопоставимости: {r.strategy}" for r in pot[pot["approach"] == "B"].itertuples()
            if r.primechanie_B != B_NOTE]
    return err


def check_svodka(d):
    """Пересборка из позиций каталога и побайтное сравнение с summary.csv. Ничего не пишет. Возвращает (ok, текст)."""
    d = Path(d)
    f = d / "summary.csv"
    if not f.is_file():
        return False, f"нет {f}"
    src = d
    if not (d / "daily_positions.parquet").is_file():  # выход --svodka: позиции — в каталоге-источнике из manifest.json
        src = Path(json.loads((d / "manifest.json").read_text())["source_dir"])
    s, _ = build_summary(read_positions_dir(src))
    notes = check_notes(pd.read_csv(f))
    same = s.to_csv(index=False) == f.read_text()
    return same and not notes, f"сверка {f} с пересборкой из позиций {src}" + "".join(f"\n  {x}" for x in notes)


def compare_l4(summary, l4_csv):
    """Сверка ALL/EW с файлом Л4 (variants_c22a.csv): максимум |Δ| по строкам (стратегия, подход)."""
    l4 = pd.read_csv(l4_csv)
    l4 = l4[(l4["selection"] == "ALL") & (l4["weight_scheme"] == "EW") & (l4["comm_label"] == COMM_LABEL)]
    l4 = l4.assign(strategy=l4["strategy"].map(FULL_NAME))
    j = summary[summary["period"] == PERIOD].merge(l4, on=KEY, suffixes=("", "_l4"))
    out = {c: float((j[c] - j[o]).abs().max()) for c, o in L4_COLS.items()}
    out["n"] = len(j)
    return out


def sravnit(base_pos, new_pos, sb=None, sn=None):
    """Таблица «стратегия × подход: на базе / на новых / разница» и доля дней с изменившейся позицией.
    sb, sn — готовые сводки (build_summary), если уже посчитаны."""
    sb = build_summary(base_pos)[0] if sb is None else sb
    sn = build_summary(new_pos)[0] if sn is None else sn
    cols = ["sharpe_excess_all_ew", NET_COL, "sharpe_trading_gross_all_ew", "exposure_pct_all_ew",
            "potolok_sharpe_trading_gross_max15"]
    b = sb[sb["period"] == PERIOD].set_index(KEY)
    n = sn[sn["period"] == PERIOD].set_index(KEY)
    rows = []
    for k in b.index.intersection(n.index):
        r = {"strategy": k[0], "approach": k[1], "share_days_position_changed": changed_share(base_pos, new_pos, *k)}
        for c in cols:
            r.update({f"{c}_baza": b.loc[k, c], f"{c}_novye": n.loc[k, c], f"{c}_raznitsa": n.loc[k, c] - b.loc[k, c]})
        r["potolok_pometka"] = POTOLOK_NOTE  # столбцы potolok_* — потолок, не результат
        rows.append(r)
    return pd.DataFrame(rows)


def check_sravnit_notes(t):
    """Таблица --sravnit: у столбцов потолка обязана быть пометка потолка."""
    if "potolok_pometka" not in t.columns:
        return ["нет столбца potolok_pometka у столбцов потолка"]
    return [f"потолок без пометки: {r.strategy} {r.approach}" for r in t.itertuples() if r.potolok_pometka != POTOLOK_NOTE]


def changed_share(a, b, strategy, approach):
    k = ["ticker", "date"]
    x = a[(a["strategy"] == strategy) & (a["approach"] == approach) & (a["date"] >= START) & (a["date"] <= END)]
    y = b[(b["strategy"] == strategy) & (b["approach"] == approach) & (b["date"] >= START) & (b["date"] <= END)]
    m = x.merge(y, on=k, how="outer", suffixes=("_a", "_b"))
    if not len(m):
        return float("nan")
    diff = (m["position_a"] != m["position_b"]) | m["position_a"].isna() | m["position_b"].isna()
    return float(diff.mean())
