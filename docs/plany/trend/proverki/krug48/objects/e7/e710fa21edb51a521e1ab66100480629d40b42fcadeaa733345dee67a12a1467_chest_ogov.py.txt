"""Л18 (Т-003): оговорки независимой проверки П8 в итог честного отбора — CHEST_ITOG.md, разделы (д3)–(д6). Новых вариантов нет, реестр не меняется; только подход A, S3 и S4.
(д3) зависимость от одного дня (22.02.2022 несёт движение 22 → 24 февраля); (д4) лаг исполнения на один бар (справочно, в меру и реестр не входит); (д5) точка отсчёта «всегда в длинной
позиции» из цен; (д6) различимость лучшего от соседей. Ряды портфеля — `chest_itog.port_series` (stage5c, ставка диссертации, комиссия 0,05 %); csv — chest/itog/. Данные позже 27.02.2026 не читаются."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import a_itog_lib as AI  # noqa: E402
import a_sprav_lib as AS  # noqa: E402
import chest_doc as CD  # noqa: E402
import chest_expo as XP  # noqa: E402
import chest_itog as IT  # noqa: E402
import chest_lib as CL  # noqa: E402

DAY = pd.Timestamp("2022-02-22")                                      # строка несёт движение 22 → 24 февраля (23-е — выходной)
WIN = (pd.Timestamp("2022-02-21"), pd.Timestamp("2022-04-15"))        # окно, включая границы
REF = "всегда в длинной"
FILES = {"day": "zavisimost_dnya.csv", "lag": "lag_ispolneniya.csv", "ref": "tochka_otscheta.csv", "cmp": "tochka_sravnenie.csv"}
CODE = ("`moex_volatility/scripts/strategies_walkforward_v4.py`, строка 1052 (`log_ret[:-1] = np.log(close[1:] / close[:-1])` — доходность бара d → d+1), строка 1181 "
        "(`daily_gross_return = pos_arr[bar] * log_ret[bar]` — позиция бара d получает доходность d → d+1), строка 365 (`dr = pos * lr`); в движке карточки — `a_sprav_lib.run_a`, строка 123")


# ---------------------------------------------------------------- (д3) один день
def keep_outside(idx, lo, hi):
    """Маска строк вне окна [lo, hi] (границы входят в окно)."""
    idx = pd.DatetimeIndex(idx)
    return ~((idx >= lo) & (idx <= hi))


def sharpe_kept(c, keep):
    """Избыточный Шарп (stage5c: mean(excess)·√252 / std(total, ddof = 1)) по оставленным строкам ряда c."""
    return AI._sh(c["excess_ret"].to_numpy(float)[keep], c["total_ret"].to_numpy(float)[keep])


def day_row(c, kr, variant, strat):
    """Лог-доходность портфеля EW за строку DAY (до комиссии и после), сумма net за период, доля дня, Шарп полный / без окна дат / без одной строки."""
    idx, net = c.index, AI.net_series(c, kr)
    d = np.asarray(idx == DAY)
    if d.sum() != 1:
        raise SystemExit(f"в ряду {variant} {strat} нет одной строки {DAY.date()}")
    return {"variant": variant, "strategy": strat, "day_gross_pct": float(c["trading_ret"].to_numpy(float)[d][0] * 100), "day_net_pct": float(net[d][0] * 100),
            "sum_net_pct": float(net.sum() * 100), "share_pct": float(net[d][0] / net.sum() * 100), "sharpe_full": sharpe_kept(c, np.ones(len(c), bool)),
            "sharpe_no_window": sharpe_kept(c, keep_outside(idx, *WIN)), "sharpe_no_day": sharpe_kept(c, ~d),
            "n_window_sessions": int((~keep_outside(idx, *WIN)).sum())}


# ---------------------------------------------------------------- (д4) лаг, (д5) точка отсчёта — доходности из цен
def forward_returns(daily):
    """Лог-доходность бара d → d+1 по цене закрытия для каждой строки (бумага, дата); у последнего бара бумаги — 0 (как `log_ret` кода)."""
    d = daily.sort_values(["ticker", "date"]).reset_index(drop=True)
    d["r"] = d.groupby("ticker")["close"].transform(lambda s: np.log(s.shift(-1) / s)).fillna(0.0)
    return d[["ticker", "date", "r"]]


def with_price_ret(pos, px):
    r = pos[["ticker", "date"]].merge(px, on=["ticker", "date"], how="left")["r"]
    if r.isna().any():
        raise SystemExit(f"для {int(r.isna().sum())} строк позиций нет цены")
    return r.to_numpy(float)


def shift_bars(pos, px, k):
    """Позиция сдвинута на k баров позже (k = 1: позиция бара d исполняется по закрытию d+1, то есть бар d+1 держит позицию d); первые k баров бумаги — 0. Доходность бара — из цен,
    её умножает уже сдвинутая позиция. k < 0 — заглядывание в будущее (в выходы не идёт, только тест)."""
    p = pos.sort_values(["strategy", "ticker", "date"]).reset_index(drop=True)
    p["position"] = p.groupby(["strategy", "ticker"])["position"].shift(k).fillna(0.0)
    p["daily_gross_return"] = p["position"].to_numpy(float) * with_price_ret(p, px)
    return p


def always_long(pos, px):
    """Точка отсчёта: позиция +1 на каждом баре каждой бумаги (те же строки, что у pos), доходность бара — из цен (лог-доходность закрытий, без дивидендов). Дни, где у бумаги нет бара,
    строк не имеют: в портфеле stage5c это позиция 0 и доходность 0 при весе 1/17 (пропуск не пересчитывает веса)."""
    p = pos[["date", "ticker", "strategy", "year"]].copy()
    p["position"] = 1.0
    p["daily_gross_return"] = with_price_ret(p, px)
    return p


def short_shares(pos):
    """Доля строк (бумага × бар) с позицией < 0: от всех строк и от строк с открытой позицией, %, по стратегиям."""
    out = {}
    for s, g in pos.groupby("strategy"):
        p = g["position"].to_numpy(float)
        out[s] = (float((p < 0).mean() * 100), float((p < 0).sum() / max((p != 0).sum(), 1) * 100))
    return out


def corr_rows(vs, series, ref_series):
    """Корреляция дневной торговой доходности портфеля (net после комиссии) варианта с точкой отсчёта + доля коротких позиций."""
    rows = []
    for name, pos in vs.items():
        sh = short_shares(pos)
        for s in CL.STRATS:
            a, b = series[name][s][3], ref_series[s][3]
            if not a.index.equals(b.index):
                raise SystemExit(f"{name} {s}: календарь портфеля не равен календарю точки отсчёта")
            rows.append({"variant": name, "strategy": s, "short_rows_pct": sh[s][0], "short_of_open_pct": sh[s][1],
                         "corr_net": float(np.corrcoef(series[name][s][2], ref_series[s][2])[0, 1])})
    return pd.DataFrame(rows)


def lag_rows(vs, series, px):
    rows = []
    for name, pos in vs.items():
        lag = IT.port_series(shift_bars(pos, px, 1))
        for s in CL.STRATS:
            sh0, rt0 = IT.sharpe_ret(*series[name][s][:3])
            sh1, rt1 = IT.sharpe_ret(*lag[s][:3])
            rows.append({"variant": name, "strategy": s, "sharpe_base": sh0, "ret_base": rt0, "sharpe_lag1": sh1, "ret_lag1": rt1})
    return pd.DataFrame(rows)


def compute(best):
    """Все csv Л18: {файл: DataFrame}. Позиции — выходы вариантов (база, R-040, лучший); цены — ohlcv_daily_full, date <= 2026-02-27."""
    vs, kr, px = XP.variants(best), CL.kr_diss(), forward_returns(AS.load_daily())
    series = {n: IT.port_series(p) for n, p in vs.items()}
    day = pd.DataFrame([day_row(series[n][s][3], kr, n, s) for n in vs for s in CL.STRATS])
    base = next(iter(vs.values()))
    ref = IT.port_series(always_long(base, px))
    refs = pd.DataFrame([r for s in CL.STRATS for r in XP.year_rows(ref[s][3], kr, REF, s)])
    return {FILES["day"]: day, FILES["lag"]: lag_rows(vs, series, px), FILES["ref"]: refs, FILES["cmp"]: corr_rows(vs, series, ref)}


def write(best):
    """csv Л18 и таблица «экспозиция и ставка» (с новыми столбцами в % годовых): всё из выходов вариантов, без счёта вариантов."""
    XP.table(XP.variants(best)).to_csv(IT.DIR / XP.FILE, index=False)
    for fn, df in compute(best).items():
        df.to_csv(IT.DIR / fn, index=False)


def check(bad, best):
    for fn, new in compute(best).items():
        p = IT.DIR / fn
        if not p.exists() or not IT._same(pd.read_csv(p, float_precision="round_trip"), new):
            bad.append(f"itog: {fn} != пересчёт (chest.py --ogov)")


# ---------------------------------------------------------------- текст разделов
def _csv(fn):
    p = IT.DIR / fn
    return pd.read_csv(p, float_precision="round_trip") if p.exists() else None


def _missing(title):
    return [f"## {title}", "", "Не считалось (`chest.py --ogov`).", ""]


def _pair(t, v, col, nd=3):
    """«S3 / S4» значений столбца col у варианта v."""
    return " / ".join(CD.f(float(t[(t["variant"] == v) & (t["strategy"] == s)][col].iloc[0]), nd) for s in CL.STRATS)


def sec_day():
    t = _csv(FILES["day"])
    title = "(д3) Зависимость от одного дня: строка 22.02.2022"
    if t is None:
        return _missing(title)
    vs = list(dict.fromkeys(t["variant"]))
    L = [f"## {title}", "",
         "Строка 22.02.2022 портфеля несёт движение закрытия 22.02 → закрытия 24.02.2022 (бара 23.02 в данных нет): позиция бара d получает доходность d → d+1. «Лог-доходность портфеля» — "
         "Σ w·daily_gross_return при w = 1/17 (до комиссии; в скобках — после комиссии 0,05 %); сумма за 2022–2025 — Σ net портфеля (после комиссии), доля дня — net дня / сумма net. "
         f"Шарп — избыточный, stage5c, ставка диссертации; «без окна» — без сессий портфеля (их {int(t['n_window_sessions'].iloc[0])}) с {WIN[0]:%d.%m} по {WIN[1]:%d.%m.%Y} включительно; «без строки» — "
         "без одной строки 22.02.2022. Ряд после удаления строк не пересчитывается (ставка и комиссии остальных строк те же).", ""]
    rows = [(x.variant, x.strategy, f"{x.day_gross_pct:.1f} ({x.day_net_pct:.1f})", f"{x.sum_net_pct:.1f}", f"{x.share_pct:.1f}", CD.f(x.sharpe_full), CD.f(x.sharpe_no_window),
             CD.f(x.sharpe_no_day)) for x in t.itertuples()]
    L += CD.table(["вариант", "страт.", "лог-доходность в строке 22.02.2022, % (после комиссии)", "сумма net 2022–2025, %", "доля дня в сумме, %", "Шарп", "Шарп без окна", "Шарп без строки"], rows)
    parts = [f"{v}: {_pair(t, v, 'sharpe_full')} → {_pair(t, v, 'sharpe_no_window')}" for v in vs]
    return L + ["", "Вывод: избыточный Шарп S3 / S4 с окном → без окна 21.02–15.04.2022 — " + "; ".join(parts) + f". Доля строки 22.02.2022 в сумме net 2022–2025 у {vs[-1]} — {_pair(t, vs[-1], 'share_pct', 1)} %.", ""]


def sec_lag():
    t = _csv(FILES["lag"])
    title = "(д4) Лаг исполнения (справочно)"
    if t is None:
        return _missing(title)
    L = [f"## {title}", "",
         f"Движок и код диссертации исполняют по закрытию бара сигнала: позиция бара d получает доходность d → d+1 (код: {CODE}). Здесь справочно: позиция сдвинута на один бар позже "
         "(бар d+1 держит позицию бара d, первый бар бумаги — 0), доходность бара — из цен закрытия (`ohlcv_daily_full.parquet`, обрезка до 27.02.2026), комиссия 0,05 % × |Δ позиции| и ставка — как "
         "у остальных. Это не новая попытка: в меру, реестр и N не входит; позиции не пересчитывались (сигнал дан на закрытии d, исполнение — по закрытию d+1).", ""]
    rows = [(x.variant, x.strategy, CD.f(x.sharpe_base), CD.f(x.sharpe_lag1), CD.f(x.ret_base, 2), CD.f(x.ret_lag1, 2)) for x in t.itertuples()]
    return L + CD.table(["вариант", "страт.", "Шарп избыточный", "Шарп при сдвиге на бар", "доходность портфеля %/год", "доходность при сдвиге %/год"], rows) + [""]


def sec_ref():
    t, c = _csv(FILES["ref"]), _csv(FILES["cmp"])
    title = "(д5) Точка отсчёта: всегда в длинной позиции"
    if t is None or c is None:
        return _missing(title)
    s3, s4 = (t[t["strategy"] == s].drop(columns="strategy").reset_index(drop=True) for s in CL.STRATS)
    same = IT._same(s3, s4)
    L = [f"## {title}", "",
         "Позиция +1 по всем 17 бумагам на каждом баре тех же строк, что у базы (S3 и S4 — одна и та же точка отсчёта), равные веса, 2022–2025, те же формулы (stage5c, ставка диссертации, "
         "комиссия 0,05 % — одна на вход). Ряд доходностей бумаг — из цен закрытия (`ohlcv_daily_full.parquet`, обрезка `date <= 2026-02-27`), лог-доходность d → d+1, а не восстановление из позиций; "
         "ряды ценовые, без дивидендов. " + ("Строки S3 и S4 совпадают, показана одна." if same else "Строки S3 и S4 различаются (показаны обе)."), ""]
    rows = [(x.strategy if not same else "—", x.period, CD.f(x.exposure_pct, 1), CD.f(x.sharpe_trading), CD.f(x.sharpe_excess), CD.f(x.trading_ret_pct, 2)) for x in t.itertuples()
            if not same or x.strategy == "S3"]
    L += CD.table(["страт.", "период", "экспозиция %", "Шарп торговый", "Шарп избыточный", "доходность %/год"], rows)
    L += ["", "Доля строк с короткой позицией и корреляция дневной доходности портфеля (net) с этой точкой отсчёта (доля коротких — от всех строк бумага × бар и от строк с открытой позицией):", ""]
    return L + CD.table(["вариант", "страт.", "коротких от всех строк, %", "коротких от открытых, %", "корреляция с точкой отсчёта"],
                        [(x.variant, x.strategy, CD.f(x.short_rows_pct, 1), CD.f(x.short_of_open_pct, 1), CD.f(x.corr_net)) for x in c.itertuples()]) + [""]


def sec_stop(r, b):
    """(д6): наименьшие меры реестра (без «-zap») против шума бутстрапа лучшего: различия мер в единицах Шарпа и 90 %-й интервал бутстрапа (`bootstrap.csv`)."""
    title = "(д6) Вывод по различимости: лучший и соседи по мере"
    bt = _csv("bootstrap.csv")
    if bt is None:
        return _missing(title)
    top = r[~r["name"].str.endswith("-zap") & (r["num"] > 0)].sort_values(["mera_pct", "num"]).head(5)
    hw = {x.strategy: (x.sharpe_hi - x.sharpe_lo) / 2 for x in bt.itertuples()}
    d = {s: max(abs(float(top.iloc[0][f"{s}_sharpe"]) - float(x[f"{s}_sharpe"])) for _, x in top.iloc[1:].iterrows()) for s in CL.STRATS}
    rows = [(x["name"], CD.f(x["mera_pct"], 1)) + tuple(CD.f(x[f"{s}_sharpe"]) for s in CL.STRATS) for _, x in top.iterrows()]
    L = [f"## {title}", "", "Мера — наибольшее |отклонение| из 12 показателей; при избыточном Шарпе около нуля отклонение Шарпа от цели близко к −100 %, и мера упирается в ≈ 100 % независимо от выбора. "
         "Пять наименьших мер реестра (без строк «-zap»):", ""] + CD.table(["вариант", "мера, %", "S3 Шарп", "S4 Шарп"], rows)
    return L + ["", "Различия мер " + " / ".join(f"{m:.1f}" for m in top["mera_pct"]) + " % соответствуют различиям Шарпа между лучшим и соседями не более " +
                " / ".join(f"{d[s]:.3f}" for s in CL.STRATS) + " (S3 / S4) при 90 %-м интервале блочного бутстрапа лучшего (5-й … 95-й процентили) половинной ширины " +
                " / ".join(f"{hw[s]:.2f}" for s in CL.STRATS) + " (S3 / S4, `chest/itog/bootstrap.csv`)." +
                (" Различия меньше шума бутстрапа: лучший вариант статистически неотличим от соседей." if all(d[s] < hw[s] for s in CL.STRATS)
                 else " Различие хотя бы по одной стратегии не меньше шума бутстрапа."), ""]


def sections(r, b):
    return sec_day() + sec_lag() + sec_ref() + sec_stop(r, b)
