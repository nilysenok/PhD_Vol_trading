"""Л5: за счёт чего C и D поднимают Шарп S3 и S4. Диагностика на сохранённых позициях диссертации.

  python3 scripts/trend/effekt_cd.py --write   пишет docs/plany/trend/effekt_cd/*.csv и EFFEKT_CD.md
  python3 scripts/trend/effekt_cd.py --check   ничего не пишет; печатает OK (rc 0) или замечания (rc 1)
Любой другой аргумент — отказ (rc 2).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import effekt_cd_lib as L  # noqa: E402
import effekt_cd_orders as OR  # noqa: E402
import effekt_cd_sdelki as SD  # noqa: E402
import metriki_lib as ML  # noqa: E402

OUT = L.ROOT / "docs/plany/trend/effekt_cd"
DOC = L.ROOT / "docs/plany/trend/EFFEKT_CD.md"
PRINT_TPY = {("S3", "A"): 4.31, ("S3", "C"): 11.14, ("S3", "D"): 4.66,
             ("S4", "A"): 3.10, ("S4", "C"): 9.23, ("S4", "D"): 3.06}  # FINAL_RESULTS.md, строки 75–86
DATE = "2026-12-04"


def inputs_sha() -> dict:
    d = {f"wf_positions_{a}.parquet": ML.sha(L.STAGE / f"wf_positions_{a}.parquet") for a in L.APPS}
    d["daily_positions.parquet"] = ML.sha(ML.WF / "daily_positions.parquet")
    d["key_rate_cbr.parquet"] = ML.sha(ML.KEY_RATE)
    d["extended_perstrat.csv"] = ML.sha(L.EXTP)
    return d


def decomp_tables(s: str, fr: dict, kr: pd.Series) -> tuple:
    P = {a: L.portfolio(fr[a]["ret"], fr[a]["pos"], kr) for a in L.APPS}
    dec, nd, cf = [], [], []
    for a in ("C", "D"):
        t = L.decompose(P["A"], P[a])
        t.update(strategy=s, approach=a, share_cut_trades=(t["T_trade"] + t["T_comm"]) / t["dS"],
                 share_trade_gross=t["T_trade"] / t["dS"], share_comm=t["T_comm"] / t["dS"],
                 share_fdr=t["T_fdr"] / t["dS"], share_vol=t["T_vol"] / t["dS"])
        dec.append(t)
        alt = dict(P["A"], fdr=P[a]["fdr"], total=P["A"]["gross"] - P["A"]["comm"] + P[a]["fdr"])
        alt["excess"] = alt["total"] - alt["rfcd"]
        cf.append(dict(strategy=s, approach=a, S_A=L.sharpe(P["A"]), S_A_with_fdr_of_X=L.sharpe(alt), S_X=L.sharpe(P[a]),
                       S_after_comm_A=L.sharpe_after_comm(P["A"]), S_after_comm_X=L.sharpe_after_comm(P[a]),
                       S_stage5c_gross_A=L.sharpe_stage5c_gross(P["A"]), S_stage5c_gross_X=L.sharpe_stage5c_gross(P[a])))
    for a in L.APPS:
        p = P[a]
        nd.append(dict(strategy=s, approach=a, sharpe=L.sharpe(p), mean_gross_ann=p["gross"].mean() * 252 * 100,
                       mean_comm_ann=p["comm"].mean() * 252 * 100, mean_fdr_ann=p["fdr"].mean() * 252 * 100,
                       mean_rate_ann=p["rfcd"].mean() * 252 * 100, numerator_excess_ann=p["excess"].mean() * 252 * 100,
                       denominator_vol_ann=p["total"].std(ddof=1) * L.K * 100, expo=p["exp"].mean() * 100,
                       entries=int(L.entries(fr[a]["pos"]).sum()), runs=int(L.runs(fr[a]["pos"])),
                       trades_per_ticker_year=int(L.runs(fr[a]["pos"])) / fr[a]["pos"].shape[1] / 4,
                       printed_trades_per_ticker_year=PRINT_TPY[(s, a)]))
    return pd.DataFrame(dec), pd.DataFrame(nd), pd.DataFrame(cf)


def repro_rows(s: str, fr: dict, kr: pd.Series) -> pd.DataFrame:
    """Сверка ALL/EW пересчёта с extended_perstrat.csv (inst): торговая часть — точно; со ставкой — до расхождения файла ставки."""
    d = pd.read_csv(L.EXTP)
    rows = []
    for a in L.APPS:
        x = d[(d.strategy == s) & (d.approach == a) & (d.comm_label == "inst") & (d.selection == "ALL") & (d.weight_scheme == "EW")].iloc[0]
        P = L.portfolio(fr[a]["ret"], fr[a]["pos"], kr)
        rows.append(dict(strategy=s, approach=a, sharpe_excess=L.sharpe(P), printed_sharpe_excess=x.sharpe_excess,
                         sharpe_stage5c_gross=L.sharpe_stage5c_gross(P), printed_sharpe_trading=x.sharpe_trading,
                         vol_ann=P["total"].std(ddof=1) * L.K * 100, printed_vol_ann=x.ann_vol, expo=P["exp"].mean() * 100,
                         printed_expo=x.exposure, ret_ann=P["total"].sum() / (len(P["total"]) / 252) * 100, printed_ret_ann=x.ann_ret))
    return pd.DataFrame(rows)


def missing_blocks(s: str) -> pd.DataFrame:
    n = {}
    for a in L.APPS:
        w = pd.read_parquet(L.STAGE / f"wf_positions_{a}.parquet", filters=[("date", "<=", L.CUT), ("strategy", "==", s)])
        w["year"] = pd.to_datetime(w["date"]).dt.year
        n[a] = w[w.year >= 2022].groupby(["ticker", "year"]).size()
        if a == "A":
            wa = w
    t = pd.concat(n, axis=1).fillna(0).astype(int)
    t = t[(t.C != t.A) | (t.D != t.A)].reset_index()
    wa["g"] = wa["daily_gross_return"]
    t["A_gross_in_block_pct_ew"] = [wa[(wa.ticker == r.ticker) & (wa.year == r.year)].g.sum() * 100 / 17 for r in t.itertuples()]
    t.insert(0, "strategy", s)
    return t


def build() -> dict:
    kr = ML.load_key_rate()
    T = {k: [] for k in ("decomp", "orders", "ranges", "numden", "cf", "variant", "years", "groups", "days", "control",
                          "months_top", "periods", "tickers", "missing", "repro")}
    for s in L.STRATS:
        fr, fx = L.load_frames(s), L.load_frames(s, ext=True)
        d, nd, cf = decomp_tables(s, fr, kr)
        od, rg = OR.order_tables(s, {a: L.portfolio(fr[a]["ret"], fr[a]["pos"], kr) for a in L.APPS})
        T["orders"].append(od); T["ranges"].append(rg)
        ew = {a: L.sharpe(L.portfolio(fr[a]["ret"], fr[a]["pos"], kr)) for a in L.APPS}
        T["decomp"].append(d); T["numden"].append(nd); T["cf"].append(cf)
        T["variant"].append(L.variant_rows(s, ew))
        T["repro"].append(repro_rows(s, fr, kr))
        T["years"] += [L.year_rows(s, fr, kr), L.year_rows(s, fx, kr, years=(2026,))]
        T["missing"].append(missing_blocks(s))
        for a in ("C", "D"):
            tr = SD.trade_table(fr, a, s)
            T["groups"].append(SD.group_table(tr))
            T["days"].append(SD.days_table(fr, a, s))
            c = L.random_cut_control(fr, a, kr)
            T["control"].append(dict(strategy=s, approach=a, **c))
        mr = SD.month_rows(s, fr, kr)
        top, per = SD.top_and_periods(mr)
        T["months_top"].append(top); T["periods"].append(per)
        T["tickers"].append(SD.ticker_rows(s, fr, kr))
    return {k: (pd.concat(v) if isinstance(v[0], pd.DataFrame) else pd.DataFrame(v)).reset_index(drop=True)
            for k, v in T.items()}


def csv_text(df: pd.DataFrame) -> str:
    return df.to_csv(index=False, float_format="%.6g")


def md_table(df: pd.DataFrame, cols=None) -> str:
    df = df[cols] if cols else df
    f = lambda v: f"{v:.4g}" if isinstance(v, (float, np.floating)) else str(v)  # noqa: E731
    out = ["| " + " | ".join(df.columns) + " |", "|" + "---|" * len(df.columns)]
    out += ["| " + " | ".join(f(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join(out)


def summary(T: dict) -> list:
    """Короткие выводы: каждое число — строка таблицы из T (пересобирается при --check)."""
    out = []
    for r in T["decomp"].itertuples():
        v = T["variant"]
        pa = v[(v.strategy == r.strategy) & (v.approach == "A")].iloc[0]
        px = v[(v.strategy == r.strategy) & (v.approach == r.approach)].iloc[0]
        g = T["groups"]
        gf = g[(g.strategy == r.strategy) & (g.approach == r.approach) & (g.group == "отсечена целиком") & (g.side == "все")].iloc[0]
        dy = T["days"]
        cd = dy[(dy.strategy == r.strategy) & (dy.approach == r.approach) & (dy.days == "отсечённые дни")].iloc[0]
        kd = dy[(dy.strategy == r.strategy) & (dy.approach == r.approach) & (dy.days == "сохранённые дни")].iloc[0]
        c = T["control"]
        c = c[(c.strategy == r.strategy) & (c.approach == r.approach)].iloc[0]
        y = T["years"][(T["years"].strategy == r.strategy) & (T["years"].year <= 2025)]
        top = y.loc[y[f"dsharpe_{r.approach}"].idxmax()]
        rt = lambda k: OR.range_text(T["ranges"], r.strategy, r.approach, k)  # noqa: E731
        out.append(
            f"- **{r.strategy} {r.approach} − A (ALL/EW):** ΔШарп {r.dS:.3f}; доли по трём порядкам слагаемых (таблица 1б): "
            f"отсечение сделок (торговля − комиссии) {rt('cut_trades')}, процент на свободный капитал {rt('fdr')}, падение волатильности "
            f"{rt('vol')} (в симметричном порядке: {r.T_trade + r.T_comm:.3f} / {r.T_fdr:.3f} / {r.T_vol:.3f}). Напечатанный прирост {px.printed_best - pa.printed_best:.3f}, из него выбор варианта "
            f"{px.variant_gain - pa.variant_gain:.3f}. Отсечены целиком {int(gf.n)} сделок A: доля прибыльных {gf.win_share:.0f} %, сумма {gf.sum_pct:.0f} % "
            f"(в единицах позиции). Отсечённые дни: средняя {cd.mean_bp:.1f} б.п./день при {int(cd.n)} днях и доле прибыльных {cd.win_share:.0f} %; "
            f"сохранённые {kd.mean_bp:.1f} б.п./день. Контроль сдвигом маски ({int(c.reps)} повторов, seed {int(c.seed)}): прирост торгового Шарпа после комиссии "
            f"{c.gain_sharpe_after_comm:.3f}, p = {c.p_sharpe_after_comm:.4f} (минимум {1 / (1 + c.reps):.4f}); избыточного Шарпа p = {c.p_sharpe_excess:.4f}. "
            f"Больше всего прирост Шарпа внутри года — {int(top.year)} ({top[f'dsharpe_{r.approach}']:.2f}).")
    return out


def render(T: dict) -> str:
    sha = inputs_sha()
    dd, v, ctl = T["decomp"], T["variant"], T["control"]
    o = ["# EFFEKT_CD — за счёт чего C и D поднимают Шарп S3 и S4 (Л5)", "",
         f"Статус: диагностика на сохранённых позициях, до проверки. Дата: {DATE}. Ничего не подбиралось; данные до 2026-02-27.",
         "sha входов: " + "; ".join(f"{k} {h}" for k, h in sha.items()), "", "## Выводы", ""] + summary(T) + [""] + [
         "**Оговорки.** (1) Напечатанный Шарп — потолок: вариант (набор бумаг × веса) выбран по максимуму на тех же 2022–2025 (`stage5c`, `idxmax`). "
         "Здесь — пересчёт ALL/EW без выбора. (2) 5 отсутствующих блоков C: у бумаги нет строк за год; в `stage5c` (`ret_wide`/`pos_wide` заполнены 0.0) "
         "блок входит нулевой позицией и нулевой доходностью, вес 1/17 остаётся, капитал получает процент (таблица 8). "
         "(3) Ставка — `key_rate_cbr.parquet` (moex_discovery), не файл Desktop из `stage5c`; сверка ALL/EW с напечатанным — в таблице 1. "
         "(4) Позиции wf_positions_{A,C,D} 2022–2025 побитно равны V4 `daily_positions`; D в сохранённых позициях — только 0/±1 (ужатие размера не хранится).", "",
         "## 1. Разложение разницы избыточного Шарпа (ALL/EW, 2022–2025)", "",
         "S_X − S_A = Т_торговля + Т_комиссия + Т_процент + Т_волатильность (точное тождество, симметричные веса: ΔN·(1/σ_A+1/σ_X)/2 и (N_A+N_X)/2·Δ(1/σ)); "
         "«отсечение сделок» = Т_торговля + Т_комиссия. Остаток тождества — столбец residual.", "",
         md_table(dd, ["strategy", "approach", "S_A", "S_X", "dS", "T_trade", "T_comm", "T_fdr", "T_vol", "residual"]), "",
         "Доли прироста:", "", md_table(dd, ["strategy", "approach", "share_cut_trades", "share_trade_gross", "share_comm",
                                              "share_fdr", "share_vol"]), "",
         "### 1б. Порядок слагаемых и диапазон долей", "",
         "Шарп = K·N/σ — произведение: доля между «числителем» (отсечение, процент) и «волатильностью» зависит от порядка разложения. "
         "Три порядка: `sym` (симметричный, как в таблице 1), `vol_first` (N_A·Δ(1/σ) + ΔN/σ_X), `num_first` (ΔN/σ_A + N_X·Δ(1/σ)); "
         "каждый — точное тождество (residual).", "",
         md_table(T["orders"]), "", "Диапазон долей по каналам (мин…макс по трём порядкам, % от ΔШарпа):", "", md_table(T["ranges"]), "",
         "**Процент на капитал и падение волатильности — следствия одного и того же сокращения экспозиции, не независимые каналы.** "
         "Доли каналов — арифметика разложения, не причинность; содержательные контроли — контрфакт «A с процентом по экспозиции X» "
         "(`S_A_with_fdr_of_X`, таблица «Контрфакты») и перестановочный контроль сдвигом маски (раздел 3).", "",
         "### Числитель и знаменатель (годовых %, портфель 17 бумаг)", "", md_table(T["numden"]), "",
         "### Контрфакты", "", "S_A_with_fdr_of_X — торговая доходность A с процентом по экспозиции X (гипотетика). Два разных торговых Шарпа "
         "(Д7, разные имена): `S_after_comm` — торговый Шарп после комиссии (gross − комиссия, без ставки; S3 A 1,055); "
         "`S_stage5c_gross` — `sharpe_trading` stage5c (gross, до комиссии, без ставки; S3 A 1,084; напечатан в `extended_perstrat.csv`).", "",
         md_table(T["cf"]), "",
         "### Выбор варианта (напечатанное против ALL/EW)", "", md_table(v), "",
         "### Сверка пересчёта ALL/EW с `extended_perstrat.csv`", "", "`sharpe_stage5c_gross` (= `sharpe_trading` stage5c, до комиссии), σ, экспозиция совпадают; Шарп избыточный расходится на ≤ 0,015 "
         "(другой файл ставки: файл Desktop из `stage5c` отсутствует).", "", md_table(T["repro"]), ""]
    o += ["## 2. По годам (2022–2025 и справочно 2026 до 03.02)", "", md_table(T["years"][[c for c in T["years"].columns if not c.startswith("trading_ret_")]]), "",
          "## 3. Сделки A: отсечены или сохранены в C и D", "", md_table(T["groups"]), "",
          "Дни с позицией A: отсечённые и сохранённые (mean_bp — базисные пункты логдоходности на позицию):", "", md_table(T["days"]), "",
          "### Контроль без модели: циклический сдвиг маски «в позиции» (≥ 1000 повторов)", "", md_table(ctl), ""]
    o += ["## 4. Периоды", "", "Десять месяцев с наибольшей |разностью| (торговая + процент, % пункты суммы EW-портфеля):", "",
          md_table(T["months_top"][["strategy", "approach", "rank", "month", "net_A", "trade_d", "fdr_d", "total_d", "cut_gross"]]), "",
          "Отдельные периоды:", "", md_table(T["periods"]), "", "Вклад бумаг (годовых % пункты EW):", "", md_table(T["tickers"]), "",
          "## 5. Сделок в год и цена в комиссиях", "", md_table(T["numden"], ["strategy", "approach", "entries", "trades_per_ticker_year",
                                                                           "printed_trades_per_ticker_year", "mean_comm_ann"]), "",
          "## 8. Отсутствующие блоки (строк у бумаги за год)", "", md_table(T["missing"]), ""]
    return "\n".join(o)


def write_all() -> None:
    T = build()
    OUT.mkdir(parents=True, exist_ok=True)
    for k, df in T.items():
        (OUT / f"{k}.csv").write_text(csv_text(df), encoding="utf-8")
    DOC.write_text(render(T), encoding="utf-8")
    print("записано:", ", ".join(f"{k}.csv" for k in T), "и EFFEKT_CD.md")


def main(argv: list) -> int:
    if len(argv) != 1 or argv[0] not in ("--check", "--write"):
        print(__doc__)
        return 2
    if argv[0] == "--write":
        write_all()
        return 0
    bad = check()
    print("OK" if not bad else "\n".join(bad))
    return 0 if not bad else 1


def synthetic_residual(term_fdr: bool = True) -> float:
    """Известный ответ на синтетике: сумма слагаемых = разности Шарпов (остаток ~ 0)."""
    rng = np.random.default_rng(7)
    idx = pd.bdate_range("2022-01-03", periods=300)
    kr = pd.Series(10.0, index=idx)
    ret = pd.DataFrame(rng.normal(0.0004, 0.01, (300, 4)), index=idx)
    pa = pd.DataFrame(rng.choice([-1.0, 0.0, 1.0], (300, 4), p=[.2, .4, .4]), index=idx)
    px = pa.where(rng.random((300, 4)) > .5, 0.0)
    PA, PX = L.portfolio(ret * pa.abs(), pa, kr), L.portfolio(ret * px.abs(), px, kr)
    return abs(L.decompose(PA, PX, term_fdr=term_fdr)["residual"])


def check() -> list:
    bad = []
    if synthetic_residual() > 1e-12:
        bad.append("синтетика: сумма слагаемых ≠ разности Шарпов")
    if synthetic_residual(term_fdr=False) < 1e-6:
        bad.append("мутация «процент выброшен» не поймана тождеством")
    T = build()
    for r in T["repro"].itertuples():  # торговая часть совпадает точно; со ставкой — до расхождения файла ставки (≤ 0,015)
        for mine, pr, tol, nm in ((r.sharpe_stage5c_gross, r.printed_sharpe_trading, 2e-3, "sharpe_trading stage5c (до комиссии)"), (r.vol_ann, r.printed_vol_ann, .01, "σ"),
                                  (r.expo, r.printed_expo, .06, "экспозиция"), (r.sharpe_excess, r.printed_sharpe_excess, .015, "Шарп избыточный")):
            if abs(mine - pr) > tol:
                bad.append(f"{r.strategy} {r.approach}: {nm} пересчёт {mine:.4f} ≠ напечатанное {pr} (допуск {tol})")
    for k, df in T.items():
        f = OUT / f"{k}.csv"
        if not f.exists() or f.read_text(encoding="utf-8") != csv_text(df):
            bad.append(f"{f.name}: нет файла или расходится с пересчётом")
    if not DOC.exists() or DOC.read_text(encoding="utf-8") != render(T):
        bad.append("EFFEKT_CD.md: нет файла или расходится с пересчётом")
    if (T["years"]["days"] <= 0).any() or (T["decomp"]["residual"].abs() > 1e-10).any() or (T["orders"]["residual"].abs() > 1e-10).any():
        bad.append("тождество разложения нарушено на данных")
    return bad


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
