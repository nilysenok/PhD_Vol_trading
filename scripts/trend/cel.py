"""Т-004, Л19: движок изменённых правил S3/S4. Команды: `--run krug1` (счёт 300 точек на разработке ≤ 30.12.2021), `--vorota <S3> <S4>` (открытие ворот
по пропуску дирижёра; в Л19 не запускалась), `--check` (пересборка CEL_KRUG1.md, сверка с реестром, якорь на позициях диссертации)."""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_dannye as D  # noqa: E402
import cel_doc as DOC  # noqa: E402
import cel_grid as G  # noqa: E402
import cel_metr as M  # noqa: E402
import cel_run as R  # noqa: E402
import cel_vorota as V  # noqa: E402

# Известные ложные предупреждения Accelerate (matmul на macOS): только это сообщение, остальное не глушится.
warnings.filterwarnings("ignore", category=RuntimeWarning, message=".*encountered in matmul")
ANCHOR = D.ROOT / "docs/plany/trend/a_sprav/baza/daily_positions.parquet"


def data_report(d, h, idx, rate):
    """Сверка данных: дневное закрытие против часового, покрытие ставки, даты начала фильтров."""
    c = D.consistency(d, h)
    first200 = lambda x: str(x.index[199].date()) if len(x) >= 200 else "нет"  # noqa: E731
    sber = d[d["ticker"] == "SBER"].set_index("date")["close"]
    vl = D.read_rate_vladelec("razrabotka")
    return {"consistency": {**{k: c[k] for k in ("both", "share_same", "only_daily", "only_hourly", "by_year", "rel_p95", "rel_p99", "rel_max", "n_over_1pct")},
                            "worst": [f"{r.ticker} {r.date.date()} дневное {r.close_d} часовое {r.close_h}" for r in c["worst"].itertuples()]},
            "imoex_first": str(idx.index[0].date()), "imoex_sma_from": first200(idx), "own_sma_from": first200(sber),
            "rate_source": "moex_discovery/data/external/macro/raw/key_rate_cbr.parquet (value, %/100)", "rate_maxdiff": D.rate_check(rate, vl),
            "rate_first": str(rate.index[0].date()), "rows": {"D": len(d), "H1": len(h)}}


def load_dev():
    d, h = D.read_bars("razrabotka")
    idx, rate = D.read_imoex("razrabotka"), D.read_rate("razrabotka")
    return d, h, idx, rate, D.build_market(d, h, idx, "razrabotka", D.last_day("razrabotka"), rate)


def write_dannye(d, h, idx, rate):
    R.CEL.mkdir(parents=True, exist_ok=True)
    (R.CEL / "dannye.json").write_text(json.dumps(data_report(d, h, idx, rate), ensure_ascii=False, indent=1), encoding="utf-8")


def cmd_doc():
    """Перегенерировать dannye.json (данные разработки) и CEL_KRUG1.md из реестра (после правки текста выводов или отчёта о данных)."""
    d, h, idx, rate, _ = load_dev()
    write_dannye(d, h, idx, rate)
    DOC.DOC.write_text(DOC.build(R.read_reestr()), encoding="utf-8")
    print("CEL_KRUG1.md пересобран")


def cmd_run(what):
    if what != "krug1":
        raise SystemExit("--run: пока только krug1")
    if R.REESTR.exists():
        raise SystemExit(f"{R.REESTR} уже есть: реестр только дополняется, круг 1 посчитан")
    d, h, idx, rate, mk = load_dev()
    write_dannye(d, h, idx, rate)
    df = R.krug1(mk, rate)
    R.append_reestr(df)
    save_best(mk, rate, df)
    DOC.DOC.write_text(DOC.build(df), encoding="utf-8")
    print(f"посчитано {len(df)} точек; допущено {int(df['admitted'].sum())}; названо: {R.named(df)}")


def save_best(mk, kr, df):
    names = set()
    for s in ("S3", "S4"):
        names |= set(R.top_names(df, s, 10))
    for pair in R.named(df).values():
        names |= set(pair)
    pts = G.by_name()
    for n in sorted(names):
        wc, wn = R.wides(mk, pts[n])
        R.save_series(R.CEL / n / "daily.parquet", wc, wn)


def check_anchor():
    """Якорь: позиции диссертации через cel_metr = chest_lib.indicators (2022–2025)."""
    import chest_lib as C
    pos = C.read_pos(str(ANCHOR))
    ref, _ = C.indicators(pos)
    kr = C.kr_diss()
    bad = []
    for s in ("S3", "S4"):
        w = M.wide_from_positions(pos[pos["strategy"] == s], D.TICKERS)
        got = M.indicators(w, M.rows_of(w, "2022-01-01", "2025-12-31"), kr, D.TICKERS)
        bad += [f"{s} {k}: {got[k]} != {ref[(s, k)]}" for k in M.IND if abs(got[k] - ref[(s, k)]) > 1e-9]
    return bad


def check_reestr(df):
    bad = []
    if len(df) != 300 or list(df["name"]) != [p.name for p in G.krug1()]:
        bad.append("реестр: имена и порядок не равны сетке круга 1 (300 точек)")
    pts = G.by_name()
    k = M.k_values(dict(zip(df["name"], df["mera"])), {n: [x.name for x in G.neighbours(pts[n])] for n in df["name"]})
    if max(abs(df["K"] - df["name"].map(k))) > 1e-9:
        bad.append("реестр: K не совпадает с пересчётом по соседям")
    mm = df[["lag_sharpe", "lag_ret", "lag_dd", "lag_wr"]].max(axis=1)
    if max(abs(df["mera"] - mm)) > 1e-9:
        bad.append("реестр: мера не равна наибольшему из четырёх отставаний")
    adm = [M.admitted(r.sharpe, r.sharpe_h1, r.sharpe_h2, r.sharpe_next) for r in df.itertuples()]
    if list(df["admitted"]) != adm:
        bad.append("реестр: допуск не совпадает с пересчётом")
    return bad


def check_saved(df, kr):
    """Сохранённые ряды лучших точек воспроизводят строки реестра (показатели, половины, next)."""
    bad = []
    for d in sorted(p for p in R.CEL.iterdir() if (p / "daily.parquet").exists()):
        wc, wn = R.load_series(d / "daily.parquet")
        row = df[df["name"] == d.name].iloc[0]
        got = R.eval_wides(wc, wn, kr, row["strat"])
        bad += [f"{d.name} {k}: {got[k]} != {row[k]}" for k in ("sharpe", "ret", "expo", "tpy", "dd", "wr", "sharpe_next", "ret_next", "sharpe_h1", "sharpe_h2", "mera")
                if abs(got[k] - row[k]) > 1e-6]
    return bad


def cmd_check():
    bad = check_anchor()
    if R.REESTR.exists():
        df = R.read_reestr()
        bad += check_reestr(df)
        bad += check_saved(df, D.read_rate("razrabotka"))
        if DOC.DOC.exists() and DOC.DOC.read_text(encoding="utf-8") != DOC.build(df):
            bad.append("CEL_KRUG1.md не совпадает с пересборкой из реестра")
        elif not DOC.DOC.exists():
            bad.append("CEL_KRUG1.md нет")
    rows = V.read_rows(V.VOROTA)
    print(f"ворота: открытий {len(rows)}")
    for b in bad:
        print("РАСХОЖДЕНИЕ:", b)
    if bad:
        raise SystemExit(1)
    print("OK")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", metavar="KRUG")
    ap.add_argument("--vorota", nargs=2, metavar=("S3", "S4"))
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--doc", action="store_true", help="пересобрать dannye.json и CEL_KRUG1.md из реестра")
    a = ap.parse_args(argv)
    if a.check:
        cmd_check()
    elif a.doc:
        cmd_doc()
    elif a.run:
        cmd_run(a.run)
    elif a.vorota:
        row = V.open_pair(*a.vorota)
        print("ворота открыты:", row)
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
