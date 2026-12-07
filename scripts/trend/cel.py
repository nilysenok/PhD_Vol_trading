"""Т-004, Л19–Л21: движок изменённых правил S3/S4. Команды: `--run krug1` (300 точек круга 1 на разработке ≤ 30.12.2021), `--run krug2` (точки круга 2, семейства A–H),
`--run krug3` (107 точек круга 3, семейства I–L, на барах из часовых), `--run krug4` (102 точки круга 4, семейства M–Q: отбор бумаг, веса 1/N, столбец реестра `dd_port`),
`--run krug5` (62 точки круга 5, семейства U–Y: край отбора, двойной моментум, смена стороны по состоянию рынка; `cel_cmd5.py`),
`--wrt` (Л24: исправленная доля прибыльных дней — столбцы wr_t, lag_wr_t, mera_t, K_t во всех строках реестра), `--wrt-vorota` (то же для открытых пар, `cel/vorota_dop.csv`),
`--run krug6` (111 точек круга 6, семейства AA–AC: параметры канала и полосы под отбором; `cel_cmd6.py`),
`--run krug7` (70 точек круга 7, семейства AD–AG: ансамбли окон отбора и параметров, состояние рынка на новых основах; `cel_cmd7.py`),
`--itog` (Л26: итог по лучшему открытию — `CEL_ITOG.md`, `cel/itog/gate_calc.json`, `cel/ustoj_prosmotry.csv`; `--check` его сверяет),
`--run krug8` (Л28, Т-005: 188 узлов решёток семейств BA…BF, новые точки на разработке; `cel_cmd8.py`), `--svod` (Л28: сводка трёх чисел Т-005 по `reestr.csv`, `vorota.csv`, `vorota_dop.csv` и сохранённым
рядам открытий — `CEL_SVOD.md`; бары ворот не читает; `cel_svod.py`; Л29: вид таблицы — два периода рядом, мера по `mera_pair_k`, `--svod --krug N --nomera a-b` — короткий режим; `cel_svodk.py`),
`--kal` (Л29, Т-006: столбцы ret_k, tpy_k, mera_k, K_k реестра — календарная шкала «в год»; `cel_kal.py`), `--kal-vorota` (Л29: `cel/vorota_k.csv` из сохранённых рядов открытий),
`--run krug9`, `--run krug10` (Л30, Л32: дивидендные правила `dv`, `exd` на основах кругов 4–8; `cel_cmd9.py`, `cel_cmd10.py`),
`--vorota <S3> <S4>` (открытие ворот по пропуску дирижёра, любая пара точек кругов 1–10; в Л19–Л32 на данных не запускалась), `--check` (пересборка CEL_KRUG1–8.md, сверка с реестром,
якорь на позициях диссертации), `--doc` (пересборка документов из реестра)."""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_dannye as D  # noqa: E402
import cel_cmd5 as C5  # noqa: E402
import cel_cmd6 as C6  # noqa: E402
import cel_cmd7 as C7  # noqa: E402
import cel_cmd8 as C8  # noqa: E402
import cel_cmd9 as C9  # noqa: E402
import cel_cmd10 as C10  # noqa: E402
import cel_cmd11 as C11  # noqa: E402
import cel_cmd12 as C12  # noqa: E402
import cel_cmd13 as C13  # noqa: E402
import cel_cmd14 as C14  # noqa: E402
import cel_cmd15 as C15  # noqa: E402
import cel_cmd16 as C16  # noqa: E402
import cel_doc as DOC  # noqa: E402
import cel_dannye3 as D3  # noqa: E402
import cel_doc2 as DOC2  # noqa: E402
import cel_doc3 as DOC3  # noqa: E402
import cel_doc4 as DOC4  # noqa: E402
import cel_grid as G  # noqa: E402
import cel_grid2 as G2  # noqa: E402
import cel_grid3 as G3  # noqa: E402
import cel_grid4 as G4  # noqa: E402
import cel_itog as ITOG  # noqa: E402
import cel_itog2 as ITOG2  # noqa: E402
import cel_itog3 as ITOG3  # noqa: E402
import cel_kal as KAL  # noqa: E402
import cel_kalchk as KALCHK  # noqa: E402
import cel_metr as M  # noqa: E402
import cel_run as R  # noqa: E402
import cel_run2 as R2  # noqa: E402
import cel_run3 as R3  # noqa: E402
import cel_run4 as R4  # noqa: E402
import cel_run5 as R5  # noqa: E402
import cel_run6 as R6  # noqa: E402
import cel_run7 as R7  # noqa: E402
import cel_run8 as R8  # noqa: E402
import cel_sel as SEL  # noqa: E402
import cel_svodk as SVODK  # noqa: E402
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
    """Перегенерировать dannye.json (данные разработки) и CEL_KRUG1.md (и CEL_KRUG2.md, если круг 2 посчитан) из реестра (после правки текста выводов)."""
    d, h, idx, rate, _ = load_dev()
    write_dannye(d, h, idx, rate)
    df_full0 = R.read_reestr()
    df_full, d7 = R7.split7(df_full0)                                          # документы кругов 1–6 — по строкам кругов 1–6 (круг 7 их не меняет)
    df_all, d6 = R6.split6(df_full)                                            # документы кругов 1–5 — по строкам кругов 1–5 (круг 6 их не меняет)
    df14, d5 = R5.split5(df_all)                                               # документы кругов 1–4 — по строкам кругов 1–4 (круг 5 их не меняет)
    df, d4 = R4.split4(df14)                                                   # документы кругов 1–3 — по строкам кругов 1–3 (круг 4 их не меняет)
    DOC.DOC.write_text(DOC.build(R2.split_reestr(df)[0]), encoding="utf-8")
    print("CEL_KRUG1.md пересобран")
    if DOC2.DANNYE2.exists():
        DOC2.DOC2.write_text(DOC2.build(R3.split3(df)[0]), encoding="utf-8")
        print("CEL_KRUG2.md пересобран")
    if DOC3.DANNYE3.exists():
        DOC3.DANNYE3.write_text(json.dumps(D3.consistency3(d, h), ensure_ascii=False, indent=1), encoding="utf-8")
        save_series3(D3.build_market3(h, idx, "razrabotka", D.last_day("razrabotka"), rate), df)       # ряды названных и 10 лучших (существующие не пересчитываются)
        DOC3.DOC3.write_text(DOC3.build(df), encoding="utf-8")
        print("CEL_KRUG3.md пересобран")
    if len(d4):
        mk3 = D3.build_market3(h, idx, "razrabotka", D.last_day("razrabotka"), rate)
        save_series4(mk3, df14)
        DOC4.DOC4.write_text(DOC4.build(df14), encoding="utf-8")
        print("CEL_KRUG4.md пересобран")
    if msg := C5.doc5_if_run(df_all, d5):
        print(msg)
    if msg := C6.doc6_if_run(df_full, d6):
        print(msg)
    if msg := C7.doc7_if_run(df_full0, d7):
        print(msg)
    df_all8 = R.read_reestr(last_krug=8)                                       # круг 8: документ — по строкам кругов 1–8 (кругов 1–7 круг 8 не меняет: `read_reestr()` по умолчанию — круги 1–7)
    if msg := C8.doc8_if_run(df_all8, R8.split8(df_all8)[1]):
        print(msg)
    for msg in C16.doc_late():                                                  # круги 9–16 (Л44: `cel_cmd16.doc_late`)
        print(msg)


def cmd_run2():
    """Круг 2: 141 точка на разработке (≤ 30.12.2021), оба исполнения; дозапись в реестр, выбор G, ряды лучших точек, CEL_KRUG2.md."""
    df0 = R.read_reestr() if R.REESTR.exists() else None
    if df0 is None or len(R2.split_reestr(df0)[0]) != 300:
        raise SystemExit("--run krug2: нужен реестр круга 1 (300 точек)")
    d1, d2 = R2.split_reestr(df0)
    if len(d2):
        raise SystemExit(f"{R.REESTR}: круг 2 уже записан ({len(d2)} точек); реестр только дополняется")
    d, h = D.read_bars("razrabotka")
    idx, rate, m10 = D.read_imoex("razrabotka"), D.read_rate("razrabotka"), D.read_m10("razrabotka")
    mk = D.build_market(d, h, idx, "razrabotka", D.last_day("razrabotka"), rate, m10)
    gchoice, ginfo = R2.g_choice(mk, rate)
    SEL.save_g(SEL.GFILE, gchoice, {"окно": "2015-01-05 … 2021-12-30 (разработка)", "справка": ginfo})
    df2 = R2.run_krug2(mk, rate, d1, gchoice)
    R2.append_reestr2(df2)
    df = R.read_reestr()
    DOC2.DANNYE2.write_text(json.dumps({"m10": D.m10_consistency(m10, h), "g": ginfo}, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    pts = G2.all_by_name()
    names = {n for pair in DOC2.named2(df).values() for n in pair} | {n for s in ("S3", "S4") for n in DOC2.best2(df, s).head(10)["name"]}
    for n in sorted(names):
        if not (R.CEL / n / "daily.parquet").exists():
            wc, wn = R2.wides2(mk, pts[n], gchoice)
            R.save_series(R.CEL / n / "daily.parquet", wc, wn)
    DOC2.DOC2.write_text(DOC2.build(df), encoding="utf-8")
    print(f"посчитано {len(df2)} точек круга 2; допущено {int(df2['admitted'].sum())}; названо: {DOC2.named2(df)}")


def cmd_run3():
    """Круг 3: 107 точек на разработке (≤ 30.12.2021), оба исполнения; дозапись в реестр (строки 1–441 не меняются), ряды названных и 10 лучших, CEL_KRUG3.md."""
    df0 = R.read_reestr() if R.REESTR.exists() else None
    d12, d3 = R3.split3(df0) if df0 is not None else (None, None)
    if d12 is None or len(d12) != 441:
        raise SystemExit("--run krug3: нужен реестр кругов 1–2 (441 точка)")
    if len(d3):
        raise SystemExit(f"{R.REESTR}: круг 3 уже записан ({len(d3)} точек); реестр только дополняется")
    h, idx, rate = D3.read_hourly("razrabotka"), D.read_imoex("razrabotka"), D.read_rate("razrabotka")
    mk = D3.build_market3(h, idx, "razrabotka", D.last_day("razrabotka"), rate)
    df3 = R3.run_krug3(mk, rate, df0)
    R3.append_reestr3(df3)
    d_old, _ = D.read_bars("razrabotka")
    DOC3.DANNYE3.write_text(json.dumps(D3.consistency3(d_old, h), ensure_ascii=False, indent=1), encoding="utf-8")
    df = R.read_reestr()
    save_series3(mk, df)
    DOC3.DOC3.write_text(DOC3.build(df), encoding="utf-8")
    print(f"посчитано {len(df3)} точек круга 3; допущено {int(df3['admitted'].sum())}; названо: {DOC3.named3(df, DOC3.opened_pairs())}")


def save_series3(mk, df):
    """Ряды названных точек и 10 лучших на стратегию (кругов 1–3): круг 3 — на рынке из часовых; точки кругов 1–2 без сохранённого ряда — на рынке кругов 1–2."""
    names = {n for pair in DOC3.named3(df, DOC3.opened_pairs()).values() for n in pair} | {n for s in ("S3", "S4") for n in DOC3.ranked(df, s).head(10)["name"]}
    pts, old_mk = G3.all_by_name3(), None
    for n in sorted(names):
        if (R.CEL / n / "daily.parquet").exists():
            continue
        if isinstance(pts[n], G3.P3):
            wc, wn = R3.wides3(mk, pts[n])
        else:
            if old_mk is None:
                d, h = D.read_bars("razrabotka")
                old_mk = D.build_market(d, h, D.read_imoex("razrabotka"), "razrabotka", D.last_day("razrabotka"), D.read_rate("razrabotka"),
                                        D.read_m10("razrabotka") if any(getattr(pts[x], "tf", "") == "M10" for x in names) else None)
            wc, wn = R2.wides2(old_mk, pts[n])
        R.save_series(R.CEL / n / "daily.parquet", wc, wn)


def cmd_run4():
    """Круг 4: 102 точки на разработке (≤ 30.12.2021), оба исполнения; столбец `dd_port` в реестр (прежние значения не меняются), дозапись (строки 1–548 не меняются), ряды названных
    и 10 лучших, доли отбора названных, CEL_KRUG4.md."""
    df0 = R.read_reestr() if R.REESTR.exists() else None
    d13, d4 = R4.split4(df0) if df0 is not None else (None, None)
    if d13 is None or len(d13) != 548:
        raise SystemExit("--run krug4: нужен реестр кругов 1–3 (548 точек)")
    if len(d4):
        raise SystemExit(f"{R.REESTR}: круг 4 уже записан ({len(d4)} точек); реестр только дополняется")
    h, idx, rate = D3.read_hourly("razrabotka"), D.read_imoex("razrabotka"), D.read_rate("razrabotka")
    mk = D3.build_market3(h, idx, "razrabotka", D.last_day("razrabotka"), rate)
    if "dd_port" not in df0:
        R4.add_ddport_column(R.REESTR, R4.dd_port_old(mk, d13, rate))
        df0 = R.read_reestr()
    df4 = R4.run_krug4(mk, rate, df0)
    R4.append_reestr4(df4)
    df = R.read_reestr()
    save_series4(mk, df)
    DOC4.DOC4.write_text(DOC4.build(df), encoding="utf-8")
    print(f"посчитано {len(df4)} точек круга 4; допущено {int(df4['admitted'].sum())}; названо: {DOC4.named4(df, V.opened_pairs(4))}")


def save_series4(mk, df):
    """Ряды названных точек и 10 лучших на стратегию (кругов 1–4) и доли отбора названных (`vybor_krug4.json`); существующие ряды не пересчитываются.
    Точки круга 4 и круга 3 — на рынке из часовых; точки кругов 1–2 без ряда — на рынке кругов 1–2."""
    named = {n for pair in DOC4.named4(df, V.opened_pairs(4)).values() for n in pair}
    names = named | {n for s in ("S3", "S4") for n in DOC4.ranked(df, s).head(10)["name"]}
    pts, old_mk, cache = G4.all_by_name4(), None, {}
    for n in sorted(names):
        if (R.CEL / n / "daily.parquet").exists():
            continue
        if isinstance(pts[n], G3.P3):
            wc, wn = R4.wides4(mk, pts[n], None, cache)
        else:
            if old_mk is None:
                d, h = D.read_bars("razrabotka")
                old_mk = D.build_market(d, h, D.read_imoex("razrabotka"), "razrabotka", D.last_day("razrabotka"), D.read_rate("razrabotka"),
                                        D.read_m10("razrabotka") if any(getattr(pts[x], "tf", "") == "M10" for x in names) else None)
            wc, wn = R2.wides2(old_mk, pts[n])
        R.save_series(R.CEL / n / "daily.parquet", wc, wn)
    vb = json.loads(DOC4.VYBOR4.read_text(encoding="utf-8")) if DOC4.VYBOR4.exists() else {}
    for n in sorted(named):
        if n not in vb and isinstance(pts[n], G3.P3) and (s := R4.shares_of(mk, pts[n], cache)) is not None:
            vb[n] = s
    DOC4.VYBOR4.write_text(json.dumps(vb, ensure_ascii=False, indent=1), encoding="utf-8")


def cmd_run(what):
    runs = {"krug2": cmd_run2, "krug3": cmd_run3, "krug4": cmd_run4, "krug5": C5.cmd_run5, "krug6": C6.cmd_run6, "krug7": C7.cmd_run7, "krug8": C8.cmd_run8, "krug9": C9.cmd_run9,
            "krug10": C10.cmd_run10, "krug11": C11.cmd_run11, "krug12": C12.cmd_run12, "krug13": C13.cmd_run13, "krug14": C14.cmd_run14, "krug15": C15.cmd_run15, "krug16": C16.cmd_run16}    # Л44: круг 16 — `cel_cmd16.py`; Л43: круг 15 — `cel_cmd15.py`; Л42: круг 14 — `cel_cmd14.py`; Л41: круг 13 — `cel_cmd13.py`
    if what in runs:
        return runs[what]()
    if what != "krug1":
        raise SystemExit("--run: krug1 … krug16")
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
        if "dd_port" in row and pd.notna(row["dd_port"]) and abs(M.dd_port(wc, M.rows_of(wc, *R.WIN["full"])) - row["dd_port"]) > 1e-6:
            bad.append(f"{d.name} dd_port: {M.dd_port(wc, M.rows_of(wc, *R.WIN['full']))} != {row['dd_port']}")
    return bad


def check_reestr2(d1, d2):
    """Круг 2: имена и порядок — как в сетке (141), номера подряд после круга 1, K по соседям (базы — круг 1), мера, допуск, веса."""
    bad = []
    if list(d2["name"]) != [p.name for p in G2.krug2()] or list(d2["num"]) != list(range(len(d1) + 1, len(d1) + len(d2) + 1)):
        bad.append("реестр круга 2: имена или номера не равны сетке круга 2")
        return bad
    mera = {**dict(zip(d1["name"], d1["mera"])), **dict(zip(d2["name"], d2["mera"]))}
    k = {n: sum([mera[n]] + [mera[m] for m in G2.neighbours_names(n)]) / (1 + len(G2.neighbours_names(n))) for n in d2["name"]}
    if max(abs(d2["K"] - d2["name"].map(k))) > 1e-9:
        bad.append("реестр круга 2: K не совпадает с пересчётом по соседям")
    if max(abs(d2["mera"] - d2[["lag_sharpe", "lag_ret", "lag_dd", "lag_wr"]].max(axis=1))) > 1e-9:
        bad.append("реестр круга 2: мера не равна наибольшему из четырёх отставаний")
    if list(d2["admitted"]) != [M.admitted(r.sharpe, r.sharpe_h1, r.sharpe_h2, r.sharpe_next) for r in d2.itertuples()]:
        bad.append("реестр круга 2: допуск не совпадает с пересчётом")
    pts = {p.name: p for p in G2.krug2()}
    if list(d2["wts"]) != [pts[n].wts for n in d2["name"]] or list(d2["fam"]) != [pts[n].fam for n in d2["name"]]:
        bad.append("реестр круга 2: семейство или веса не совпадают с сеткой")
    return bad


def check_reestr3(d12, d3):
    """Круг 3: имена и порядок — как в сетке (107), номера подряд после круга 2, K по соседям, мера, допуск, семейство, база и веса."""
    pts = G3.krug3()
    if list(d3["name"]) != [p.name for p in pts] or list(d3["num"]) != list(range(len(d12) + 1, len(d12) + len(d3) + 1)):
        return ["реестр круга 3: имена или номера не равны сетке круга 3"]
    bad = []
    mera = {**dict(zip(d12["name"], d12["mera"])), **dict(zip(d3["name"], d3["mera"]))}
    k = {n: sum([mera[n]] + [mera[m] for m in G3.neighbours_names(n)]) / (1 + len(G3.neighbours_names(n))) for n in d3["name"]}
    if max(abs(d3["K"] - d3["name"].map(k))) > 1e-9:
        bad.append("реестр круга 3: K не совпадает с пересчётом по соседям")
    if max(abs(d3["mera"] - d3[["lag_sharpe", "lag_ret", "lag_dd", "lag_wr"]].max(axis=1))) > 1e-9:
        bad.append("реестр круга 3: мера не равна наибольшему из четырёх отставаний")
    if list(d3["admitted"]) != [M.admitted(r.sharpe, r.sharpe_h1, r.sharpe_h2, r.sharpe_next) for r in d3.itertuples()]:
        bad.append("реестр круга 3: допуск не совпадает с пересчётом")
    if [list(d3[c]) for c in ("fam", "base", "wts")] != [[getattr(p, c) for p in pts] for c in ("fam", "base", "wts")]:
        bad.append("реестр круга 3: семейство, база или веса не совпадают с сеткой")
    return bad


def check_reestr4(df13, d4):
    """Круг 4: имена и порядок — как в сетке (102), номера подряд после круга 3, K по соседям (узлы M — точки круга 3), мера, допуск, семейство, база, веса, просадка портфеля задана."""
    pts = G4.krug4()
    if list(d4["name"]) != [p.name for p in pts] or list(d4["num"]) != list(range(len(df13) + 1, len(df13) + len(d4) + 1)):
        return ["реестр круга 4: имена или номера не равны сетке круга 4"]
    bad = []
    mera = {**dict(zip(df13["name"], df13["mera"])), **dict(zip(d4["name"], d4["mera"]))}
    k = {n: sum([mera[n]] + [mera[m] for m in G4.neighbours_names(n)]) / (1 + len(G4.neighbours_names(n))) for n in d4["name"]}
    if max(abs(d4["K"] - d4["name"].map(k))) > 1e-9:
        bad.append("реестр круга 4: K не совпадает с пересчётом по соседям")
    if max(abs(d4["mera"] - d4[["lag_sharpe", "lag_ret", "lag_dd", "lag_wr"]].max(axis=1))) > 1e-9:
        bad.append("реестр круга 4: мера не равна наибольшему из четырёх отставаний")
    if list(d4["admitted"]) != [M.admitted(r.sharpe, r.sharpe_h1, r.sharpe_h2, r.sharpe_next) for r in d4.itertuples()]:
        bad.append("реестр круга 4: допуск не совпадает с пересчётом")
    if [list(d4[c]) for c in ("fam", "base", "wts")] != [[getattr(p, c) for p in pts] for c in ("fam", "base", "wts")]:
        bad.append("реестр круга 4: семейство, база или веса не совпадают с сеткой")
    nw = pd.concat([d4, df13[(df13["krug"] == 3) & (df13["wts"] == "1/N")]])
    if nw["dd_port"].isna().any() or df13[~df13["name"].isin(nw["name"])]["dd_port"].notna().any():
        bad.append("реестр: dd_port задан не у всех точек кругов 3–4 с весами 1/N или задан у других")
    return bad


def check_g_file():
    """Файл выбора G: каждая бумага — точка «только длинные» круга 1 своей стратегии."""
    ch, pts = SEL.load_g(), G.by_name()
    return [f"g_vybor.json: {s} {t}: {n}" for s in ("S3", "S4") for t, n in ch[s].items() if n not in pts or pts[n].shorts or pts[n].strat != s] + \
           [f"g_vybor.json: {s}: бумаг {len(ch[s])}, а не 17" for s in ("S3", "S4") if len(ch[s]) != M.NT]


def cmd_check():
    bad = check_anchor()
    if R.REESTR.exists():
        df_full0 = R.read_reestr()                                             # круги 1–7 (круг 8 документы кругов 1–7 не меняет)
        df_all8 = R.read_reestr_all()                                          # все строки (последний круг — из файла, Л38); документ круга 8 — по строкам кругов 1–8
        d8 = R8.split8(df_all8)[1]
        df_full, d7 = R7.split7(df_full0)                                      # документы и проверки кругов 1–6 — по строкам кругов 1–6 (как до круга 7)
        df_all, d6 = R6.split6(df_full)                                        # документы и проверки кругов 1–5 — по строкам кругов 1–5 (как до круга 6)
        df14, d5 = R5.split5(df_all)                                           # документы и проверки кругов 1–4 — по строкам кругов 1–4 (как до круга 5)
        df, d4 = R4.split4(df14)                                               # документы и проверки кругов 1–3 — по строкам кругов 1–3 (как до круга 4)
        d1, d2 = R2.split_reestr(df)
        df12, d3 = R3.split3(df)
        bad += check_reestr(d1)
        bad += check_saved(df_all8, D.read_rate("razrabotka"))                 # ряды названных точек кругов 1–8 воспроизводят строки реестра
        if DOC.DOC.exists() and DOC.DOC.read_text(encoding="utf-8") != DOC.build(d1):
            bad.append("CEL_KRUG1.md не совпадает с пересборкой из реестра")
        elif not DOC.DOC.exists():
            bad.append("CEL_KRUG1.md нет")
        if len(d2):
            bad += check_reestr2(d1, d2) + check_g_file()
            if not DOC2.DOC2.exists():
                bad.append("CEL_KRUG2.md нет")
            elif not bad and DOC2.DOC2.read_text(encoding="utf-8") != DOC2.build(df12):
                bad.append("CEL_KRUG2.md не совпадает с пересборкой из реестра")
        if len(d3):
            bad += check_reestr3(df12, d3)
            if not DOC3.DOC3.exists():
                bad.append("CEL_KRUG3.md нет")
            elif not bad and DOC3.DOC3.read_text(encoding="utf-8") != DOC3.build(df):
                bad.append("CEL_KRUG3.md не совпадает с пересборкой из реестра")
        if len(d4):
            bad += check_reestr4(df, d4)
            if not DOC4.DOC4.exists():
                bad.append("CEL_KRUG4.md нет")
            elif not bad and DOC4.DOC4.read_text(encoding="utf-8") != DOC4.build(df14):
                bad.append("CEL_KRUG4.md не совпадает с пересборкой из реестра")
        if len(d5):
            bad += C5.check_reestr5(df14, d5)
            if not bad:
                bad += C5.check_doc5(df_all)
        bad += C6.check_wrt(df_all8) + C6.check_dop(V.VOROTA)                        # сохранённые ряды (в том числе названных точек круга 8) — исправленная доля прибыльных дней
        if len(d6):
            bad += C6.check_reestr6(df_all, d6)
            if not bad:
                bad += C6.check_doc6(df_full)
        if len(d7):
            bad += C7.check_reestr7(df_full, d7) + C7.check_vol7(d7)
            if not bad:
                bad += C7.check_doc7(df_full0)
        if len(d8):
            bad += C8.check_reestr8(df_full0, d8)
            if not bad:
                bad += C8.check_doc8(R.read_reestr(last_krug=8))
        bad += C16.check_late()                                                             # круги 9–16 (Л30, Л32, Л34, Л38, Л41–Л44): реестр, документ
    if R.REESTR.exists():
        bad += KALCHK.check_kal(R.read_reestr_all())          # Л29 (Т-006): столбцы `*_k` реестра и `vorota_k.csv` — против пересчёта по сохранённым рядам
    bad += ITOG.check_itog() if ITOG.DOC_PATH.exists() or ITOG.CACHE.exists() else []                      # Л26: итог (CEL_ITOG.md, gate_calc.json, журнал просмотров)
    bad += ITOG2.check_itog2()                                                 # Л33: итог кругов 8–10 (CEL_ITOG2.md, itog2/gate_calc.json, строки Л33 журнала просмотров)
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
    ap.add_argument("--wrt", action="store_true", help="Л24: столбцы wr_t, lag_wr_t, mera_t, K_t во всех строках реестра")
    ap.add_argument("--wrt-vorota", dest="wrt_vorota", action="store_true", help="Л24: wr_t и планка по исправленной мере для открытых пар (vorota_dop.csv)")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--itog", action="store_true", help="Л26: итог по лучшему открытию (счёт на барах ворот — только для его пары; CEL_ITOG.md, cel/ustoj_prosmotry.csv)")
    ap.add_argument("--itog2", action="store_true", help="Л33: итог кругов 8–10 (счёт на барах ворот — только пара открытия 29 и её сдвиги; CEL_ITOG2.md, cel/ustoj_prosmotry.csv)")
    ITOG3.add_args(ap)                                                           # Л35: --itog3 [--nomer N]
    ap.add_argument("--doc", action="store_true", help="пересобрать dannye.json, CEL_KRUG1.md и CEL_KRUG2.md из реестра")
    ap.add_argument("--svod", action="store_true", help="Л28/Л29: открытия в двух периодах и три числа Т-005 (CEL_SVOD.md); читает только сохранённые файлы, бары ворот не читает")
    ap.add_argument("--krug", metavar="N", help="с --svod: короткий режим — только открытия круга N (номера — --nomera), файл не пишется")
    ap.add_argument("--nomera", metavar="a-b", help="с --svod --krug: номера открытий круга")
    ap.add_argument("--kal", action="store_true", help="Л29: столбцы ret_k, tpy_k, mera_k, K_k реестра (календарная шкала «в год»)")
    ap.add_argument("--kal-vorota", dest="kal_vorota", action="store_true", help="Л29: cel/vorota_k.csv — открытия в трёх периодах (из сохранённых рядов)")
    a = ap.parse_args(argv)
    if a.check:
        cmd_check()
    elif a.svod:
        SVODK.cmd_svod_k(krug=a.krug, nomera=a.nomera)
    elif a.kal:
        KAL.cmd_kal()
    elif a.kal_vorota:
        KAL.cmd_kal_vorota()
    elif a.itog:
        ITOG.cmd_itog()
    elif a.itog2:
        ITOG2.cmd_itog2()
    elif a.itog3:
        ITOG3.cmd_itog3(a.nomer)
    elif a.wrt:
        C6.cmd_wrt()
    elif a.wrt_vorota:
        C6.cmd_wrt_vorota()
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
