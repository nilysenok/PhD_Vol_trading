"""Т-004, Л24: команды круга 6 для `cel.py` — `--wrt` (исправленная доля прибыльных дней: столбцы wr_t, lag_wr_t, mera_t, K_t во всех строках реестра), `--wrt-vorota` (то же для открытых пар в
`cel/vorota_dop.csv`), `--run krug6` (111 точек на разработке ≤ 30.12.2021, дозапись в реестр, ряды названных и 10 лучших, доли отбора, CEL_KRUG6.md), проверка (`--check`).
Ворота не открываются; бары позже 30.12.2021 не читаются."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_dannye as D  # noqa: E402
import cel_dannye3 as D3  # noqa: E402
import cel_doc6 as DOC6  # noqa: E402
import cel_grid3 as G3  # noqa: E402
import cel_grid6 as G6  # noqa: E402
import cel_metr as M  # noqa: E402
import cel_run as R  # noqa: E402
import cel_run2 as R2  # noqa: E402
import cel_run4 as R4  # noqa: E402
import cel_run5 as R5  # noqa: E402
import cel_run6 as R6  # noqa: E402
import cel_vorota as V  # noqa: E402
import cel_wrt as W  # noqa: E402

N_BEFORE = 712                       # строки реестра кругов 1–5 (по прежним столбцам не меняются)
N_OPENED6 = 10                       # открытия, к которым дописаны исправленные числа командой `--wrt-vorota` (открытия 11 и далее — по правилу `cel_vorota.open_pair`)


def old_market(names_pts):
    d, h = D.read_bars("razrabotka")
    m10 = D.read_m10("razrabotka") if any(getattr(p, "tf", "") == "M10" for p in names_pts) else None
    return D.build_market(d, h, D.read_imoex("razrabotka"), "razrabotka", D.last_day("razrabotka"), D.read_rate("razrabotka"), m10)


def recompute_wr(df, log=print):
    """{имя: (wr, wr_t)} по всем строкам реестра: сохранённые ряды `cel/<имя>/daily.parquet` — как есть; остальные точки пересчитываются на разработке (круги 1–2 — рынок кругов 1–2,
    круги 3–5 — рынок из часовых)."""
    pts, out, rest = G6.all_by_name6(), {}, []
    for n in df["name"]:
        if (R.CEL / n / "daily.parquet").exists():
            wc, _ = R.load_series(R.CEL / n / "daily.parquet")
            out[n] = W.wr_pair(wc, M.rows_of(wc, *R.WIN["full"]))
        else:
            rest.append(n)
    log(f"  из сохранённых рядов: {len(out)}; пересчёт: {len(rest)}")
    h, idx, rate = D3.read_hourly("razrabotka"), D.read_imoex("razrabotka"), D.read_rate("razrabotka")
    mk3 = D3.build_market3(h, idx, "razrabotka", D.last_day("razrabotka"), rate)
    mk_old, cache, t0 = None, {}, time.time()
    for i, n in enumerate(rest, 1):
        pt = pts[n]
        if isinstance(pt, G3.P3):
            wc, _ = R5.wides5(mk3, pt, None, cache)
        else:
            mk_old = mk_old or old_market([pts[x] for x in rest])
            wc, _ = R2.wides2(mk_old, pt)
        out[n] = W.wr_pair(wc, M.rows_of(wc, *R.WIN["full"]))
        if i % 50 == 0:
            log(f"  {i}/{len(rest)}  {time.time() - t0:.0f} с")
    return out


def wrt_columns(df, wr):
    """Четыре новых столбца по строкам df и пересчитанным (wr, wr_t); прежний wr обязан воспроизвестись (иначе отказ), K по соседям — тоже (проверка карты соседей)."""
    bad = [n for n, w in zip(df["name"], df["wr"]) if abs(wr[n][0] - w) > 1e-6]
    if bad:
        raise SystemExit(f"wr_t: {len(bad)} точек не воспроизводят прежний wr реестра (первые: {bad[:3]}); реестр не меняется")
    cols = [W.columns_of(r.strat, wr[r.name][1], r.lag_sharpe, r.lag_ret, r.lag_dd) for r in df.itertuples()]
    d2 = df.assign(mera_t=[c["mera_t"] for c in cols])
    k_old = W.k_t_all(d2.assign(mera_t=d2["mera"]))
    if max(abs(df["K"] - df["name"].map(k_old))) > 1e-9:
        raise SystemExit("wr_t: карта соседей не воспроизводит прежний K реестра; реестр не меняется")
    kt = W.k_t_all(d2)
    return {"wr_t": {n: c["wr_t"] for n, c in zip(df["name"], cols)}, "lag_wr_t": {n: c["lag_wr_t"] for n, c in zip(df["name"], cols)},
            "mera_t": {n: c["mera_t"] for n, c in zip(df["name"], cols)}, "K_t": kt}


def cmd_wrt():
    """Столбцы wr_t, lag_wr_t, mera_t, K_t — во все 712 строк реестра (прежние столбцы не меняются)."""
    df = R.read_reestr()
    if "wr_t" in df:
        raise SystemExit(f"{R.REESTR}: столбец wr_t уже есть")
    if len(df) != N_BEFORE or int(df["krug"].max()) != 5:
        raise SystemExit(f"--wrt: нужен реестр кругов 1–5 ({N_BEFORE} точек)")
    cols = wrt_columns(df, recompute_wr(df))
    W.add_columns(R.REESTR, cols)
    d = R.read_reestr()
    print(f"wr_t добавлен в {len(d)} строк; у {int((abs(d['wr_t'] - d['wr']) > 1e-9).sum())} точек wr_t ≠ wr")


def cmd_wrt_vorota():
    print("vorota_dop.csv: строк с wr_t дописано", V.backfill_dop())


def cmd_run6():
    df0 = R.read_reestr() if R.REESTR.exists() else None
    d15, d6 = R6.split6(df0) if df0 is not None else (None, None)
    if d15 is None or len(d15) != N_BEFORE or "wr_t" not in df0 or "dd_port" not in df0:
        raise SystemExit(f"--run krug6: нужен реестр кругов 1–5 ({N_BEFORE} точек) со столбцами dd_port и wr_t (`--wrt`)")
    if len(d6):
        raise SystemExit(f"{R.REESTR}: круг 6 уже записан ({len(d6)} точек); реестр только дополняется")
    h, idx, rate = D3.read_hourly("razrabotka"), D.read_imoex("razrabotka"), D.read_rate("razrabotka")
    mk = D3.build_market3(h, idx, "razrabotka", D.last_day("razrabotka"), rate)
    df6 = R6.run_krug6(mk, rate, df0)
    R6.append_reestr6(df6)
    df = R.read_reestr()
    save_series6(mk, df)
    DOC6.DOC6.write_text(DOC6.build(df), encoding="utf-8")
    print(f"посчитано {len(df6)} точек круга 6; допущено {int(df6['admitted'].sum())}; названо: {DOC6.named6(df, DOC6.opened6())}")


def save_series6(mk, df):
    """Ряды названных точек и 10 лучших по K_t на стратегию (кругов 1–6) и доли отбора названных (`vybor_krug6.json`); существующие ряды не пересчитываются.
    Точки кругов 3–6 — на рынке из часовых; точки кругов 1–2 без ряда — на рынке кругов 1–2."""
    named = {n for pair in DOC6.named6(df, DOC6.opened6()).values() for n in pair}
    names = named | {n for s in ("S3", "S4") for n in DOC6.ranked(df, s).head(10)["name"]}
    pts, old_mk, cache = G6.all_by_name6(), None, {}
    for n in sorted(names):
        if (R.CEL / n / "daily.parquet").exists():
            continue
        if isinstance(pts[n], G3.P3):
            wc, wn = R5.wides5(mk, pts[n], None, cache)
        else:
            old_mk = old_mk or old_market([pts[x] for x in names])
            wc, wn = R2.wides2(old_mk, pts[n])
        R.save_series(R.CEL / n / "daily.parquet", wc, wn)
    vb = json.loads(DOC6.VYBOR6.read_text(encoding="utf-8")) if DOC6.VYBOR6.exists() else {}
    for n in sorted(named):
        if n not in vb and isinstance(pts[n], G6.G4.P4) and (s := R4.shares_of(mk, pts[n], cache)) is not None:
            vb[n] = s
    DOC6.VYBOR6.write_text(json.dumps(vb, ensure_ascii=False, indent=1), encoding="utf-8")


def check_reestr6(df15, d6):
    """Круг 6: имена и порядок — как в сетке (111), номера подряд после круга 5, K и K_t по соседям решётки круга 6 (узлы круга 4 — из реестра), мера, мера с wr_t, допуск, семейство, база, веса."""
    pts = G6.krug6()
    if list(d6["name"]) != [p.name for p in pts] or list(d6["num"]) != list(range(len(df15) + 1, len(df15) + len(d6) + 1)):
        return ["реестр круга 6: имена или номера не равны сетке круга 6"]
    bad = []
    for col, key in (("K", "mera"), ("K_t", "mera_t")):
        m = {**dict(zip(df15["name"], df15[key])), **dict(zip(d6["name"], d6[key]))}
        k = {n: sum([m[n]] + [m[x] for x in G6.neighbours_names(n)]) / (1 + len(G6.neighbours_names(n))) for n in d6["name"]}
        if max(abs(d6[col] - d6["name"].map(k))) > 1e-9:
            bad.append(f"реестр круга 6: {col} не совпадает с пересчётом по соседям")
    if max(abs(d6["mera"] - d6[["lag_sharpe", "lag_ret", "lag_dd", "lag_wr"]].max(axis=1))) > 1e-9:
        bad.append("реестр круга 6: мера не равна наибольшему из четырёх отставаний")
    if max(abs(d6["mera_t"] - d6[["lag_sharpe", "lag_ret", "lag_dd", "lag_wr_t"]].max(axis=1))) > 1e-9:
        bad.append("реестр круга 6: mera_t не равна наибольшему из четырёх отставаний с lag_wr_t")
    if max(abs(d6["lag_wr_t"] - d6.apply(lambda r: W.lag_wr_t(r["strat"], r["wr_t"]), axis=1))) > 1e-9:
        bad.append("реестр круга 6: lag_wr_t не совпадает с пересчётом по wr_t")
    if list(d6["admitted"]) != [M.admitted(r.sharpe, r.sharpe_h1, r.sharpe_h2, r.sharpe_next) for r in d6.itertuples()]:
        bad.append("реестр круга 6: допуск не совпадает с пересчётом")
    if [list(d6[c]) for c in ("fam", "base", "wts")] != [[getattr(p, c) for p in pts] for c in ("fam", "base", "wts")]:
        bad.append("реестр круга 6: семейство, база или веса не совпадают с сеткой")
    if d6["dd_port"].isna().any():
        bad.append("реестр круга 6: dd_port задан не у всех точек")
    return bad


def check_wrt(df):
    """Все строки реестра: lag_wr_t, mera_t, K_t согласованы между собой (K_t — по соседям круга строки); wr_t не выше 100; сохранённые ряды воспроизводят wr_t."""
    if "wr_t" not in df:
        return ["реестр: нет столбца wr_t (`cel.py --wrt`)"]
    bad = []
    if max(abs(df["lag_wr_t"] - df.apply(lambda r: W.lag_wr_t(r["strat"], r["wr_t"]), axis=1))) > 1e-9:
        bad.append("реестр: lag_wr_t не совпадает с пересчётом по wr_t")
    if max(abs(df["mera_t"] - df[["lag_sharpe", "lag_ret", "lag_dd", "lag_wr_t"]].max(axis=1))) > 1e-9:
        bad.append("реестр: mera_t не равна наибольшему из четырёх отставаний с lag_wr_t")
    if max(abs(df["K_t"] - df["name"].map(W.k_t_all(df)))) > 1e-9:
        bad.append("реестр: K_t не совпадает с пересчётом по соседям")
    for d in sorted(p for p in R.CEL.iterdir() if (p / "daily.parquet").exists()):
        wc, _ = R.load_series(d / "daily.parquet")
        got, row = W.wr_t(wc, M.rows_of(wc, *R.WIN["full"])), df[df["name"] == d.name].iloc[0]
        if abs(got - row["wr_t"]) > 1e-6:
            bad.append(f"{d.name} wr_t: {got} != {row['wr_t']}")
    return bad


def check_dop(vorota=V.VOROTA):
    """Первые 10 открытий: в `vorota_dop.csv` есть строка с wr_t…, равная пересчёту по сохранённым рядам позиций (`vorota/<№>/`); бары ворот не читаются."""
    by = {d["num"]: d for d in V.read_dop(Path(vorota).parent / V.DOP_NAME)[1]}
    bad = []
    for r in V.read_rows(vorota)[:N_OPENED6]:
        d = by.get(r["num"])
        if not d or not d.get("mera_pair_t"):
            bad.append(f"vorota_dop.csv: нет wr_t для открытия {r['num']} (`cel.py --wrt-vorota`)")
            continue
        want = V.wrt_of_opening(r, Path(vorota).parent / "vorota" / r["num"])
        bad += [f"vorota_dop.csv: открытие {r['num']} {k}: {d[k]} != {v}" for k, v in want.items() if abs(float(d[k]) - v) > 1e-9]
    return bad


def check_doc6(df):
    if not DOC6.DOC6.exists():
        return ["CEL_KRUG6.md нет"]
    return [] if DOC6.DOC6.read_text(encoding="utf-8") == DOC6.build(df) else ["CEL_KRUG6.md не совпадает с пересборкой из реестра"]


def doc6_if_run(df_all, d6):
    """Пересобрать документ круга 6, если круг посчитан (для `--doc`): ряды (существующие не пересчитываются) и текст."""
    if not len(d6):
        return None
    h, idx = D3.read_hourly("razrabotka"), D.read_imoex("razrabotka")
    mk = D3.build_market3(h, idx, "razrabotka", D.last_day("razrabotka"), D.read_rate("razrabotka"))
    save_series6(mk, df_all)
    DOC6.DOC6.write_text(DOC6.build(df_all), encoding="utf-8")
    return "CEL_KRUG6.md пересобран"
