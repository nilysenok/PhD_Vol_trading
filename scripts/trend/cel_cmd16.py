"""Т-009, Л44: команды круга 16 для `cel.py` — `--run krug16` (семейства KA…KE на разработке ≤ 30.12.2021, дозапись в реестр (прежние строки не меняются), ряды кандидатов, отпавших, основ и их основ без дивидендов,
`cel/vol_krug16.json`, CEL_KRUG16.md), пересборка документа (`--doc`), проверка реестра круга 16 (`--check`). Ворота не открываются; бары, индекс и дивиденды позже 30.12.2021 не читаются.
Здесь же сводные вызовы кругов 9–16 для `cel.py` (`check_late`, `doc_late`)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_cmd7 as C7  # noqa: E402
import cel_cmd15 as C15  # noqa: E402
import cel_doc16 as DOC16  # noqa: E402
import cel_grid16 as G16  # noqa: E402
import cel_metr as M  # noqa: E402
import cel_run as R  # noqa: E402
import cel_run9 as R9  # noqa: E402
import cel_run13 as R13  # noqa: E402
import cel_run16 as R16  # noqa: E402
import cel_vorota as V  # noqa: E402
import cel_wrt as W  # noqa: E402

TOL = 1e-9


def cmd_run16():
    df0 = R.read_reestr_all() if R.REESTR.exists() else None
    d_prev, d16 = R16.split16(df0) if df0 is not None else (None, None)
    if d_prev is None or "ret_k" not in df0 or not (d_prev["krug"] == 15).any():
        raise SystemExit("--run krug16: нужен реестр кругов 1–15 со столбцами ret_k, tpy_k, mera_k, K_k")
    if len(d16):
        raise SystemExit(f"{R.REESTR}: круг 16 уже записан ({len(d16)} точек); реестр только дополняется")
    mk, rate = C7.market7()
    bundle = R9.Bundle(mk)
    df16, stats = R16.run_krug16(bundle, rate, d_prev)
    R9.append_reestr9(df16)
    R16.VOL16.write_text(json.dumps(stats, ensure_ascii=False, indent=1, sort_keys=True), encoding="utf-8")
    df = R.read_reestr_all()
    save_series16(bundle, df)
    DOC16.DOC16.write_text(DOC16.build(df), encoding="utf-8")
    named, dropped, _, none = DOC16.select16(df, V.opened_pairs(16))
    print(f"посчитано {len(df16)} строк круга 16; допущено {int(df16['admitted'].sum())}; названо: {named}; отпали: {[(a, c) for a, c, *_ in dropped]}; без кандидата: {none}")


def ensure_series(bundle, df):
    """Функция: досчитать и сохранить ряд точки (реестр — `cel/<имя>/`), если его нет."""
    pts, names = G16.all_by_name16(), DOC16.own_names(df)

    def ensure(n):
        p = DOC16.series_path(n, names)
        if not p.exists():
            wc, wn = R13.wides13(bundle, pts[n])
            R.save_series(p, wc, wn)
    return ensure


def save_series16(bundle, df):
    """Ряды кандидатов, отпавших, четырёх основ и их основ без дивидендов (существующие не пересчитываются)."""
    ensure = ensure_series(bundle, df)
    named, dropped, _, _ = DOC16.select16(df, V.opened_pairs(16), ensure=ensure)
    by = df.set_index("name", drop=False)
    for n in list(named.values()) + [a for a, *_ in dropped] + list(G16.BASES.values()):
        ensure(n)
        ensure(by.loc[n, "base"])


def check_reestr16(d_prev, d16):
    """Круг 16: имена и порядок — как в сетке, номера подряд, K и K_t по соседям решётки, мера, mera_t, допуск, семейство, база, веса, dd_port, круг 16, стратегия, статистика весов (плеча нет)."""
    pts = G16.krug16()
    if list(d16["name"]) != [p.name for p in pts] or list(d16["num"]) != list(range(len(d_prev) + 1, len(d_prev) + len(d16) + 1)):
        return ["реестр круга 16: имена или номера не равны сетке круга 16"]
    bad = []
    for col, key in (("K", "mera"), ("K_t", "mera_t")):
        m = {**dict(zip(d_prev["name"], d_prev[key])), **dict(zip(d16["name"], d16[key]))}
        k = {n: sum([m[n]] + [m[x] for x in G16.neighbours_names(n)]) / (1 + len(G16.neighbours_names(n))) for n in d16["name"]}
        if max(abs(d16[col] - d16["name"].map(k))) > TOL:
            bad.append(f"реестр круга 16: {col} не совпадает с пересчётом по соседям")
    if max(abs(d16["mera"] - d16[["lag_sharpe", "lag_ret", "lag_dd", "lag_wr"]].max(axis=1))) > TOL:
        bad.append("реестр круга 16: мера не равна наибольшему из четырёх отставаний")
    if max(abs(d16["mera_t"] - d16[["lag_sharpe", "lag_ret", "lag_dd", "lag_wr_t"]].max(axis=1))) > TOL:
        bad.append("реестр круга 16: mera_t не равна наибольшему из четырёх отставаний с lag_wr_t")
    if max(abs(d16["lag_wr_t"] - d16.apply(lambda r: W.lag_wr_t(r["strat"], r["wr_t"]), axis=1))) > TOL:
        bad.append("реестр круга 16: lag_wr_t не совпадает с пересчётом по wr_t")
    if list(d16["admitted"]) != [M.admitted(r.sharpe, r.sharpe_h1, r.sharpe_h2, r.sharpe_next) for r in d16.itertuples()]:
        bad.append("реестр круга 16: допуск не совпадает с пересчётом")
    if [list(d16[c]) for c in ("fam", "base", "wts", "strat")] != [[getattr(p, c) for p in pts] for c in ("fam", "base", "wts", "strat")]:
        bad.append("реестр круга 16: семейство, база, веса или стратегия не совпадают с сеткой")
    if d16["dd_port"].isna().any() or (d16["krug"] != 16).any():
        bad.append("реестр круга 16: dd_port не задан или круг не 16")
    return bad + check_stats16(pts)


def check_stats16(pts):
    """`cel/vol_krug16.json`: у каждой точки есть статистика (веса, волатильность, заходы в отбор); сумма весов не больше 1 (плеча нет)."""
    st = DOC16.load_json(R16.VOL16)
    bad = [f"cel/vol_krug16.json: нет статистики у {p.name}" for p in pts if p.name not in st or "sel_runs" not in st[p.name]]
    return bad + [f"cel/vol_krug16.json: {n}: сумма весов {v['wsum']:.4f} > 1 или вес бумаги {v['wmax']:.4f} > 1" for n, v in st.items() if v["wsum"] > 1 + TOL or v["wmax"] > 1 + TOL]


def check_doc16(df):
    if not DOC16.DOC16.exists():
        return ["CEL_KRUG16.md нет"]
    return [] if DOC16.DOC16.read_text(encoding="utf-8") == DOC16.build(df) else ["CEL_KRUG16.md не совпадает с пересборкой из реестра"]


def doc16_all():
    """`--doc`: документ круга 16 из полного реестра (None — круг 16 не посчитан); недостающие ряды досчитываются."""
    df = R.read_reestr_all()
    if not (df["krug"] == 16).any():
        return None
    try:
        text = DOC16.build(df)
    except FileNotFoundError:
        mk, _ = C7.market7()
        save_series16(R9.Bundle(mk), df)
        text = DOC16.build(df)
    DOC16.DOC16.write_text(text, encoding="utf-8")
    return "CEL_KRUG16.md пересобран"


def check16(df_all=None):
    """Все проверки круга 16 для `--check` (реестр и документ); нет строк круга 16 — пусто."""
    df_all = R.read_reestr_all() if df_all is None else df_all
    d_prev, d16 = R16.split16(df_all)
    if not len(d16):
        return []
    bad = check_reestr16(d_prev, d16)
    return bad + (check_doc16(df_all) if not bad else [])


def check_late():
    """Проверки кругов 9–16 (реестр, документ) для `--check`."""
    return C15.check_late() + check16()


def doc_late():
    """Пересборка документов кругов 9–16 для `--doc`: сообщения о том, что пересобрано."""
    return C15.doc_late() + [m for m in (doc16_all(),) if m]
