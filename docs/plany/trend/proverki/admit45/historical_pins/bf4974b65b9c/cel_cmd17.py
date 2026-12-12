"""Т-009, Л45: команды круга 17 для `cel.py` — `--run krug17` (семейства LA…LE на разработке ≤ 30.12.2021, дозапись в реестр (прежние строки не меняются), ряды кандидатов, отпавших, основ и их основ без дивидендов,
`cel/vol_krug17.json`, CEL_KRUG17.md), пересборка документа (`--doc`), проверка реестра круга 17 (`--check`). Ворота не открываются; бары, индекс и дивиденды позже 30.12.2021 не читаются.
Здесь же сводные вызовы кругов 9–17 для `cel.py` (`check_late`, `doc_late`)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_cmd7 as C7  # noqa: E402
import cel_cmd16 as C16  # noqa: E402
import cel_doc17 as DOC17  # noqa: E402
import cel_grid17 as G17  # noqa: E402
import cel_metr as M  # noqa: E402
import cel_run as R  # noqa: E402
import cel_run9 as R9  # noqa: E402
import cel_run13 as R13  # noqa: E402
import cel_run17 as R17  # noqa: E402
import cel_vorota as V  # noqa: E402
import cel_wrt as W  # noqa: E402

TOL = 1e-9


def cmd_run17():
    df0 = R.read_reestr_all() if R.REESTR.exists() else None
    d_prev, d17 = R17.split17(df0) if df0 is not None else (None, None)
    if d_prev is None or "ret_k" not in df0 or not (d_prev["krug"] == 16).any():
        raise SystemExit("--run krug17: нужен реестр кругов 1–16 со столбцами ret_k, tpy_k, mera_k, K_k")
    if len(d17):
        raise SystemExit(f"{R.REESTR}: круг 17 уже записан ({len(d17)} точек); реестр только дополняется")
    mk, rate = C7.market7()
    bundle = R9.Bundle(mk)
    df17, stats = R17.run_krug17(bundle, rate, d_prev)
    R9.append_reestr9(df17)
    R17.VOL17.write_text(json.dumps(stats, ensure_ascii=False, indent=1, sort_keys=True), encoding="utf-8")
    df = R.read_reestr_all()
    save_series17(bundle, df)
    DOC17.DOC17.write_text(DOC17.build(df), encoding="utf-8")
    named, dropped, _, none = DOC17.select17(df, V.opened_pairs(17))
    print(f"посчитано {len(df17)} строк круга 17; допущено {int(df17['admitted'].sum())}; названо: {named}; отпали: {[(a, c) for a, c, *_ in dropped]}; без кандидата: {none}")


def ensure_series(bundle, df):
    """Функция: досчитать и сохранить ряд точки (реестр — `cel/<имя>/`), если его нет."""
    pts, names = G17.all_by_name17(), DOC17.own_names(df)

    def ensure(n):
        p = DOC17.series_path(n, names)
        if not p.exists():
            wc, wn = R13.wides13(bundle, pts[n])
            R.save_series(p, wc, wn)
    return ensure


def save_series17(bundle, df):
    """Ряды кандидатов, отпавших, четырёх основ, названных точек LD и их основ без дивидендов (существующие не пересчитываются)."""
    ensure = ensure_series(bundle, df)
    named, dropped, _, _ = DOC17.select17(df, V.opened_pairs(17), ensure=ensure)
    by = df.set_index("name", drop=False)
    for n in list(named.values()) + [a for a, *_ in dropped] + list(G17.BASES.values()) + G17.family_nodes("LD") + G17.family_nodes("LC"):
        ensure(n)
        ensure(by.loc[n, "base"])


def check_reestr17(d_prev, d17):
    """Круг 17: имена и порядок — как в сетке, номера подряд, K и K_t по соседям решётки, мера, mera_t, допуск, семейство, база, веса, dd_port, круг 17, стратегия, статистика весов (плеча нет)."""
    pts = G17.krug17()
    if list(d17["name"]) != [p.name for p in pts] or list(d17["num"]) != list(range(len(d_prev) + 1, len(d_prev) + len(d17) + 1)):
        return ["реестр круга 17: имена или номера не равны сетке круга 17"]
    bad = []
    for col, key in (("K", "mera"), ("K_t", "mera_t")):
        m = {**dict(zip(d_prev["name"], d_prev[key])), **dict(zip(d17["name"], d17[key]))}
        k = {n: sum([m[n]] + [m[x] for x in G17.neighbours_names(n)]) / (1 + len(G17.neighbours_names(n))) for n in d17["name"]}
        if max(abs(d17[col] - d17["name"].map(k))) > TOL:
            bad.append(f"реестр круга 17: {col} не совпадает с пересчётом по соседям")
    if max(abs(d17["mera"] - d17[["lag_sharpe", "lag_ret", "lag_dd", "lag_wr"]].max(axis=1))) > TOL:
        bad.append("реестр круга 17: мера не равна наибольшему из четырёх отставаний")
    if max(abs(d17["mera_t"] - d17[["lag_sharpe", "lag_ret", "lag_dd", "lag_wr_t"]].max(axis=1))) > TOL:
        bad.append("реестр круга 17: mera_t не равна наибольшему из четырёх отставаний с lag_wr_t")
    if max(abs(d17["lag_wr_t"] - d17.apply(lambda r: W.lag_wr_t(r["strat"], r["wr_t"]), axis=1))) > TOL:
        bad.append("реестр круга 17: lag_wr_t не совпадает с пересчётом по wr_t")
    if list(d17["admitted"]) != [M.admitted(r.sharpe, r.sharpe_h1, r.sharpe_h2, r.sharpe_next) for r in d17.itertuples()]:
        bad.append("реестр круга 17: допуск не совпадает с пересчётом")
    if [list(d17[c]) for c in ("fam", "base", "wts", "strat")] != [[getattr(p, c) for p in pts] for c in ("fam", "base", "wts", "strat")]:
        bad.append("реестр круга 17: семейство, база, веса или стратегия не совпадают с сеткой")
    if d17["dd_port"].isna().any() or (d17["krug"] != 17).any():
        bad.append("реестр круга 17: dd_port не задан или круг не 17")
    return bad + check_stats17(pts)


def check_stats17(pts):
    """`cel/vol_krug17.json`: у каждой точки есть статистика (веса, волатильность, заходы в отбор); сумма весов не больше 1 (плеча нет); у точек `tpG` — дни выходов по цели."""
    st = DOC17.load_json(R17.VOL17)
    bad = [f"cel/vol_krug17.json: нет статистики у {p.name}" for p in pts if p.name not in st or "sel_runs" not in st[p.name] or (getattr(p, "tp", 0.0) and "tp_days" not in st[p.name])]
    return bad + [f"cel/vol_krug17.json: {n}: сумма весов {v['wsum']:.4f} > 1 или вес бумаги {v['wmax']:.4f} > 1" for n, v in st.items() if v["wsum"] > 1 + TOL or v["wmax"] > 1 + TOL]


def check_doc17(df):
    if not DOC17.DOC17.exists():
        return ["CEL_KRUG17.md нет"]
    return [] if DOC17.DOC17.read_text(encoding="utf-8") == DOC17.build(df) else ["CEL_KRUG17.md не совпадает с пересборкой из реестра"]


def doc17_all():
    """`--doc`: документ круга 17 из полного реестра (None — круг 17 не посчитан); недостающие ряды досчитываются."""
    df = R.read_reestr_all()
    if not (df["krug"] == 17).any():
        return None
    try:
        text = DOC17.build(df)
    except FileNotFoundError:
        mk, _ = C7.market7()
        save_series17(R9.Bundle(mk), df)
        text = DOC17.build(df)
    DOC17.DOC17.write_text(text, encoding="utf-8")
    return "CEL_KRUG17.md пересобран"


def check17(df_all=None):
    """Все проверки круга 17 для `--check` (реестр и документ); нет строк круга 17 — пусто."""
    df_all = R.read_reestr_all() if df_all is None else df_all
    d_prev, d17 = R17.split17(df_all)
    if not len(d17):
        return []
    bad = check_reestr17(d_prev, d17)
    return bad + (check_doc17(df_all) if not bad else [])


def check_late():
    """Проверки кругов 9–17 (реестр, документ) для `--check`."""
    return C16.check_late() + check17()


def doc_late():
    """Пересборка документов кругов 9–17 для `--doc`: сообщения о том, что пересобрано."""
    return C16.doc_late() + [m for m in (doc17_all(),) if m]
