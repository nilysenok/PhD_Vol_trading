"""Т-009, Л48: команды круга 19 для `cel.py` — `--run krug19` (семейства NA…ND на разработке ≤ 30.12.2021, дозапись в реестр (прежние строки не меняются), ряды узлов, кандидатов, отпавших и основ,
`cel/vol_krug19.json`, CEL_KRUG19.md), пересборка документа (`--doc`), проверка реестра круга 19 (`--check`). Ворота не открываются; бары, индекс и дивиденды позже 30.12.2021 не читаются.
Здесь же сводные вызовы кругов 9–19 для `cel.py` (`check_late`, `doc_late`)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_cmd7 as C7  # noqa: E402
import cel_cmd18 as C18  # noqa: E402
import cel_doc19 as DOC19  # noqa: E402
import cel_grid19 as G19  # noqa: E402
import cel_metr as M  # noqa: E402
import cel_run as R  # noqa: E402
import cel_run9 as R9  # noqa: E402
import cel_run13 as R13  # noqa: E402
import cel_run19 as R19  # noqa: E402
import cel_vorota as V  # noqa: E402
import cel_wrt as W  # noqa: E402

TOL = 1e-9
CAP = 0.5 + TOL                                                                   # вес одной бумаги не больше 50 % капитала (у всех точек круга 19 — 1/3)


def cmd_run19():
    df0 = R.read_reestr_all() if R.REESTR.exists() else None
    d_prev, d19 = R19.split19(df0) if df0 is not None else (None, None)
    if d_prev is None or "ret_k" not in df0 or not (d_prev["krug"] == 18).any():
        raise SystemExit("--run krug19: нужен реестр кругов 1–18 со столбцами ret_k, tpy_k, mera_k, K_k")
    if len(d19):
        raise SystemExit(f"{R.REESTR}: круг 19 уже записан ({len(d19)} точек); реестр только дополняется")
    mk, rate = C7.market7()
    bundle = R9.Bundle(mk)
    df19, stats = R19.run_krug19(bundle, rate, d_prev)
    R9.append_reestr9(df19)
    R19.VOL19.write_text(json.dumps(stats, ensure_ascii=False, indent=1, sort_keys=True), encoding="utf-8")
    df = R.read_reestr_all()
    save_series19(bundle, df)
    DOC19.DOC19.write_text(DOC19.build(df), encoding="utf-8")
    named, dropped, _, none = DOC19.select19(df, V.opened_pairs(19))
    print(f"посчитано {len(df19)} строк круга 19; допущено {int(df19['admitted'].sum())}; названо: {named}; отпали: {[(a, c) for a, c, *_ in dropped]}; без кандидата: {none}")


def ensure_series(bundle, df):
    """Функция: досчитать и сохранить ряд точки (реестр — `cel/<имя>/`), если его нет."""
    pts, names = G19.all_by_name19(), DOC19.own_names(df)

    def ensure(n):
        p = DOC19.series_path(n, names)
        if not p.exists():
            wc, wn = R13.wides13(bundle, pts[n])
            R.save_series(p, wc, wn)
    return ensure


def save_series19(bundle, df):
    """Ряды узлов семейств, кандидатов, отпавших, четырёх основ и основ без дивидендов кандидатов и основ (существующие не пересчитываются)."""
    ensure = ensure_series(bundle, df)
    named, dropped, _, _ = DOC19.select19(df, V.opened_pairs(19), ensure=ensure)
    by = df.set_index("name", drop=False)
    for n in [x for f in G19.FAMILY_RU19 for x in G19.family_nodes(f)]:
        ensure(n)
    for n in list(named.values()) + [a for a, *_ in dropped] + list(G19.BASES.values()):
        ensure(n)
        ensure(by.loc[n, "base"])


def check_reestr19(d_prev, d19):
    """Круг 19: имена и порядок — как в сетке, номера подряд, K и K_t по соседям решётки, мера, mera_t, допуск, семейство, база, веса, dd_port, круг 19, стратегия, статистика весов (плеча нет)."""
    pts = G19.krug19()
    if list(d19["name"]) != [p.name for p in pts] or list(d19["num"]) != list(range(len(d_prev) + 1, len(d_prev) + len(d19) + 1)):
        return ["реестр круга 19: имена или номера не равны сетке круга 19"]
    bad = []
    for col, key in (("K", "mera"), ("K_t", "mera_t")):
        m = {**dict(zip(d_prev["name"], d_prev[key])), **dict(zip(d19["name"], d19[key]))}
        k = {n: sum([m[n]] + [m[x] for x in G19.neighbours_names(n)]) / (1 + len(G19.neighbours_names(n))) for n in d19["name"]}
        if max(abs(d19[col] - d19["name"].map(k))) > TOL:
            bad.append(f"реестр круга 19: {col} не совпадает с пересчётом по соседям")
    if max(abs(d19["mera"] - d19[["lag_sharpe", "lag_ret", "lag_dd", "lag_wr"]].max(axis=1))) > TOL:
        bad.append("реестр круга 19: мера не равна наибольшему из четырёх отставаний")
    if max(abs(d19["mera_t"] - d19[["lag_sharpe", "lag_ret", "lag_dd", "lag_wr_t"]].max(axis=1))) > TOL:
        bad.append("реестр круга 19: mera_t не равна наибольшему из четырёх отставаний с lag_wr_t")
    if max(abs(d19["lag_wr_t"] - d19.apply(lambda r: W.lag_wr_t(r["strat"], r["wr_t"]), axis=1))) > TOL:
        bad.append("реестр круга 19: lag_wr_t не совпадает с пересчётом по wr_t")
    if list(d19["admitted"]) != [M.admitted(r.sharpe, r.sharpe_h1, r.sharpe_h2, r.sharpe_next) for r in d19.itertuples()]:
        bad.append("реестр круга 19: допуск не совпадает с пересчётом")
    if [list(d19[c]) for c in ("fam", "base", "wts", "strat")] != [[getattr(p, c) for p in pts] for c in ("fam", "base", "wts", "strat")]:
        bad.append("реестр круга 19: семейство, база, веса или стратегия не совпадают с сеткой")
    if d19["dd_port"].isna().any() or (d19["krug"] != 19).any():
        bad.append("реестр круга 19: dd_port не задан или круг не 19")
    return bad + check_stats19(pts)


def check_stats19(pts):
    """`cel/vol_krug19.json`: у каждой точки есть статистика (веса, волатильность, заходы в отбор, `maxn`); сумма весов не больше 1 (плеча нет), вес одной бумаги не больше 50 %, число бумаг на местах одновременно не больше числа мест."""
    st = DOC19.load_json(R19.VOL19)
    bad = [f"cel/vol_krug19.json: нет статистики у {p.name}" for p in pts if p.name not in st or "sel_runs" not in st[p.name] or "maxn" not in st[p.name]]
    bad += [f"cel/vol_krug19.json: {p.name}: одновременно {st[p.name]['maxn']} бумаг при {p.o('top')} местах" for p in pts if p.name in st and st[p.name].get("maxn", 0) > p.o("top")]
    return bad + [f"cel/vol_krug19.json: {n}: сумма весов {v['wsum']:.4f} > 1 или вес бумаги {v['wmax']:.4f} > 50 %" for n, v in st.items() if v["wsum"] > 1 + TOL or v["wmax"] > CAP]


def check_doc19(df):
    if not DOC19.DOC19.exists():
        return ["CEL_KRUG19.md нет"]
    return [] if DOC19.DOC19.read_text(encoding="utf-8") == DOC19.build(df) else ["CEL_KRUG19.md не совпадает с пересборкой из реестра"]


def doc19_all():
    """`--doc`: документ круга 19 из полного реестра (None — круг 19 не посчитан); недостающие ряды досчитываются."""
    df = R.read_reestr_all()
    if not (df["krug"] == 19).any():
        return None
    try:
        text = DOC19.build(df)
    except FileNotFoundError:
        mk, _ = C7.market7()
        save_series19(R9.Bundle(mk), df)
        text = DOC19.build(df)
    DOC19.DOC19.write_text(text, encoding="utf-8")
    return "CEL_KRUG19.md пересобран"


def check19(df_all=None):
    """Все проверки круга 19 для `--check` (реестр и документ); нет строк круга 19 — пусто."""
    df_all = R.read_reestr_all() if df_all is None else df_all
    d_prev, d19 = R19.split19(df_all)
    if not len(d19):
        return []
    bad = check_reestr19(d_prev, d19)
    return bad + (check_doc19(df_all) if not bad else [])


def check_late():
    """Проверки кругов 9–19 (реестр, документ) для `--check`."""
    return C18.check_late() + check19()


def doc_late():
    """Пересборка документов кругов 9–19 для `--doc`: сообщения о том, что пересобрано."""
    return C18.doc_late() + [m for m in (doc19_all(),) if m]
