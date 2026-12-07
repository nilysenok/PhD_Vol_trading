"""Т-009, Л47: команды круга 18 для `cel.py` — `--run krug18` (семейства MA…MD на разработке ≤ 30.12.2021, дозапись в реестр (прежние строки не меняются), ряды узлов, справочных точек, кандидатов, отпавших и основ,
`cel/vol_krug18.json`, CEL_KRUG18.md), пересборка документа (`--doc`), проверка реестра круга 18 (`--check`). Ворота не открываются; бары, индекс и дивиденды позже 30.12.2021 не читаются.
Здесь же сводные вызовы кругов 9–18 для `cel.py` (`check_late`, `doc_late`)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_cmd7 as C7  # noqa: E402
import cel_cmd17 as C17  # noqa: E402
import cel_doc18 as DOC18  # noqa: E402
import cel_grid18 as G18  # noqa: E402
import cel_metr as M  # noqa: E402
import cel_run as R  # noqa: E402
import cel_run9 as R9  # noqa: E402
import cel_run13 as R13  # noqa: E402
import cel_run18 as R18  # noqa: E402
import cel_vorota as V  # noqa: E402
import cel_wrt as W  # noqa: E402

TOL = 1e-9
CAP = 0.5 + TOL                                                                   # вес одной бумаги не больше 50 % капитала (у всех точек круга 18)


def cmd_run18():
    df0 = R.read_reestr_all() if R.REESTR.exists() else None
    d_prev, d18 = R18.split18(df0) if df0 is not None else (None, None)
    if d_prev is None or "ret_k" not in df0 or not (d_prev["krug"] == 17).any():
        raise SystemExit("--run krug18: нужен реестр кругов 1–17 со столбцами ret_k, tpy_k, mera_k, K_k")
    if len(d18):
        raise SystemExit(f"{R.REESTR}: круг 18 уже записан ({len(d18)} точек); реестр только дополняется")
    mk, rate = C7.market7()
    bundle = R9.Bundle(mk)
    df18, stats = R18.run_krug18(bundle, rate, d_prev)
    R9.append_reestr9(df18)
    R18.VOL18.write_text(json.dumps(stats, ensure_ascii=False, indent=1, sort_keys=True), encoding="utf-8")
    df = R.read_reestr_all()
    save_series18(bundle, df)
    DOC18.DOC18.write_text(DOC18.build(df), encoding="utf-8")
    named, dropped, _, none = DOC18.select18(df, V.opened_pairs(18))
    print(f"посчитано {len(df18)} строк круга 18; допущено {int(df18['admitted'].sum())}; названо: {named}; отпали: {[(a, c) for a, c, *_ in dropped]}; без кандидата: {none}")


def ensure_series(bundle, df):
    """Функция: досчитать и сохранить ряд точки (реестр — `cel/<имя>/`), если его нет."""
    pts, names = G18.all_by_name18(), DOC18.own_names(df)

    def ensure(n):
        p = DOC18.series_path(n, names)
        if not p.exists():
            wc, wn = R13.wides13(bundle, pts[n])
            R.save_series(p, wc, wn)
    return ensure


def save_series18(bundle, df):
    """Ряды узлов семейств, справочных точек MAu, кандидатов, отпавших, четырёх основ и основ без дивидендов кандидатов и основ (существующие не пересчитываются)."""
    ensure = ensure_series(bundle, df)
    named, dropped, _, _ = DOC18.select18(df, V.opened_pairs(18), ensure=ensure)
    by = df.set_index("name", drop=False)
    for n in [x for f in G18.FAMILY_RU18 for x in G18.family_nodes(f)] + G18.family_nodes(G18.MAU):
        ensure(n)
    for n in list(named.values()) + [a for a, *_ in dropped] + list(G18.BASES.values()):
        ensure(n)
        ensure(by.loc[n, "base"])


def check_reestr18(d_prev, d18):
    """Круг 18: имена и порядок — как в сетке, номера подряд, K и K_t по соседям решётки, мера, mera_t, допуск, семейство, база, веса, dd_port, круг 18, стратегия, статистика весов (плеча нет)."""
    pts = G18.krug18()
    if list(d18["name"]) != [p.name for p in pts] or list(d18["num"]) != list(range(len(d_prev) + 1, len(d_prev) + len(d18) + 1)):
        return ["реестр круга 18: имена или номера не равны сетке круга 18"]
    bad = []
    for col, key in (("K", "mera"), ("K_t", "mera_t")):
        m = {**dict(zip(d_prev["name"], d_prev[key])), **dict(zip(d18["name"], d18[key]))}
        k = {n: sum([m[n]] + [m[x] for x in G18.neighbours_names(n)]) / (1 + len(G18.neighbours_names(n))) for n in d18["name"]}
        if max(abs(d18[col] - d18["name"].map(k))) > TOL:
            bad.append(f"реестр круга 18: {col} не совпадает с пересчётом по соседям")
    if max(abs(d18["mera"] - d18[["lag_sharpe", "lag_ret", "lag_dd", "lag_wr"]].max(axis=1))) > TOL:
        bad.append("реестр круга 18: мера не равна наибольшему из четырёх отставаний")
    if max(abs(d18["mera_t"] - d18[["lag_sharpe", "lag_ret", "lag_dd", "lag_wr_t"]].max(axis=1))) > TOL:
        bad.append("реестр круга 18: mera_t не равна наибольшему из четырёх отставаний с lag_wr_t")
    if max(abs(d18["lag_wr_t"] - d18.apply(lambda r: W.lag_wr_t(r["strat"], r["wr_t"]), axis=1))) > TOL:
        bad.append("реестр круга 18: lag_wr_t не совпадает с пересчётом по wr_t")
    if list(d18["admitted"]) != [M.admitted(r.sharpe, r.sharpe_h1, r.sharpe_h2, r.sharpe_next) for r in d18.itertuples()]:
        bad.append("реестр круга 18: допуск не совпадает с пересчётом")
    if [list(d18[c]) for c in ("fam", "base", "wts", "strat")] != [[getattr(p, c) for p in pts] for c in ("fam", "base", "wts", "strat")]:
        bad.append("реестр круга 18: семейство, база, веса или стратегия не совпадают с сеткой")
    if d18["dd_port"].isna().any() or (d18["krug"] != 18).any():
        bad.append("реестр круга 18: dd_port не задан или круг не 18")
    return bad + check_stats18(pts)


def check_stats18(pts):
    """`cel/vol_krug18.json`: у каждой точки есть статистика (веса, волатильность, заходы в отбор); сумма весов не больше 1 (плеча нет), вес одной бумаги не больше 50 % капитала, число бумаг на местах одновременно не больше числа мест."""
    st = DOC18.load_json(R18.VOL18)
    bad = [f"cel/vol_krug18.json: нет статистики у {p.name}" for p in pts if p.name not in st or "sel_runs" not in st[p.name] or "maxn" not in st[p.name]]
    bad += [f"cel/vol_krug18.json: {p.name}: одновременно {st[p.name]['maxn']} бумаг при {p.o('top')} местах" for p in pts if p.name in st and st[p.name].get("maxn", 0) > p.o("top")]
    return bad + [f"cel/vol_krug18.json: {n}: сумма весов {v['wsum']:.4f} > 1 или вес бумаги {v['wmax']:.4f} > 50 %" for n, v in st.items() if v["wsum"] > 1 + TOL or v["wmax"] > CAP]


def check_doc18(df):
    if not DOC18.DOC18.exists():
        return ["CEL_KRUG18.md нет"]
    return [] if DOC18.DOC18.read_text(encoding="utf-8") == DOC18.build(df) else ["CEL_KRUG18.md не совпадает с пересборкой из реестра"]


def doc18_all():
    """`--doc`: документ круга 18 из полного реестра (None — круг 18 не посчитан); недостающие ряды досчитываются."""
    df = R.read_reestr_all()
    if not (df["krug"] == 18).any():
        return None
    try:
        text = DOC18.build(df)
    except FileNotFoundError:
        mk, _ = C7.market7()
        save_series18(R9.Bundle(mk), df)
        text = DOC18.build(df)
    DOC18.DOC18.write_text(text, encoding="utf-8")
    return "CEL_KRUG18.md пересобран"


def check18(df_all=None):
    """Все проверки круга 18 для `--check` (реестр и документ); нет строк круга 18 — пусто."""
    df_all = R.read_reestr_all() if df_all is None else df_all
    d_prev, d18 = R18.split18(df_all)
    if not len(d18):
        return []
    bad = check_reestr18(d_prev, d18)
    return bad + (check_doc18(df_all) if not bad else [])


def check_late():
    """Проверки кругов 9–18 (реестр, документ) для `--check`."""
    return C17.check_late() + check18()


def doc_late():
    """Пересборка документов кругов 9–18 для `--doc`: сообщения о том, что пересобрано."""
    return C17.doc_late() + [m for m in (doc18_all(),) if m]
