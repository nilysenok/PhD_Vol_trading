"""Т-009, Л61: команды круга 29 для `cel.py` — `--run krug29` (семейства YA…YC, только S4, на разработке ≤ 30.12.2021, дозапись в реестр (прежние строки не меняются), ряды узлов, кандидатов, отпавших и основ,
`cel/vol_krug29.json`, CEL_KRUG29.md), пересборка документа (`--doc`), проверка реестра круга 29 (`--check`). Ворота не открываются; бары, индекс, ставка и дивиденды позже 30.12.2021 не читаются.
Здесь же сводные вызовы кругов 9–29 для `cel.py` (`check_late`, `doc_late`); проверки реестра — как у круга 28 (`cel_cmd28`)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_cmd7 as C7  # noqa: E402
import cel_cmd28 as C28  # noqa: E402
import cel_doc29 as DOC29  # noqa: E402
import cel_grid29 as G29  # noqa: E402
import cel_metr as M  # noqa: E402
import cel_run as R  # noqa: E402
import cel_run9 as R9  # noqa: E402
import cel_run13 as R13  # noqa: E402
import cel_run29 as R29  # noqa: E402
import cel_vorota as V  # noqa: E402
import cel_wrt as W  # noqa: E402

TOL, CAP = C28.TOL, C28.CAP                                                       # вес одной бумаги не больше 50 % капитала (у `wS50`)


def cmd_run29():
    df0 = R.read_reestr_all() if R.REESTR.exists() else None
    d_prev, d29 = R29.split29(df0) if df0 is not None else (None, None)
    if d_prev is None or "ret_k" not in df0 or not (d_prev["krug"] == 28).any():
        raise SystemExit("--run krug29: нужен реестр кругов 1–28 со столбцами ret_k, tpy_k, mera_k, K_k")
    if len(d29):
        raise SystemExit(f"{R.REESTR}: круг 29 уже записан ({len(d29)} точек); реестр только дополняется")
    mk, rate = C7.market7()
    bundle = R9.Bundle(mk)
    df29, stats = R29.run_krug29(bundle, rate, d_prev)
    R9.append_reestr9(df29)
    R29.VOL29.write_text(json.dumps(stats, ensure_ascii=False, indent=1, sort_keys=True), encoding="utf-8")
    df = R.read_reestr_all()
    save_series29(bundle, df)
    DOC29.DOC29.write_text(DOC29.build(df), encoding="utf-8")
    named, dropped, _, none = DOC29.select29(df, V.opened_pairs(29))
    print(f"посчитано {len(df29)} строк круга 29; допущено {int(df29['admitted'].sum())}; названо: {named}; отпали: {[(a, c) for a, c, *_ in dropped]}; без кандидата: {none}")


def ensure_series(bundle, df):
    """Функция: досчитать и сохранить ряд точки (реестр — `cel/<имя>/`), если его нет."""
    pts, names = G29.all_by_name29(), DOC29.own_names(df)

    def ensure(n):
        p = DOC29.series_path(n, names)
        if not p.exists():
            wc, wn = R13.wides13(bundle, pts[n])
            R.save_series(p, wc, wn)
    return ensure


def save_series29(bundle, df):
    """Ряды узлов семейств, кандидатов, отпавших и основ без дивидендов кандидатов (существующие не пересчитываются); S4w и ряды открытых точек — уже сохранены (`cel/<имя>/` или `cel/otkr_razrabotka/<имя>/`)."""
    ensure = ensure_series(bundle, df)
    named, dropped, _, _ = DOC29.select29(df, V.opened_pairs(29), ensure=ensure)
    by = df.set_index("name", drop=False)
    for n in [x for f in G29.FAMILY_RU29 for x in G29.family_nodes(f)]:
        ensure(n)
    for n in list(named.values()) + [a for a, *_ in dropped]:
        ensure(n)
        ensure(by.loc[n, "base"])


def check_reestr29(d_prev, d29):
    """Круг 29: имена и порядок — как в сетке, номера подряд, K и K_t по соседям решётки, мера, mera_t, допуск, семейство, база, веса, dd_port, круг 29, стратегия."""
    pts = G29.krug29()
    if list(d29["name"]) != [p.name for p in pts] or list(d29["num"]) != list(range(len(d_prev) + 1, len(d_prev) + len(d29) + 1)):
        return ["реестр круга 29: имена или номера не равны сетке круга 29"]
    bad = []
    for col, key in (("K", "mera"), ("K_t", "mera_t")):
        m = {**dict(zip(d_prev["name"], d_prev[key])), **dict(zip(d29["name"], d29[key]))}
        k = {n: sum([m[n]] + [m[x] for x in G29.neighbours_names(n)]) / (1 + len(G29.neighbours_names(n))) for n in d29["name"]}
        if max(abs(d29[col] - d29["name"].map(k))) > TOL:
            bad.append(f"реестр круга 29: {col} не совпадает с пересчётом по соседям")
    if max(abs(d29["mera"] - d29[["lag_sharpe", "lag_ret", "lag_dd", "lag_wr"]].max(axis=1))) > TOL:
        bad.append("реестр круга 29: мера не равна наибольшему из четырёх отставаний")
    if max(abs(d29["mera_t"] - d29[["lag_sharpe", "lag_ret", "lag_dd", "lag_wr_t"]].max(axis=1))) > TOL:
        bad.append("реестр круга 29: mera_t не равна наибольшему из четырёх отставаний с lag_wr_t")
    if max(abs(d29["lag_wr_t"] - d29.apply(lambda r: W.lag_wr_t(r["strat"], r["wr_t"]), axis=1))) > TOL:
        bad.append("реестр круга 29: lag_wr_t не совпадает с пересчётом по wr_t")
    if list(d29["admitted"]) != [M.admitted(r.sharpe, r.sharpe_h1, r.sharpe_h2, r.sharpe_next) for r in d29.itertuples()]:
        bad.append("реестр круга 29: допуск не совпадает с пересчётом")
    if [list(d29[c]) for c in ("fam", "base", "wts", "strat")] != [[getattr(p, c) for p in pts] for c in ("fam", "base", "wts", "strat")]:
        bad.append("реестр круга 29: семейство, база, веса или стратегия не совпадают с сеткой")
    if d29["dd_port"].isna().any() or (d29["krug"] != 29).any():
        bad.append("реестр круга 29: dd_port не задан или круг не 29")
    return bad + check_stats29(pts)


def check_stats29(pts):
    """`cel/vol_krug29.json`: у каждой точки есть статистика (веса, волатильность, заходы в отбор, `maxn`, оборот `turn` и `compose` в [0; 1], у `da` — `da_any`, `da_chg`); сумма весов не больше 1 (плеча нет),
    вес одной бумаги не больше 50 %, число бумаг на местах одновременно не больше числа мест точки."""
    st = DOC29.load_json(R29.VOL29)
    bad = [f"cel/vol_krug29.json: нет статистики у {p.name}" for p in pts if p.name not in st or "sel_runs" not in st[p.name] or "maxn" not in st[p.name]]
    bad += [f"cel/vol_krug29.json: {p.name}: одновременно {st[p.name]['maxn']} бумаг при {p.o('top')} местах" for p in pts if p.name in st and st[p.name].get("maxn", 0) > p.o("top")]
    bad += [f"cel/vol_krug29.json: {p.name}: нет оборота отбора или состава мест в [0; 1]" for p in pts if p.name in st and not (0 <= st[p.name].get("turn", -1) <= 1 and 0 <= st[p.name].get("compose", -1) <= 1)]
    bad += [f"cel/vol_krug29.json: {p.name}: нет da_any / da_chg" for p in pts if p.da and p.name in st and not (0 <= st[p.name].get("da_any", -1) <= 1 and 0 <= st[p.name].get("da_chg", -1) <= 1)]
    return bad + [f"cel/vol_krug29.json: {n}: сумма весов {v['wsum']:.4f} > 1 или вес бумаги {v['wmax']:.4f} > 50 %" for n, v in st.items() if v["wsum"] > 1 + TOL or v["wmax"] > CAP]


def check_doc29(df):
    if not DOC29.DOC29.exists():
        return ["CEL_KRUG29.md нет"]
    return [] if DOC29.DOC29.read_text(encoding="utf-8") == DOC29.build(df) else ["CEL_KRUG29.md не совпадает с пересборкой из реестра"]


def doc29_all():
    """`--doc`: документ круга 29 из полного реестра (None — круг 29 не посчитан); недостающие ряды досчитываются."""
    df = R.read_reestr_all()
    if not (df["krug"] == 29).any():
        return None
    try:
        text = DOC29.build(df)
    except FileNotFoundError:
        mk, _ = C7.market7()
        save_series29(R9.Bundle(mk), df)
        text = DOC29.build(df)
    DOC29.DOC29.write_text(text, encoding="utf-8")
    return "CEL_KRUG29.md пересобран"


def check29(df_all=None):
    """Все проверки круга 29 для `--check` (реестр и документ); нет строк круга 29 — пусто."""
    df_all = R.read_reestr_all() if df_all is None else df_all
    d_prev, d29 = R29.split29(df_all)
    if not len(d29):
        return []
    bad = check_reestr29(d_prev, d29)
    return bad + (check_doc29(df_all) if not bad else [])


def check_late():
    """Проверки кругов 9–29 (реестр, документ) для `--check`."""
    return C28.check_late() + check29()


def doc_late():
    """Пересборка документов кругов 9–29 для `--doc`: сообщения о том, что пересобрано."""
    return C28.doc_late() + [m for m in (doc29_all(),) if m]
