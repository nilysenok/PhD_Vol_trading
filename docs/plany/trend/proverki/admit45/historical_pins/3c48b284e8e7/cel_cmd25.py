"""Т-009, Л57: команды круга 25 для `cel.py` — `--run krug25` (семейства UA…UC, только S4, на разработке ≤ 30.12.2021, дозапись в реестр (прежние строки не меняются), ряды узлов, кандидатов, отпавших и основ,
`cel/vol_krug25.json`, CEL_KRUG25.md), пересборка документа (`--doc`), проверка реестра круга 25 (`--check`). Ворота не открываются; бары, индекс, ставка и дивиденды позже 30.12.2021 не читаются.
Здесь же сводные вызовы кругов 9–25 для `cel.py` (`check_late`, `doc_late`)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_cmd7 as C7  # noqa: E402
import cel_cmd24 as C24  # noqa: E402
import cel_doc25 as DOC25  # noqa: E402
import cel_grid25 as G25  # noqa: E402
import cel_metr as M  # noqa: E402
import cel_run as R  # noqa: E402
import cel_run9 as R9  # noqa: E402
import cel_run13 as R13  # noqa: E402
import cel_run25 as R25  # noqa: E402
import cel_vorota as V  # noqa: E402
import cel_wrt as W  # noqa: E402

TOL, CAP = C24.TOL, C24.CAP                                                       # вес одной бумаги не больше 50 % капитала (у `wS50` — до 50 %, у остальных — 1/3)


def cmd_run25():
    df0 = R.read_reestr_all() if R.REESTR.exists() else None
    d_prev, d25 = R25.split25(df0) if df0 is not None else (None, None)
    if d_prev is None or "ret_k" not in df0 or not (d_prev["krug"] == 24).any():
        raise SystemExit("--run krug25: нужен реестр кругов 1–24 со столбцами ret_k, tpy_k, mera_k, K_k")
    if len(d25):
        raise SystemExit(f"{R.REESTR}: круг 25 уже записан ({len(d25)} точек); реестр только дополняется")
    mk, rate = C7.market7()
    bundle = R9.Bundle(mk)
    df25, stats = R25.run_krug25(bundle, rate, d_prev)
    R9.append_reestr9(df25)
    R25.VOL25.write_text(json.dumps(stats, ensure_ascii=False, indent=1, sort_keys=True), encoding="utf-8")
    df = R.read_reestr_all()
    save_series25(bundle, df)
    DOC25.DOC25.write_text(DOC25.build(df), encoding="utf-8")
    named, dropped, _, none = DOC25.select25(df, V.opened_pairs(25))
    print(f"посчитано {len(df25)} строк круга 25; допущено {int(df25['admitted'].sum())}; названо: {named}; отпали: {[(a, c) for a, c, *_ in dropped]}; без кандидата: {none}")


def ensure_series(bundle, df):
    """Функция: досчитать и сохранить ряд точки (реестр — `cel/<имя>/`), если его нет."""
    pts, names = G25.all_by_name25(), DOC25.own_names(df)

    def ensure(n):
        p = DOC25.series_path(n, names)
        if not p.exists():
            wc, wn = R13.wides13(bundle, pts[n])
            R.save_series(p, wc, wn)
    return ensure


def save_series25(bundle, df):
    """Ряды узлов семейств, кандидатов, отпавших и основ без дивидендов кандидатов (существующие не пересчитываются); S4u, S4ux, S4h — уже сохранены (`cel/<имя>/` или `cel/otkr_razrabotka/<имя>/`)."""
    ensure = ensure_series(bundle, df)
    named, dropped, _, _ = DOC25.select25(df, V.opened_pairs(25), ensure=ensure)
    by = df.set_index("name", drop=False)
    for n in [x for f in G25.FAMILY_RU25 for x in G25.family_nodes(f)]:
        ensure(n)
    for n in list(named.values()) + [a for a, *_ in dropped]:
        ensure(n)
        ensure(by.loc[n, "base"])


def check_reestr25(d_prev, d25):
    """Круг 25: имена и порядок — как в сетке, номера подряд, K и K_t по соседям решётки, мера, mera_t, допуск, семейство, база, веса, dd_port, круг 25, стратегия."""
    pts = G25.krug25()
    if list(d25["name"]) != [p.name for p in pts] or list(d25["num"]) != list(range(len(d_prev) + 1, len(d_prev) + len(d25) + 1)):
        return ["реестр круга 25: имена или номера не равны сетке круга 25"]
    bad = []
    for col, key in (("K", "mera"), ("K_t", "mera_t")):
        m = {**dict(zip(d_prev["name"], d_prev[key])), **dict(zip(d25["name"], d25[key]))}
        k = {n: sum([m[n]] + [m[x] for x in G25.neighbours_names(n)]) / (1 + len(G25.neighbours_names(n))) for n in d25["name"]}
        if max(abs(d25[col] - d25["name"].map(k))) > TOL:
            bad.append(f"реестр круга 25: {col} не совпадает с пересчётом по соседям")
    if max(abs(d25["mera"] - d25[["lag_sharpe", "lag_ret", "lag_dd", "lag_wr"]].max(axis=1))) > TOL:
        bad.append("реестр круга 25: мера не равна наибольшему из четырёх отставаний")
    if max(abs(d25["mera_t"] - d25[["lag_sharpe", "lag_ret", "lag_dd", "lag_wr_t"]].max(axis=1))) > TOL:
        bad.append("реестр круга 25: mera_t не равна наибольшему из четырёх отставаний с lag_wr_t")
    if max(abs(d25["lag_wr_t"] - d25.apply(lambda r: W.lag_wr_t(r["strat"], r["wr_t"]), axis=1))) > TOL:
        bad.append("реестр круга 25: lag_wr_t не совпадает с пересчётом по wr_t")
    if list(d25["admitted"]) != [M.admitted(r.sharpe, r.sharpe_h1, r.sharpe_h2, r.sharpe_next) for r in d25.itertuples()]:
        bad.append("реестр круга 25: допуск не совпадает с пересчётом")
    if [list(d25[c]) for c in ("fam", "base", "wts", "strat")] != [[getattr(p, c) for p in pts] for c in ("fam", "base", "wts", "strat")]:
        bad.append("реестр круга 25: семейство, база, веса или стратегия не совпадают с сеткой")
    if d25["dd_port"].isna().any() or (d25["krug"] != 25).any():
        bad.append("реестр круга 25: dd_port не задан или круг не 25")
    return bad + check_stats25(pts)


def check_stats25(pts):
    """`cel/vol_krug25.json`: у каждой точки есть статистика (веса, волатильность, заходы в отбор, `maxn`, оборот `turn` в [0; 1]); сумма весов не больше 1 (плеча нет), вес одной бумаги не больше 50 %,
    у точек с `Nu` — не больше 1/3, число бумаг на местах одновременно не больше трёх."""
    st = DOC25.load_json(R25.VOL25)
    bad = [f"cel/vol_krug25.json: нет статистики у {p.name}" for p in pts if p.name not in st or "sel_runs" not in st[p.name] or "maxn" not in st[p.name]]
    bad += [f"cel/vol_krug25.json: {p.name}: одновременно {st[p.name]['maxn']} бумаг при {p.o('top')} местах" for p in pts if p.name in st and st[p.name].get("maxn", 0) > p.o("top")]
    bad += [f"cel/vol_krug25.json: {p.name}: нет оборота отбора в [0; 1]" for p in pts if p.name in st and not 0 <= st[p.name].get("turn", -1) <= 1]
    bad += [f"cel/vol_krug25.json: {p.name}: вес бумаги {st[p.name]['wmax']:.4f} > 1/3 при весах Nu" for p in pts if p.name in st and p.wm == "Nu" and st[p.name]["wmax"] > 1 / p.o("top") + TOL]
    return bad + [f"cel/vol_krug25.json: {n}: сумма весов {v['wsum']:.4f} > 1 или вес бумаги {v['wmax']:.4f} > 50 %" for n, v in st.items() if v["wsum"] > 1 + TOL or v["wmax"] > CAP]


def check_doc25(df):
    if not DOC25.DOC25.exists():
        return ["CEL_KRUG25.md нет"]
    return [] if DOC25.DOC25.read_text(encoding="utf-8") == DOC25.build(df) else ["CEL_KRUG25.md не совпадает с пересборкой из реестра"]


def doc25_all():
    """`--doc`: документ круга 25 из полного реестра (None — круг 25 не посчитан); недостающие ряды досчитываются."""
    df = R.read_reestr_all()
    if not (df["krug"] == 25).any():
        return None
    try:
        text = DOC25.build(df)
    except FileNotFoundError:
        mk, _ = C7.market7()
        save_series25(R9.Bundle(mk), df)
        text = DOC25.build(df)
    DOC25.DOC25.write_text(text, encoding="utf-8")
    return "CEL_KRUG25.md пересобран"


def check25(df_all=None):
    """Все проверки круга 25 для `--check` (реестр и документ); нет строк круга 25 — пусто."""
    df_all = R.read_reestr_all() if df_all is None else df_all
    d_prev, d25 = R25.split25(df_all)
    if not len(d25):
        return []
    bad = check_reestr25(d_prev, d25)
    return bad + (check_doc25(df_all) if not bad else [])


def check_late():
    """Проверки кругов 9–25 (реестр, документ) для `--check`."""
    return C24.check_late() + check25()


def doc_late():
    """Пересборка документов кругов 9–25 для `--doc`: сообщения о том, что пересобрано."""
    return C24.doc_late() + [m for m in (doc25_all(),) if m]
