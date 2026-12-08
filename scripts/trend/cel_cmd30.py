"""Т-009, Л62: команды круга 30 для `cel.py` — `--run krug30` (семейства ZA…ZC, только S4, на разработке ≤ 30.12.2021, дозапись в реестр (прежние строки не меняются), ряды узлов, кандидатов, отпавших и основ,
`cel/vol_krug30.json`, CEL_KRUG30.md), пересборка документа (`--doc`), проверка реестра круга 30 (`--check`). Ворота не открываются; бары, индекс, ставка и дивиденды позже 30.12.2021 не читаются.
Здесь же сводные вызовы кругов 9–30 для `cel.py` (`check_late`, `doc_late`); проверки реестра — как у круга 29 (`cel_cmd29`)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_cmd7 as C7  # noqa: E402
import cel_cmd29 as C29  # noqa: E402
import cel_doc30 as DOC30  # noqa: E402
import cel_grid30 as G30  # noqa: E402
import cel_metr as M  # noqa: E402
import cel_run as R  # noqa: E402
import cel_run9 as R9  # noqa: E402
import cel_run13 as R13  # noqa: E402
import cel_run30 as R30  # noqa: E402
import cel_vorota as V  # noqa: E402
import cel_wrt as W  # noqa: E402

TOL, CAP = C29.TOL, C29.CAP                                                       # вес одной бумаги не больше 50 % капитала (у `wS50`; у `top1wNu` — 100 %: см. `CAP1`)
CAP1 = 1.0


def cmd_run30():
    df0 = R.read_reestr_all() if R.REESTR.exists() else None
    d_prev, d30 = R30.split30(df0) if df0 is not None else (None, None)
    if d_prev is None or "ret_k" not in df0 or not (d_prev["krug"] == 29).any():
        raise SystemExit("--run krug30: нужен реестр кругов 1–29 со столбцами ret_k, tpy_k, mera_k, K_k")
    if len(d30):
        raise SystemExit(f"{R.REESTR}: круг 30 уже записан ({len(d30)} точек); реестр только дополняется")
    mk, rate = C7.market7()
    bundle = R9.Bundle(mk)
    df30, stats = R30.run_krug30(bundle, rate, d_prev)
    R9.append_reestr9(df30)
    R30.VOL30.write_text(json.dumps(stats, ensure_ascii=False, indent=1, sort_keys=True), encoding="utf-8")
    df = R.read_reestr_all()
    save_series30(bundle, df)
    DOC30.DOC30.write_text(DOC30.build(df), encoding="utf-8")
    named, dropped, _, none = DOC30.select30(df, V.opened_pairs(30))
    print(f"посчитано {len(df30)} строк круга 30; допущено {int(df30['admitted'].sum())}; названо: {named}; отпали: {[(a, c) for a, c, *_ in dropped]}; без кандидата: {none}")


def ensure_series(bundle, df):
    """Функция: досчитать и сохранить ряд точки (реестр — `cel/<имя>/`), если его нет."""
    pts, names = G30.all_by_name30(), DOC30.own_names(df)

    def ensure(n):
        p = DOC30.series_path(n, names)
        if not p.exists():
            wc, wn = R13.wides13(bundle, pts[n])
            R.save_series(p, wc, wn)
    return ensure


def save_series30(bundle, df):
    """Ряды узлов семейств, кандидатов, отпавших и основ без дивидендов кандидатов (существующие не пересчитываются); S4w и ряды открытых точек — уже сохранены (`cel/<имя>/` или `cel/otkr_razrabotka/<имя>/`)."""
    ensure = ensure_series(bundle, df)
    named, dropped, _, _ = DOC30.select30(df, V.opened_pairs(30), ensure=ensure)
    by = df.set_index("name", drop=False)
    for n in [x for f in G30.FAMILY_RU30 for x in G30.family_nodes(f)]:
        ensure(n)
    for n in list(named.values()) + [a for a, *_ in dropped]:
        ensure(n)
        ensure(by.loc[n, "base"])


def check_reestr30(d_prev, d30):
    """Круг 30: имена и порядок — как в сетке, номера подряд, K и K_t по соседям решётки, мера, mera_t, допуск, семейство, база, веса, dd_port, круг 30, стратегия."""
    pts = G30.krug30()
    if list(d30["name"]) != [p.name for p in pts] or list(d30["num"]) != list(range(len(d_prev) + 1, len(d_prev) + len(d30) + 1)):
        return ["реестр круга 30: имена или номера не равны сетке круга 30"]
    bad = []
    for col, key in (("K", "mera"), ("K_t", "mera_t")):
        m = {**dict(zip(d_prev["name"], d_prev[key])), **dict(zip(d30["name"], d30[key]))}
        k = {n: sum([m[n]] + [m[x] for x in G30.neighbours_names(n)]) / (1 + len(G30.neighbours_names(n))) for n in d30["name"]}
        if max(abs(d30[col] - d30["name"].map(k))) > TOL:
            bad.append(f"реестр круга 30: {col} не совпадает с пересчётом по соседям")
    if max(abs(d30["mera"] - d30[["lag_sharpe", "lag_ret", "lag_dd", "lag_wr"]].max(axis=1))) > TOL:
        bad.append("реестр круга 30: мера не равна наибольшему из четырёх отставаний")
    if max(abs(d30["mera_t"] - d30[["lag_sharpe", "lag_ret", "lag_dd", "lag_wr_t"]].max(axis=1))) > TOL:
        bad.append("реестр круга 30: mera_t не равна наибольшему из четырёх отставаний с lag_wr_t")
    if max(abs(d30["lag_wr_t"] - d30.apply(lambda r: W.lag_wr_t(r["strat"], r["wr_t"]), axis=1))) > TOL:
        bad.append("реестр круга 30: lag_wr_t не совпадает с пересчётом по wr_t")
    if list(d30["admitted"]) != [M.admitted(r.sharpe, r.sharpe_h1, r.sharpe_h2, r.sharpe_next) for r in d30.itertuples()]:
        bad.append("реестр круга 30: допуск не совпадает с пересчётом")
    if [list(d30[c]) for c in ("fam", "base", "wts", "strat")] != [[getattr(p, c) for p in pts] for c in ("fam", "base", "wts", "strat")]:
        bad.append("реестр круга 30: семейство, база, веса или стратегия не совпадают с сеткой")
    if d30["dd_port"].isna().any() or (d30["krug"] != 30).any():
        bad.append("реестр круга 30: dd_port не задан или круг не 30")
    return bad + check_stats30(pts)


def cap_of(p):
    """Наибольший вес одной бумаги точки: 50 % у `wS50`, при `top1wNu` — весь капитал (вес 1)."""
    return CAP1 if p.wm == "Nu" and p.o("top") == 1 else CAP


def check_stats30(pts):
    """`cel/vol_krug30.json`: у каждой точки есть статистика (веса, волатильность, заходы в отбор, `maxn`, оборот `turn`, `compose` и доля пустых мест `empty` в [0; 1]); сумма весов не больше 1 (плеча нет),
    вес одной бумаги не больше `cap_of` (50 %; у одного места с `wNu` — 100 %), число бумаг на местах одновременно не больше числа мест точки."""
    st = DOC30.load_json(R30.VOL30)
    bad = [f"cel/vol_krug30.json: нет статистики у {p.name}" for p in pts if p.name not in st or "sel_runs" not in st[p.name] or "maxn" not in st[p.name]]
    bad += [f"cel/vol_krug30.json: {p.name}: одновременно {st[p.name]['maxn']} бумаг при {p.o('top')} местах" for p in pts if p.name in st and st[p.name].get("maxn", 0) > p.o("top")]
    bad += [f"cel/vol_krug30.json: {p.name}: нет оборота отбора, состава мест или пустых мест в [0; 1]" for p in pts
            if p.name in st and not all(0 <= st[p.name].get(k, -1) <= 1 for k in ("turn", "compose", "empty"))]
    caps = {p.name: cap_of(p) for p in pts}
    return bad + [f"cel/vol_krug30.json: {n}: сумма весов {v['wsum']:.4f} > 1 или вес бумаги {v['wmax']:.4f} > {caps.get(n, CAP):.2f}" for n, v in st.items() if v["wsum"] > 1 + TOL or v["wmax"] > caps.get(n, CAP) + TOL]


def check_doc30(df):
    if not DOC30.DOC30.exists():
        return ["CEL_KRUG30.md нет"]
    return [] if DOC30.DOC30.read_text(encoding="utf-8") == DOC30.build(df) else ["CEL_KRUG30.md не совпадает с пересборкой из реестра"]


def doc30_all():
    """`--doc`: документ круга 30 из полного реестра (None — круг 30 не посчитан); недостающие ряды досчитываются."""
    df = R.read_reestr_all()
    if not (df["krug"] == 30).any():
        return None
    try:
        text = DOC30.build(df)
    except FileNotFoundError:
        mk, _ = C7.market7()
        save_series30(R9.Bundle(mk), df)
        text = DOC30.build(df)
    DOC30.DOC30.write_text(text, encoding="utf-8")
    return "CEL_KRUG30.md пересобран"


def check30(df_all=None):
    """Все проверки круга 30 для `--check` (реестр и документ); нет строк круга 30 — пусто."""
    df_all = R.read_reestr_all() if df_all is None else df_all
    d_prev, d30 = R30.split30(df_all)
    if not len(d30):
        return []
    bad = check_reestr30(d_prev, d30)
    return bad + (check_doc30(df_all) if not bad else [])


def check_late():
    """Проверки кругов 9–30 (реестр, документ) для `--check`."""
    return C29.check_late() + check30()


def doc_late():
    """Пересборка документов кругов 9–30 для `--doc`: сообщения о том, что пересобрано."""
    return C29.doc_late() + [m for m in (doc30_all(),) if m]
