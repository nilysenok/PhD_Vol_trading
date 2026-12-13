"""Т-009, Л54: команды круга 23 для `cel.py` — `--run krug23` (семейства SA…SC на разработке ≤ 30.12.2021, дозапись в реестр (прежние строки не меняются), ряды узлов, кандидатов, отпавших и основ,
`cel/vol_krug23.json`, CEL_KRUG23.md), пересборка документа (`--doc`), проверка реестра круга 23 (`--check`). Ворота не открываются; бары, индекс, ставка и дивиденды позже 30.12.2021 не читаются.
Здесь же сводные вызовы кругов 9–23 для `cel.py` (`check_late`, `doc_late`)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_cmd7 as C7  # noqa: E402
import cel_cmd22 as C22  # noqa: E402
import cel_doc23 as DOC23  # noqa: E402
import cel_grid23 as G23  # noqa: E402
import cel_metr as M  # noqa: E402
import cel_run as R  # noqa: E402
import cel_run9 as R9  # noqa: E402
import cel_run13 as R13  # noqa: E402
import cel_run23 as R23  # noqa: E402
import cel_vorota as V  # noqa: E402
import cel_wrt as W  # noqa: E402

TOL = 1e-9
CAP = 0.5 + TOL                                                                   # вес одной бумаги не больше 50 % капитала (у всех точек круга 23 — 1/3)


def cmd_run23():
    df0 = R.read_reestr_all() if R.REESTR.exists() else None
    d_prev, d23 = R23.split23(df0) if df0 is not None else (None, None)
    if d_prev is None or "ret_k" not in df0 or not (d_prev["krug"] == 22).any():
        raise SystemExit("--run krug23: нужен реестр кругов 1–22 со столбцами ret_k, tpy_k, mera_k, K_k")
    if len(d23):
        raise SystemExit(f"{R.REESTR}: круг 23 уже записан ({len(d23)} точек); реестр только дополняется")
    mk, rate = C7.market7()
    bundle = R9.Bundle(mk)
    df23, stats = R23.run_krug23(bundle, rate, d_prev)
    R9.append_reestr9(df23)
    R23.VOL23.write_text(json.dumps(stats, ensure_ascii=False, indent=1, sort_keys=True), encoding="utf-8")
    df = R.read_reestr_all()
    save_series23(bundle, df)
    DOC23.DOC23.write_text(DOC23.build(df), encoding="utf-8")
    named, dropped, _, none = DOC23.select23(df, V.opened_pairs(23))
    print(f"посчитано {len(df23)} строк круга 23; допущено {int(df23['admitted'].sum())}; названо: {named}; отпали: {[(a, c) for a, c, *_ in dropped]}; без кандидата: {none}")


def ensure_series(bundle, df):
    """Функция: досчитать и сохранить ряд точки (реестр — `cel/<имя>/`), если его нет."""
    pts, names = G23.all_by_name23(), DOC23.own_names(df)

    def ensure(n):
        p = DOC23.series_path(n, names)
        if not p.exists():
            wc, wn = R13.wides13(bundle, pts[n])
            R.save_series(p, wc, wn)
    return ensure


def save_series23(bundle, df):
    """Ряды узлов семейств, кандидатов, отпавших, двух основ и основ без дивидендов кандидатов и основ (существующие не пересчитываются)."""
    ensure = ensure_series(bundle, df)
    named, dropped, _, _ = DOC23.select23(df, V.opened_pairs(23), ensure=ensure)
    by = df.set_index("name", drop=False)
    for n in [x for f in G23.FAMILY_RU23 for x in G23.family_nodes(f)]:
        ensure(n)
    for n in list(named.values()) + [a for a, *_ in dropped] + list(G23.BASES23):
        ensure(n)
        ensure(by.loc[n, "base"])


def check_reestr23(d_prev, d23):
    """Круг 23: имена и порядок — как в сетке, номера подряд, K и K_t по соседям решётки, мера, mera_t, допуск, семейство, база, веса, dd_port, круг 23, стратегия, статистика весов (плеча нет)."""
    pts = G23.krug23()
    if list(d23["name"]) != [p.name for p in pts] or list(d23["num"]) != list(range(len(d_prev) + 1, len(d_prev) + len(d23) + 1)):
        return ["реестр круга 23: имена или номера не равны сетке круга 23"]
    bad = []
    for col, key in (("K", "mera"), ("K_t", "mera_t")):
        m = {**dict(zip(d_prev["name"], d_prev[key])), **dict(zip(d23["name"], d23[key]))}
        k = {n: sum([m[n]] + [m[x] for x in G23.neighbours_names(n)]) / (1 + len(G23.neighbours_names(n))) for n in d23["name"]}
        if max(abs(d23[col] - d23["name"].map(k))) > TOL:
            bad.append(f"реестр круга 23: {col} не совпадает с пересчётом по соседям")
    if max(abs(d23["mera"] - d23[["lag_sharpe", "lag_ret", "lag_dd", "lag_wr"]].max(axis=1))) > TOL:
        bad.append("реестр круга 23: мера не равна наибольшему из четырёх отставаний")
    if max(abs(d23["mera_t"] - d23[["lag_sharpe", "lag_ret", "lag_dd", "lag_wr_t"]].max(axis=1))) > TOL:
        bad.append("реестр круга 23: mera_t не равна наибольшему из четырёх отставаний с lag_wr_t")
    if max(abs(d23["lag_wr_t"] - d23.apply(lambda r: W.lag_wr_t(r["strat"], r["wr_t"]), axis=1))) > TOL:
        bad.append("реестр круга 23: lag_wr_t не совпадает с пересчётом по wr_t")
    if list(d23["admitted"]) != [M.admitted(r.sharpe, r.sharpe_h1, r.sharpe_h2, r.sharpe_next) for r in d23.itertuples()]:
        bad.append("реестр круга 23: допуск не совпадает с пересчётом")
    if [list(d23[c]) for c in ("fam", "base", "wts", "strat")] != [[getattr(p, c) for p in pts] for c in ("fam", "base", "wts", "strat")]:
        bad.append("реестр круга 23: семейство, база, веса или стратегия не совпадают с сеткой")
    if d23["dd_port"].isna().any() or (d23["krug"] != 23).any():
        bad.append("реестр круга 23: dd_port не задан или круг не 23")
    return bad + check_stats23(pts)


def check_stats23(pts):
    """`cel/vol_krug23.json`: у каждой точки есть статистика (веса, волатильность, заходы в отбор, `maxn`, оборот `turn` в [0; 1]); сумма весов не больше 1 (плеча нет), вес одной бумаги не больше 50 %, число бумаг
    на местах одновременно не больше числа мест; у точек spW — среднее число допущенных бумаг `adm_n` в [0; 17]."""
    st = DOC23.load_json(R23.VOL23)
    bad = [f"cel/vol_krug23.json: нет статистики у {p.name}" for p in pts if p.name not in st or "sel_runs" not in st[p.name] or "maxn" not in st[p.name]]
    bad += [f"cel/vol_krug23.json: {p.name}: одновременно {st[p.name]['maxn']} бумаг при {p.o('top')} местах" for p in pts if p.name in st and st[p.name].get("maxn", 0) > p.o("top")]
    bad += [f"cel/vol_krug23.json: {p.name}: нет оборота отбора в [0; 1]" for p in pts if p.name in st and not 0 <= st[p.name].get("turn", -1) <= 1]
    bad += [f"cel/vol_krug23.json: {p.name}: нет числа допущенных бумаг" for p in pts if p.spw and p.name in st and not 0 <= st[p.name].get("adm_n", -1) <= 17]
    return bad + [f"cel/vol_krug23.json: {n}: сумма весов {v['wsum']:.4f} > 1 или вес бумаги {v['wmax']:.4f} > 50 %" for n, v in st.items() if v["wsum"] > 1 + TOL or v["wmax"] > CAP]


def check_doc23(df):
    if not DOC23.DOC23.exists():
        return ["CEL_KRUG23.md нет"]
    return [] if DOC23.DOC23.read_text(encoding="utf-8") == DOC23.build(df) else ["CEL_KRUG23.md не совпадает с пересборкой из реестра"]


def doc23_all():
    """`--doc`: документ круга 23 из полного реестра (None — круг 23 не посчитан); недостающие ряды досчитываются."""
    df = R.read_reestr_all()
    if not (df["krug"] == 23).any():
        return None
    try:
        text = DOC23.build(df)
    except FileNotFoundError:
        mk, _ = C7.market7()
        save_series23(R9.Bundle(mk), df)
        text = DOC23.build(df)
    DOC23.DOC23.write_text(text, encoding="utf-8")
    return "CEL_KRUG23.md пересобран"


def check23(df_all=None):
    """Все проверки круга 23 для `--check` (реестр и документ); нет строк круга 23 — пусто."""
    df_all = R.read_reestr_all() if df_all is None else df_all
    d_prev, d23 = R23.split23(df_all)
    if not len(d23):
        return []
    bad = check_reestr23(d_prev, d23)
    return bad + (check_doc23(df_all) if not bad else [])


def check_late():
    """Проверки кругов 9–23 (реестр, документ) для `--check`."""
    return C22.check_late() + check23()


def doc_late():
    """Пересборка документов кругов 9–23 для `--doc`: сообщения о том, что пересобрано."""
    return C22.doc_late() + [m for m in (doc23_all(),) if m]
