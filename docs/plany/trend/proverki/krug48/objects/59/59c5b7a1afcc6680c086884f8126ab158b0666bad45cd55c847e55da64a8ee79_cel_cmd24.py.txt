"""Т-009, Л56: команды круга 24 для `cel.py` — `--run krug24` (семейства TA…TC на разработке ≤ 30.12.2021, дозапись в реестр (прежние строки не меняются), ряды узлов, кандидатов, отпавших и основ,
`cel/vol_krug24.json`, CEL_KRUG24.md), пересборка документа (`--doc`), проверка реестра круга 24 (`--check`). Ворота не открываются; бары, индекс, ставка и дивиденды позже 30.12.2021 не читаются.
Здесь же сводные вызовы кругов 9–24 для `cel.py` (`check_late`, `doc_late`)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_cmd7 as C7  # noqa: E402
import cel_cmd23 as C23  # noqa: E402
import cel_doc24 as DOC24  # noqa: E402
import cel_grid24 as G24  # noqa: E402
import cel_metr as M  # noqa: E402
import cel_run as R  # noqa: E402
import cel_run9 as R9  # noqa: E402
import cel_run13 as R13  # noqa: E402
import cel_run24 as R24  # noqa: E402
import cel_vorota as V  # noqa: E402
import cel_wrt as W  # noqa: E402

TOL = 1e-9
CAP = 0.5 + TOL                                                                   # вес одной бумаги не больше 50 % капитала (у точек круга 24 — 1/3, 1/4, 1/5)


def cmd_run24():
    df0 = R.read_reestr_all() if R.REESTR.exists() else None
    d_prev, d24 = R24.split24(df0) if df0 is not None else (None, None)
    if d_prev is None or "ret_k" not in df0 or not (d_prev["krug"] == 23).any():
        raise SystemExit("--run krug24: нужен реестр кругов 1–23 со столбцами ret_k, tpy_k, mera_k, K_k")
    if len(d24):
        raise SystemExit(f"{R.REESTR}: круг 24 уже записан ({len(d24)} точек); реестр только дополняется")
    mk, rate = C7.market7()
    bundle = R9.Bundle(mk)
    df24, stats = R24.run_krug24(bundle, rate, d_prev)
    R9.append_reestr9(df24)
    R24.VOL24.write_text(json.dumps(stats, ensure_ascii=False, indent=1, sort_keys=True), encoding="utf-8")
    df = R.read_reestr_all()
    save_series24(bundle, df)
    DOC24.DOC24.write_text(DOC24.build(df), encoding="utf-8")
    named, dropped, _, none = DOC24.select24(df, V.opened_pairs(24))
    print(f"посчитано {len(df24)} строк круга 24; допущено {int(df24['admitted'].sum())}; названо: {named}; отпали: {[(a, c) for a, c, *_ in dropped]}; без кандидата: {none}")


def ensure_series(bundle, df):
    """Функция: досчитать и сохранить ряд точки (реестр — `cel/<имя>/`), если его нет."""
    pts, names = G24.all_by_name24(), DOC24.own_names(df)

    def ensure(n):
        p = DOC24.series_path(n, names)
        if not p.exists():
            wc, wn = R13.wides13(bundle, pts[n])
            R.save_series(p, wc, wn)
    return ensure


def save_series24(bundle, df):
    """Ряды узлов семейств, кандидатов, отпавших, двух основ и основ без дивидендов кандидатов и основ (существующие не пересчитываются)."""
    ensure = ensure_series(bundle, df)
    named, dropped, _, _ = DOC24.select24(df, V.opened_pairs(24), ensure=ensure)
    by = df.set_index("name", drop=False)
    for n in [x for f in G24.FAMILY_RU24 for x in G24.family_nodes(f)]:
        ensure(n)
    for n in list(named.values()) + [a for a, *_ in dropped] + list(G24.BASES24):
        ensure(n)
        ensure(by.loc[n, "base"])


def check_reestr24(d_prev, d24):
    """Круг 24: имена и порядок — как в сетке, номера подряд, K и K_t по соседям решётки, мера, mera_t, допуск, семейство, база, веса, dd_port, круг 24, стратегия."""
    pts = G24.krug24()
    if list(d24["name"]) != [p.name for p in pts] or list(d24["num"]) != list(range(len(d_prev) + 1, len(d_prev) + len(d24) + 1)):
        return ["реестр круга 24: имена или номера не равны сетке круга 24"]
    bad = []
    for col, key in (("K", "mera"), ("K_t", "mera_t")):
        m = {**dict(zip(d_prev["name"], d_prev[key])), **dict(zip(d24["name"], d24[key]))}
        k = {n: sum([m[n]] + [m[x] for x in G24.neighbours_names(n)]) / (1 + len(G24.neighbours_names(n))) for n in d24["name"]}
        if max(abs(d24[col] - d24["name"].map(k))) > TOL:
            bad.append(f"реестр круга 24: {col} не совпадает с пересчётом по соседям")
    if max(abs(d24["mera"] - d24[["lag_sharpe", "lag_ret", "lag_dd", "lag_wr"]].max(axis=1))) > TOL:
        bad.append("реестр круга 24: мера не равна наибольшему из четырёх отставаний")
    if max(abs(d24["mera_t"] - d24[["lag_sharpe", "lag_ret", "lag_dd", "lag_wr_t"]].max(axis=1))) > TOL:
        bad.append("реестр круга 24: mera_t не равна наибольшему из четырёх отставаний с lag_wr_t")
    if max(abs(d24["lag_wr_t"] - d24.apply(lambda r: W.lag_wr_t(r["strat"], r["wr_t"]), axis=1))) > TOL:
        bad.append("реестр круга 24: lag_wr_t не совпадает с пересчётом по wr_t")
    if list(d24["admitted"]) != [M.admitted(r.sharpe, r.sharpe_h1, r.sharpe_h2, r.sharpe_next) for r in d24.itertuples()]:
        bad.append("реестр круга 24: допуск не совпадает с пересчётом")
    if [list(d24[c]) for c in ("fam", "base", "wts", "strat")] != [[getattr(p, c) for p in pts] for c in ("fam", "base", "wts", "strat")]:
        bad.append("реестр круга 24: семейство, база, веса или стратегия не совпадают с сеткой")
    if d24["dd_port"].isna().any() or (d24["krug"] != 24).any():
        bad.append("реестр круга 24: dd_port не задан или круг не 24")
    return bad + check_stats24(pts)


def check_stats24(pts):
    """`cel/vol_krug24.json`: у каждой точки есть статистика (веса, волатильность, заходы в отбор, `maxn`, оборот `turn` в [0; 1], `chg` в [0; 1]); сумма весов не больше 1 (плеча нет), вес одной бумаги не
    больше 50 %, число бумаг на местах одновременно не больше числа мест; у точек без `sx1` доля `chg` равна нулю."""
    st = DOC24.load_json(R24.VOL24)
    bad = [f"cel/vol_krug24.json: нет статистики у {p.name}" for p in pts if p.name not in st or "sel_runs" not in st[p.name] or "maxn" not in st[p.name]]
    bad += [f"cel/vol_krug24.json: {p.name}: одновременно {st[p.name]['maxn']} бумаг при {p.o('top')} местах" for p in pts if p.name in st and st[p.name].get("maxn", 0) > p.o("top")]
    bad += [f"cel/vol_krug24.json: {p.name}: нет оборота отбора в [0; 1]" for p in pts if p.name in st and not 0 <= st[p.name].get("turn", -1) <= 1]
    bad += [f"cel/vol_krug24.json: {p.name}: доля смен состава chg не в [0; 1] или не нуль без sx1" for p in pts if p.name in st and not (0 <= st[p.name].get("chg", -1) <= 1 and (p.sx or st[p.name]["chg"] == 0))]
    return bad + [f"cel/vol_krug24.json: {n}: сумма весов {v['wsum']:.4f} > 1 или вес бумаги {v['wmax']:.4f} > 50 %" for n, v in st.items() if v["wsum"] > 1 + TOL or v["wmax"] > CAP]


def check_doc24(df):
    if not DOC24.DOC24.exists():
        return ["CEL_KRUG24.md нет"]
    return [] if DOC24.DOC24.read_text(encoding="utf-8") == DOC24.build(df) else ["CEL_KRUG24.md не совпадает с пересборкой из реестра"]


def doc24_all():
    """`--doc`: документ круга 24 из полного реестра (None — круг 24 не посчитан); недостающие ряды досчитываются."""
    df = R.read_reestr_all()
    if not (df["krug"] == 24).any():
        return None
    try:
        text = DOC24.build(df)
    except FileNotFoundError:
        mk, _ = C7.market7()
        save_series24(R9.Bundle(mk), df)
        text = DOC24.build(df)
    DOC24.DOC24.write_text(text, encoding="utf-8")
    return "CEL_KRUG24.md пересобран"


def check24(df_all=None):
    """Все проверки круга 24 для `--check` (реестр и документ); нет строк круга 24 — пусто."""
    df_all = R.read_reestr_all() if df_all is None else df_all
    d_prev, d24 = R24.split24(df_all)
    if not len(d24):
        return []
    bad = check_reestr24(d_prev, d24)
    return bad + (check_doc24(df_all) if not bad else [])


def check_late():
    """Проверки кругов 9–24 (реестр, документ) для `--check`."""
    return C23.check_late() + check24()


def doc_late():
    """Пересборка документов кругов 9–24 для `--doc`: сообщения о том, что пересобрано."""
    return C23.doc_late() + [m for m in (doc24_all(),) if m]
