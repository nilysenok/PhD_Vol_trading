"""Т-009, Л52: команды круга 21 для `cel.py` — `--run krug21` (семейства QA…QD на разработке ≤ 30.12.2021, дозапись в реестр (прежние строки не меняются), ряды узлов, кандидатов, отпавших и основ,
`cel/vol_krug21.json`, CEL_KRUG21.md), пересборка документа (`--doc`), проверка реестра круга 21 (`--check`). Ворота не открываются; бары, индекс, ставка и дивиденды позже 30.12.2021 не читаются.
Здесь же сводные вызовы кругов 9–21 для `cel.py` (`check_late`, `doc_late`)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_cmd7 as C7  # noqa: E402
import cel_cmd20 as C20  # noqa: E402
import cel_doc21 as DOC21  # noqa: E402
import cel_grid21 as G21  # noqa: E402
import cel_metr as M  # noqa: E402
import cel_run as R  # noqa: E402
import cel_run9 as R9  # noqa: E402
import cel_run13 as R13  # noqa: E402
import cel_run21 as R21  # noqa: E402
import cel_vorota as V  # noqa: E402
import cel_wrt as W  # noqa: E402

TOL = 1e-9
CAP = 0.5 + TOL                                                                   # вес одной бумаги не больше 50 % капитала (у всех точек круга 21 — 1/3)


def cmd_run21():
    df0 = R.read_reestr_all() if R.REESTR.exists() else None
    d_prev, d21 = R21.split21(df0) if df0 is not None else (None, None)
    if d_prev is None or "ret_k" not in df0 or not (d_prev["krug"] == 20).any():
        raise SystemExit("--run krug21: нужен реестр кругов 1–20 со столбцами ret_k, tpy_k, mera_k, K_k")
    if len(d21):
        raise SystemExit(f"{R.REESTR}: круг 21 уже записан ({len(d21)} точек); реестр только дополняется")
    mk, rate = C7.market7()
    bundle = R9.Bundle(mk)
    df21, stats = R21.run_krug21(bundle, rate, d_prev)
    R9.append_reestr9(df21)
    R21.VOL21.write_text(json.dumps(stats, ensure_ascii=False, indent=1, sort_keys=True), encoding="utf-8")
    df = R.read_reestr_all()
    save_series21(bundle, df)
    DOC21.DOC21.write_text(DOC21.build(df), encoding="utf-8")
    named, dropped, _, none = DOC21.select21(df, V.opened_pairs(21))
    print(f"посчитано {len(df21)} строк круга 21; допущено {int(df21['admitted'].sum())}; названо: {named}; отпали: {[(a, c) for a, c, *_ in dropped]}; без кандидата: {none}")


def ensure_series(bundle, df):
    """Функция: досчитать и сохранить ряд точки (реестр — `cel/<имя>/`), если его нет."""
    pts, names = G21.all_by_name21(), DOC21.own_names(df)

    def ensure(n):
        p = DOC21.series_path(n, names)
        if not p.exists():
            wc, wn = R13.wides13(bundle, pts[n])
            R.save_series(p, wc, wn)
    return ensure


def save_series21(bundle, df):
    """Ряды узлов семейств, кандидатов, отпавших, двух основ и основ без дивидендов кандидатов и основ (существующие не пересчитываются)."""
    ensure = ensure_series(bundle, df)
    named, dropped, _, _ = DOC21.select21(df, V.opened_pairs(21), ensure=ensure)
    by = df.set_index("name", drop=False)
    for n in [x for f in G21.FAMILY_RU21 for x in G21.family_nodes(f)]:
        ensure(n)
    for n in list(named.values()) + [a for a, *_ in dropped] + list(G21.BASES21):
        ensure(n)
        ensure(by.loc[n, "base"])


def check_reestr21(d_prev, d21):
    """Круг 21: имена и порядок — как в сетке, номера подряд, K и K_t по соседям решётки, мера, mera_t, допуск, семейство, база, веса, dd_port, круг 21, стратегия, статистика весов (плеча нет)."""
    pts = G21.krug21()
    if list(d21["name"]) != [p.name for p in pts] or list(d21["num"]) != list(range(len(d_prev) + 1, len(d_prev) + len(d21) + 1)):
        return ["реестр круга 21: имена или номера не равны сетке круга 21"]
    bad = []
    for col, key in (("K", "mera"), ("K_t", "mera_t")):
        m = {**dict(zip(d_prev["name"], d_prev[key])), **dict(zip(d21["name"], d21[key]))}
        k = {n: sum([m[n]] + [m[x] for x in G21.neighbours_names(n)]) / (1 + len(G21.neighbours_names(n))) for n in d21["name"]}
        if max(abs(d21[col] - d21["name"].map(k))) > TOL:
            bad.append(f"реестр круга 21: {col} не совпадает с пересчётом по соседям")
    if max(abs(d21["mera"] - d21[["lag_sharpe", "lag_ret", "lag_dd", "lag_wr"]].max(axis=1))) > TOL:
        bad.append("реестр круга 21: мера не равна наибольшему из четырёх отставаний")
    if max(abs(d21["mera_t"] - d21[["lag_sharpe", "lag_ret", "lag_dd", "lag_wr_t"]].max(axis=1))) > TOL:
        bad.append("реестр круга 21: mera_t не равна наибольшему из четырёх отставаний с lag_wr_t")
    if max(abs(d21["lag_wr_t"] - d21.apply(lambda r: W.lag_wr_t(r["strat"], r["wr_t"]), axis=1))) > TOL:
        bad.append("реестр круга 21: lag_wr_t не совпадает с пересчётом по wr_t")
    if list(d21["admitted"]) != [M.admitted(r.sharpe, r.sharpe_h1, r.sharpe_h2, r.sharpe_next) for r in d21.itertuples()]:
        bad.append("реестр круга 21: допуск не совпадает с пересчётом")
    if [list(d21[c]) for c in ("fam", "base", "wts", "strat")] != [[getattr(p, c) for p in pts] for c in ("fam", "base", "wts", "strat")]:
        bad.append("реестр круга 21: семейство, база, веса или стратегия не совпадают с сеткой")
    if d21["dd_port"].isna().any() or (d21["krug"] != 21).any():
        bad.append("реестр круга 21: dd_port не задан или круг не 21")
    return bad + check_stats21(pts)


def check_stats21(pts):
    """`cel/vol_krug21.json`: у каждой точки есть статистика (веса, волатильность, заходы в отбор, `maxn`); сумма весов не больше 1 (плеча нет), вес одной бумаги не больше 50 %, число бумаг на местах одновременно
    не больше числа мест; у точек с `bf` и `kr` — доля сессий с ограничением в [0; 1]."""
    st = DOC21.load_json(R21.VOL21)
    bad = [f"cel/vol_krug21.json: нет статистики у {p.name}" for p in pts if p.name not in st or "sel_runs" not in st[p.name] or "maxn" not in st[p.name]]
    bad += [f"cel/vol_krug21.json: {p.name}: одновременно {st[p.name]['maxn']} бумаг при {p.o('top')} местах" for p in pts if p.name in st and st[p.name].get("maxn", 0) > p.o("top")]
    bad += [f"cel/vol_krug21.json: {p.name}: нет доли сессий с ограничением" for p in pts if (p.bf or p.kr) and p.name in st and not 0 <= st[p.name].get("lim", -1) <= 1]
    return bad + [f"cel/vol_krug21.json: {n}: сумма весов {v['wsum']:.4f} > 1 или вес бумаги {v['wmax']:.4f} > 50 %" for n, v in st.items() if v["wsum"] > 1 + TOL or v["wmax"] > CAP]


def check_doc21(df):
    if not DOC21.DOC21.exists():
        return ["CEL_KRUG21.md нет"]
    return [] if DOC21.DOC21.read_text(encoding="utf-8") == DOC21.build(df) else ["CEL_KRUG21.md не совпадает с пересборкой из реестра"]


def doc21_all():
    """`--doc`: документ круга 21 из полного реестра (None — круг 21 не посчитан); недостающие ряды досчитываются."""
    df = R.read_reestr_all()
    if not (df["krug"] == 21).any():
        return None
    try:
        text = DOC21.build(df)
    except FileNotFoundError:
        mk, _ = C7.market7()
        save_series21(R9.Bundle(mk), df)
        text = DOC21.build(df)
    DOC21.DOC21.write_text(text, encoding="utf-8")
    return "CEL_KRUG21.md пересобран"


def check21(df_all=None):
    """Все проверки круга 21 для `--check` (реестр и документ); нет строк круга 21 — пусто."""
    df_all = R.read_reestr_all() if df_all is None else df_all
    d_prev, d21 = R21.split21(df_all)
    if not len(d21):
        return []
    bad = check_reestr21(d_prev, d21)
    return bad + (check_doc21(df_all) if not bad else [])


def check_late():
    """Проверки кругов 9–21 (реестр, документ) для `--check`."""
    return C20.check_late() + check21()


def doc_late():
    """Пересборка документов кругов 9–21 для `--doc`: сообщения о том, что пересобрано."""
    return C20.doc_late() + [m for m in (doc21_all(),) if m]
