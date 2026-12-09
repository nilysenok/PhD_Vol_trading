"""Т-009, Л69: команды круга 36 для `cel.py` — `--run krug36` (семейства F6A, F6B, F6C — карточка FA, FB, FC; только S4, на разработке ≤ 30.12.2021, дозапись в реестр (прежние строки не меняются), ряды узлов,
кандидатов, отпавших и основ, `cel/vol_krug36.json`, CEL_KRUG36.md), пересборка документа (`--doc`), проверка реестра круга 36 (`--check`). Ворота не открываются; бары, индекс, ставка и дивиденды позже
30.12.2021 не читаются. Здесь же сводные вызовы кругов 9–36 для `cel.py` (`check_late`, `doc_late`); проверки реестра — как у круга 35 (`cel_cmd35`)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_cmd7 as C7  # noqa: E402
import cel_cmd35 as C35  # noqa: E402
import cel_doc36 as DOC36  # noqa: E402
import cel_grid36 as G36  # noqa: E402
import cel_metr as M  # noqa: E402
import cel_run as R  # noqa: E402
import cel_run9 as R9  # noqa: E402
import cel_run13 as R13  # noqa: E402
import cel_run36 as R36  # noqa: E402
import cel_vorota as V  # noqa: E402
import cel_wrt as W  # noqa: E402

TOL, CAP = C35.TOL, C35.CAP                                                       # вес одной бумаги не больше 50 % капитала (`wS50`); плеча нет: сумма весов ≤ 1


def cmd_run36():
    df0 = R.read_reestr_all() if R.REESTR.exists() else None
    d_prev, d36 = R36.split36(df0) if df0 is not None else (None, None)
    if d_prev is None or "ret_k" not in df0 or not (d_prev["krug"] == 35).any():
        raise SystemExit("--run krug36: нужен реестр кругов 1–35 со столбцами ret_k, tpy_k, mera_k, K_k")
    if len(d36):
        raise SystemExit(f"{R.REESTR}: круг 36 уже записан ({len(d36)} точек); реестр только дополняется")
    mk, rate = C7.market7()
    bundle = R9.Bundle(mk)
    df36, stats = R36.run_krug36(bundle, rate, d_prev)
    R9.append_reestr9(df36)
    R36.VOL36.write_text(json.dumps(stats, ensure_ascii=False, indent=1, sort_keys=True), encoding="utf-8")
    df = R.read_reestr_all()
    save_series36(bundle, df)
    DOC36.DOC36.write_text(DOC36.build(df), encoding="utf-8")
    named, dropped, _, none = DOC36.select36(df, V.opened_pairs(36))
    print(f"посчитано {len(df36)} строк круга 36; допущено {int(df36['admitted'].sum())}; названо: {named}; отпали: {[(a, c) for a, c, *_ in dropped]}; без кандидата: {none}")


def ensure_series(bundle, df):
    """Функция: досчитать и сохранить ряд точки (реестр — `cel/<имя>/`), если его нет."""
    pts, names = G36.all_by_name36(), DOC36.own_names(df)

    def ensure(n):
        p = DOC36.series_path(n, names)
        if not p.exists():
            wc, wn = R13.wides13(bundle, pts[n])
            R.save_series(p, wc, wn)
    return ensure


def save_series36(bundle, df):
    """Ряды узлов семейств, кандидатов, отпавших и основ без дивидендов кандидатов (существующие не пересчитываются); S4w, S4x и ряды открытых точек — уже сохранены."""
    ensure = ensure_series(bundle, df)
    named, dropped, _, _ = DOC36.select36(df, V.opened_pairs(36), ensure=ensure)
    by = df.set_index("name", drop=False)
    for n in [x for f in G36.FAMILY_RU36 for x in G36.family_nodes(f)]:
        ensure(n)
    for n in list(named.values()) + [a for a, *_ in dropped]:
        ensure(n)
        ensure(by.loc[n, "base"])


def check_reestr36(d_prev, d36):
    """Круг 36: имена и порядок — как в сетке, номера подряд, K и K_t по соседям решётки, мера, mera_t, допуск, семейство, база, веса, dd_port, круг 36, стратегия."""
    pts = G36.krug36()
    if list(d36["name"]) != [p.name for p in pts] or list(d36["num"]) != list(range(len(d_prev) + 1, len(d_prev) + len(d36) + 1)):
        return ["реестр круга 36: имена или номера не равны сетке круга 36"]
    bad = []
    for col, key in (("K", "mera"), ("K_t", "mera_t")):
        m = {**dict(zip(d_prev["name"], d_prev[key])), **dict(zip(d36["name"], d36[key]))}
        k = {n: sum([m[n]] + [m[x] for x in G36.neighbours_names(n)]) / (1 + len(G36.neighbours_names(n))) for n in d36["name"]}
        if max(abs(d36[col] - d36["name"].map(k))) > TOL:
            bad.append(f"реестр круга 36: {col} не совпадает с пересчётом по соседям")
    if max(abs(d36["mera"] - d36[["lag_sharpe", "lag_ret", "lag_dd", "lag_wr"]].max(axis=1))) > TOL:
        bad.append("реестр круга 36: мера не равна наибольшему из четырёх отставаний")
    if max(abs(d36["mera_t"] - d36[["lag_sharpe", "lag_ret", "lag_dd", "lag_wr_t"]].max(axis=1))) > TOL:
        bad.append("реестр круга 36: mera_t не равна наибольшему из четырёх отставаний с lag_wr_t")
    if max(abs(d36["lag_wr_t"] - d36.apply(lambda r: W.lag_wr_t(r["strat"], r["wr_t"]), axis=1))) > TOL:
        bad.append("реестр круга 36: lag_wr_t не совпадает с пересчётом по wr_t")
    if list(d36["admitted"]) != [M.admitted(r.sharpe, r.sharpe_h1, r.sharpe_h2, r.sharpe_next) for r in d36.itertuples()]:
        bad.append("реестр круга 36: допуск не совпадает с пересчётом")
    if [list(d36[c]) for c in ("fam", "base", "wts", "strat")] != [[getattr(p, c) for p in pts] for c in ("fam", "base", "wts", "strat")]:
        bad.append("реестр круга 36: семейство, база, веса или стратегия не совпадают с сеткой")
    if d36["dd_port"].isna().any() or (d36["krug"] != 36).any():
        bad.append("реестр круга 36: dd_port не задан или круг не 36")
    return bad + check_stats36(pts)


def check_stats36(pts):
    """`cel/vol_krug36.json`: у каждой точки есть статистика (веса, волатильность, заходы в отбор, `maxn`, оборот `turn`, `compose`, `compose_x` и `empty` в [0; 1]); у `ce` — заходы, задержка входа (не меньше 0) и
    доля отменённых входов в [0; 1]; сумма весов не больше 1 (плеча нет), вес одной бумаги не больше 50 %, число бумаг на местах не больше числа мест."""
    st = DOC36.load_json(R36.VOL36)
    bad = [f"cel/vol_krug36.json: нет статистики у {p.name}" for p in pts if p.name not in st or "sel_runs" not in st[p.name] or "maxn" not in st[p.name]]
    bad += [f"cel/vol_krug36.json: {p.name}: одновременно {st[p.name]['maxn']} бумаг при {p.o('top')} местах" for p in pts if p.name in st and st[p.name].get("maxn", 0) > p.o("top")]
    bad += [f"cel/vol_krug36.json: {p.name}: нет оборота отбора, состава мест или пустых мест в [0; 1]" for p in pts
            if p.name in st and not all(0 <= st[p.name].get(k, -1) <= 1 for k in ("turn", "compose", "compose_x", "empty"))]
    bad += [f"cel/vol_krug36.json: {p.name}: нет статистики задержки входа или доли отменённых входов в [0; 1]" for p in pts
            if p.cz and p.name in st and not (st[p.name].get("ce_runs", 0) > 0 and st[p.name].get("ce_delay", -1) >= 0 and 0 <= st[p.name].get("ce_cancel", -1) <= 1)]
    bad += [f"cel/vol_krug36.json: {n}: сумма весов {v['wsum']:.4f} > 1 или вес бумаги {v['wmax']:.4f} > {CAP:.2f}" for n, v in st.items() if v["wsum"] > 1 + TOL or v["wmax"] > CAP + TOL]
    return bad


def check_doc36(df):
    if not DOC36.DOC36.exists():
        return ["CEL_KRUG36.md нет"]
    return [] if DOC36.DOC36.read_text(encoding="utf-8") == DOC36.build(df) else ["CEL_KRUG36.md не совпадает с пересборкой из реестра"]


def doc36_all():
    """`--doc`: документ круга 36 из полного реестра (None — круг 36 не посчитан); недостающие ряды досчитываются."""
    df = R.read_reestr_all()
    if not (df["krug"] == 36).any():
        return None
    try:
        text = DOC36.build(df)
    except FileNotFoundError:
        mk, _ = C7.market7()
        save_series36(R9.Bundle(mk), df)
        text = DOC36.build(df)
    DOC36.DOC36.write_text(text, encoding="utf-8")
    return "CEL_KRUG36.md пересобран"


def check36(df_all=None):
    """Все проверки круга 36 для `--check` (реестр и документ); нет строк круга 36 — пусто."""
    df_all = R.read_reestr_all() if df_all is None else df_all
    d_prev, d36 = R36.split36(df_all)
    if not len(d36):
        return []
    bad = check_reestr36(d_prev, d36)
    return bad + (check_doc36(df_all) if not bad else [])


def check_late():
    """Проверки кругов 9–36 (реестр, документ) для `--check`."""
    return C35.check_late() + check36()


def doc_late():
    """Пересборка документов кругов 9–36 для `--doc`: сообщения о том, что пересобрано."""
    return C35.doc_late() + [m for m in (doc36_all(),) if m]
