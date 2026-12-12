"""Т-009, Л66: команды круга 34 для `cel.py` — `--run krug34` (семейства D4A, D4B, D4C — карточка DA, DB, DC; только S4, на разработке ≤ 30.12.2021, дозапись в реестр (прежние строки не меняются), ряды узлов,
кандидатов, отпавших и основ, `cel/vol_krug34.json`, CEL_KRUG34.md), пересборка документа (`--doc`), проверка реестра круга 34 (`--check`). Ворота не открываются; бары, индекс, ставка и дивиденды позже 30.12.2021 не
читаются. Здесь же сводные вызовы кругов 9–34 для `cel.py` (`check_late`, `doc_late`); проверки реестра — как у круга 33 (`cel_cmd33`)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_cmd7 as C7  # noqa: E402
import cel_cmd33 as C33  # noqa: E402
import cel_doc34 as DOC34  # noqa: E402
import cel_grid34 as G34  # noqa: E402
import cel_metr as M  # noqa: E402
import cel_run as R  # noqa: E402
import cel_run9 as R9  # noqa: E402
import cel_run13 as R13  # noqa: E402
import cel_run34 as R34  # noqa: E402
import cel_vorota as V  # noqa: E402
import cel_wrt as W  # noqa: E402

TOL, CAP = C33.TOL, C33.CAP                                                       # вес одной бумаги не больше 50 % капитала (`wS50`); плеча нет: сумма весов ≤ 1


def cmd_run34():
    df0 = R.read_reestr_all() if R.REESTR.exists() else None
    d_prev, d34 = R34.split34(df0) if df0 is not None else (None, None)
    if d_prev is None or "ret_k" not in df0 or not (d_prev["krug"] == 33).any():
        raise SystemExit("--run krug34: нужен реестр кругов 1–33 со столбцами ret_k, tpy_k, mera_k, K_k")
    if len(d34):
        raise SystemExit(f"{R.REESTR}: круг 34 уже записан ({len(d34)} точек); реестр только дополняется")
    mk, rate = C7.market7()
    bundle = R9.Bundle(mk)
    df34, stats = R34.run_krug34(bundle, rate, d_prev)
    R9.append_reestr9(df34)
    R34.VOL34.write_text(json.dumps(stats, ensure_ascii=False, indent=1, sort_keys=True), encoding="utf-8")
    df = R.read_reestr_all()
    save_series34(bundle, df)
    DOC34.DOC34.write_text(DOC34.build(df), encoding="utf-8")
    named, dropped, _, none = DOC34.select34(df, V.opened_pairs(34))
    print(f"посчитано {len(df34)} строк круга 34; допущено {int(df34['admitted'].sum())}; названо: {named}; отпали: {[(a, c) for a, c, *_ in dropped]}; без кандидата: {none}")


def ensure_series(bundle, df):
    """Функция: досчитать и сохранить ряд точки (реестр — `cel/<имя>/`), если его нет."""
    pts, names = G34.all_by_name34(), DOC34.own_names(df)

    def ensure(n):
        p = DOC34.series_path(n, names)
        if not p.exists():
            wc, wn = R13.wides13(bundle, pts[n])
            R.save_series(p, wc, wn)
    return ensure


def save_series34(bundle, df):
    """Ряды узлов семейств, кандидатов, отпавших и основ без дивидендов кандидатов (существующие не пересчитываются); S4w, S4x и ряды открытых точек — уже сохранены."""
    ensure = ensure_series(bundle, df)
    named, dropped, _, _ = DOC34.select34(df, V.opened_pairs(34), ensure=ensure)
    by = df.set_index("name", drop=False)
    for n in [x for f in G34.FAMILY_RU34 for x in G34.family_nodes(f)]:
        ensure(n)
    for n in list(named.values()) + [a for a, *_ in dropped]:
        ensure(n)
        ensure(by.loc[n, "base"])


def check_reestr34(d_prev, d34):
    """Круг 34: имена и порядок — как в сетке, номера подряд, K и K_t по соседям решётки, мера, mera_t, допуск, семейство, база, веса, dd_port, круг 34, стратегия."""
    pts = G34.krug34()
    if list(d34["name"]) != [p.name for p in pts] or list(d34["num"]) != list(range(len(d_prev) + 1, len(d_prev) + len(d34) + 1)):
        return ["реестр круга 34: имена или номера не равны сетке круга 34"]
    bad = []
    for col, key in (("K", "mera"), ("K_t", "mera_t")):
        m = {**dict(zip(d_prev["name"], d_prev[key])), **dict(zip(d34["name"], d34[key]))}
        k = {n: sum([m[n]] + [m[x] for x in G34.neighbours_names(n)]) / (1 + len(G34.neighbours_names(n))) for n in d34["name"]}
        if max(abs(d34[col] - d34["name"].map(k))) > TOL:
            bad.append(f"реестр круга 34: {col} не совпадает с пересчётом по соседям")
    if max(abs(d34["mera"] - d34[["lag_sharpe", "lag_ret", "lag_dd", "lag_wr"]].max(axis=1))) > TOL:
        bad.append("реестр круга 34: мера не равна наибольшему из четырёх отставаний")
    if max(abs(d34["mera_t"] - d34[["lag_sharpe", "lag_ret", "lag_dd", "lag_wr_t"]].max(axis=1))) > TOL:
        bad.append("реестр круга 34: mera_t не равна наибольшему из четырёх отставаний с lag_wr_t")
    if max(abs(d34["lag_wr_t"] - d34.apply(lambda r: W.lag_wr_t(r["strat"], r["wr_t"]), axis=1))) > TOL:
        bad.append("реестр круга 34: lag_wr_t не совпадает с пересчётом по wr_t")
    if list(d34["admitted"]) != [M.admitted(r.sharpe, r.sharpe_h1, r.sharpe_h2, r.sharpe_next) for r in d34.itertuples()]:
        bad.append("реестр круга 34: допуск не совпадает с пересчётом")
    if [list(d34[c]) for c in ("fam", "base", "wts", "strat")] != [[getattr(p, c) for p in pts] for c in ("fam", "base", "wts", "strat")]:
        bad.append("реестр круга 34: семейство, база, веса или стратегия не совпадают с сеткой")
    if d34["dd_port"].isna().any() or (d34["krug"] != 34).any():
        bad.append("реестр круга 34: dd_port не задан или круг не 34")
    return bad + check_stats34(pts)


def check_stats34(pts):
    """`cel/vol_krug34.json`: у каждой точки есть статистика (веса, волатильность, заходы в отбор, `maxn`, оборот `turn`, `compose`, `compose_x` и `empty` в [0; 1]); у `wkR` — недельные проверки и потери места, у
    `ncC` — доля пересмотров с пропуском в [0; 1]; сумма весов не больше 1 (плеча нет), вес одной бумаги не больше 50 %, число бумаг на местах не больше числа мест."""
    st = DOC34.load_json(R34.VOL34)
    bad = [f"cel/vol_krug34.json: нет статистики у {p.name}" for p in pts if p.name not in st or "sel_runs" not in st[p.name] or "maxn" not in st[p.name]]
    bad += [f"cel/vol_krug34.json: {p.name}: одновременно {st[p.name]['maxn']} бумаг при {p.o('top')} местах" for p in pts if p.name in st and st[p.name].get("maxn", 0) > p.o("top")]
    bad += [f"cel/vol_krug34.json: {p.name}: нет оборота отбора, состава мест или пустых мест в [0; 1]" for p in pts
            if p.name in st and not all(0 <= st[p.name].get(k, -1) <= 1 for k in ("turn", "compose", "compose_x", "empty"))]
    bad += [f"cel/vol_krug34.json: {p.name}: нет статистики недельной проверки" for p in pts if p.wk and p.name in st and not (st[p.name].get("wk_checks", 0) > 0 and 0 <= st[p.name].get("wk_share", -1) <= 1)]
    bad += [f"cel/vol_krug34.json: {p.name}: нет доли пересмотров с пропуском в [0; 1]" for p in pts if p.nc and p.name in st and not 0 <= st[p.name].get("nc_skip", -1) <= 1]
    bad += [f"cel/vol_krug34.json: {n}: сумма весов {v['wsum']:.4f} > 1 или вес бумаги {v['wmax']:.4f} > {CAP:.2f}" for n, v in st.items() if v["wsum"] > 1 + TOL or v["wmax"] > CAP + TOL]
    return bad


def check_doc34(df):
    if not DOC34.DOC34.exists():
        return ["CEL_KRUG34.md нет"]
    return [] if DOC34.DOC34.read_text(encoding="utf-8") == DOC34.build(df) else ["CEL_KRUG34.md не совпадает с пересборкой из реестра"]


def doc34_all():
    """`--doc`: документ круга 34 из полного реестра (None — круг 34 не посчитан); недостающие ряды досчитываются."""
    df = R.read_reestr_all()
    if not (df["krug"] == 34).any():
        return None
    try:
        text = DOC34.build(df)
    except FileNotFoundError:
        mk, _ = C7.market7()
        save_series34(R9.Bundle(mk), df)
        text = DOC34.build(df)
    DOC34.DOC34.write_text(text, encoding="utf-8")
    return "CEL_KRUG34.md пересобран"


def check34(df_all=None):
    """Все проверки круга 34 для `--check` (реестр и документ); нет строк круга 34 — пусто."""
    df_all = R.read_reestr_all() if df_all is None else df_all
    d_prev, d34 = R34.split34(df_all)
    if not len(d34):
        return []
    bad = check_reestr34(d_prev, d34)
    return bad + (check_doc34(df_all) if not bad else [])


def check_late():
    """Проверки кругов 9–34 (реестр, документ) для `--check`."""
    return C33.check_late() + check34()


def doc_late():
    """Пересборка документов кругов 9–34 для `--doc`: сообщения о том, что пересобрано."""
    return C33.doc_late() + [m for m in (doc34_all(),) if m]
