"""Т-009, Л65: команды круга 33 для `cel.py` — `--run krug33` (семейства C3A, C3B, C3C — карточка CA, CB, CC; только S4, на разработке ≤ 30.12.2021, дозапись в реестр (прежние строки не меняются), ряды узлов,
кандидатов, отпавших и основ, `cel/vol_krug33.json`, CEL_KRUG33.md), пересборка документа (`--doc`), проверка реестра круга 33 (`--check`). Ворота не открываются; бары, индекс, ставка и дивиденды позже 30.12.2021 не
читаются. Здесь же сводные вызовы кругов 9–33 для `cel.py` (`check_late`, `doc_late`); проверки реестра — как у круга 32 (`cel_cmd32`)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_cmd7 as C7  # noqa: E402
import cel_cmd32 as C32  # noqa: E402
import cel_doc33 as DOC33  # noqa: E402
import cel_grid33 as G33  # noqa: E402
import cel_metr as M  # noqa: E402
import cel_run as R  # noqa: E402
import cel_run9 as R9  # noqa: E402
import cel_run13 as R13  # noqa: E402
import cel_run33 as R33  # noqa: E402
import cel_vorota as V  # noqa: E402
import cel_wrt as W  # noqa: E402

TOL, CAP = C32.TOL, C32.CAP                                                       # вес одной бумаги не больше 50 % капитала (`wS50`); плеча нет: сумма весов ≤ 1


def cmd_run33():
    df0 = R.read_reestr_all() if R.REESTR.exists() else None
    d_prev, d33 = R33.split33(df0) if df0 is not None else (None, None)
    if d_prev is None or "ret_k" not in df0 or not (d_prev["krug"] == 32).any():
        raise SystemExit("--run krug33: нужен реестр кругов 1–32 со столбцами ret_k, tpy_k, mera_k, K_k")
    if len(d33):
        raise SystemExit(f"{R.REESTR}: круг 33 уже записан ({len(d33)} точек); реестр только дополняется")
    mk, rate = C7.market7()
    bundle = R9.Bundle(mk)
    df33, stats = R33.run_krug33(bundle, rate, d_prev)
    R9.append_reestr9(df33)
    R33.VOL33.write_text(json.dumps(stats, ensure_ascii=False, indent=1, sort_keys=True), encoding="utf-8")
    df = R.read_reestr_all()
    save_series33(bundle, df)
    DOC33.DOC33.write_text(DOC33.build(df), encoding="utf-8")
    named, dropped, _, none = DOC33.select33(df, V.opened_pairs(33))
    print(f"посчитано {len(df33)} строк круга 33; допущено {int(df33['admitted'].sum())}; названо: {named}; отпали: {[(a, c) for a, c, *_ in dropped]}; без кандидата: {none}")


def ensure_series(bundle, df):
    """Функция: досчитать и сохранить ряд точки (реестр — `cel/<имя>/`), если его нет."""
    pts, names = G33.all_by_name33(), DOC33.own_names(df)

    def ensure(n):
        p = DOC33.series_path(n, names)
        if not p.exists():
            wc, wn = R13.wides13(bundle, pts[n])
            R.save_series(p, wc, wn)
    return ensure


def save_series33(bundle, df):
    """Ряды узлов семейств, кандидатов, отпавших и основ без дивидендов кандидатов (существующие не пересчитываются); S4w, S4x и ряды открытых точек — уже сохранены."""
    ensure = ensure_series(bundle, df)
    named, dropped, _, _ = DOC33.select33(df, V.opened_pairs(33), ensure=ensure)
    by = df.set_index("name", drop=False)
    for n in [x for f in G33.FAMILY_RU33 for x in G33.family_nodes(f)]:
        ensure(n)
    for n in list(named.values()) + [a for a, *_ in dropped]:
        ensure(n)
        ensure(by.loc[n, "base"])


def check_reestr33(d_prev, d33):
    """Круг 33: имена и порядок — как в сетке, номера подряд, K и K_t по соседям решётки, мера, mera_t, допуск, семейство, база, веса, dd_port, круг 33, стратегия."""
    pts = G33.krug33()
    if list(d33["name"]) != [p.name for p in pts] or list(d33["num"]) != list(range(len(d_prev) + 1, len(d_prev) + len(d33) + 1)):
        return ["реестр круга 33: имена или номера не равны сетке круга 33"]
    bad = []
    for col, key in (("K", "mera"), ("K_t", "mera_t")):
        m = {**dict(zip(d_prev["name"], d_prev[key])), **dict(zip(d33["name"], d33[key]))}
        k = {n: sum([m[n]] + [m[x] for x in G33.neighbours_names(n)]) / (1 + len(G33.neighbours_names(n))) for n in d33["name"]}
        if max(abs(d33[col] - d33["name"].map(k))) > TOL:
            bad.append(f"реестр круга 33: {col} не совпадает с пересчётом по соседям")
    if max(abs(d33["mera"] - d33[["lag_sharpe", "lag_ret", "lag_dd", "lag_wr"]].max(axis=1))) > TOL:
        bad.append("реестр круга 33: мера не равна наибольшему из четырёх отставаний")
    if max(abs(d33["mera_t"] - d33[["lag_sharpe", "lag_ret", "lag_dd", "lag_wr_t"]].max(axis=1))) > TOL:
        bad.append("реестр круга 33: mera_t не равна наибольшему из четырёх отставаний с lag_wr_t")
    if max(abs(d33["lag_wr_t"] - d33.apply(lambda r: W.lag_wr_t(r["strat"], r["wr_t"]), axis=1))) > TOL:
        bad.append("реестр круга 33: lag_wr_t не совпадает с пересчётом по wr_t")
    if list(d33["admitted"]) != [M.admitted(r.sharpe, r.sharpe_h1, r.sharpe_h2, r.sharpe_next) for r in d33.itertuples()]:
        bad.append("реестр круга 33: допуск не совпадает с пересчётом")
    if [list(d33[c]) for c in ("fam", "base", "wts", "strat")] != [[getattr(p, c) for p in pts] for c in ("fam", "base", "wts", "strat")]:
        bad.append("реестр круга 33: семейство, база, веса или стратегия не совпадают с сеткой")
    if d33["dd_port"].isna().any() or (d33["krug"] != 33).any():
        bad.append("реестр круга 33: dd_port не задан или круг не 33")
    return bad + check_stats33(pts)


def check_stats33(pts):
    """`cel/vol_krug33.json`: у каждой точки есть статистика (веса, волатильность, заходы в отбор, `maxn`, оборот `turn`, `compose`, `compose_x` и `empty` в [0; 1]); сумма весов не больше 1 (плеча нет), вес одной
    бумаги не больше 50 %, число бумаг на местах не больше числа мест."""
    st = DOC33.load_json(R33.VOL33)
    bad = [f"cel/vol_krug33.json: нет статистики у {p.name}" for p in pts if p.name not in st or "sel_runs" not in st[p.name] or "maxn" not in st[p.name]]
    bad += [f"cel/vol_krug33.json: {p.name}: одновременно {st[p.name]['maxn']} бумаг при {p.o('top')} местах" for p in pts if p.name in st and st[p.name].get("maxn", 0) > p.o("top")]
    bad += [f"cel/vol_krug33.json: {p.name}: нет оборота отбора, состава мест или пустых мест в [0; 1]" for p in pts
            if p.name in st and not all(0 <= st[p.name].get(k, -1) <= 1 for k in ("turn", "compose", "compose_x", "empty"))]
    bad += [f"cel/vol_krug33.json: {n}: сумма весов {v['wsum']:.4f} > 1 или вес бумаги {v['wmax']:.4f} > {CAP:.2f}" for n, v in st.items() if v["wsum"] > 1 + TOL or v["wmax"] > CAP + TOL]
    return bad


def check_doc33(df):
    if not DOC33.DOC33.exists():
        return ["CEL_KRUG33.md нет"]
    return [] if DOC33.DOC33.read_text(encoding="utf-8") == DOC33.build(df) else ["CEL_KRUG33.md не совпадает с пересборкой из реестра"]


def doc33_all():
    """`--doc`: документ круга 33 из полного реестра (None — круг 33 не посчитан); недостающие ряды досчитываются."""
    df = R.read_reestr_all()
    if not (df["krug"] == 33).any():
        return None
    try:
        text = DOC33.build(df)
    except FileNotFoundError:
        mk, _ = C7.market7()
        save_series33(R9.Bundle(mk), df)
        text = DOC33.build(df)
    DOC33.DOC33.write_text(text, encoding="utf-8")
    return "CEL_KRUG33.md пересобран"


def check33(df_all=None):
    """Все проверки круга 33 для `--check` (реестр и документ); нет строк круга 33 — пусто."""
    df_all = R.read_reestr_all() if df_all is None else df_all
    d_prev, d33 = R33.split33(df_all)
    if not len(d33):
        return []
    bad = check_reestr33(d_prev, d33)
    return bad + (check_doc33(df_all) if not bad else [])


def check_late():
    """Проверки кругов 9–33 (реестр, документ) для `--check`."""
    return C32.check_late() + check33()


def doc_late():
    """Пересборка документов кругов 9–33 для `--doc`: сообщения о том, что пересобрано."""
    return C32.doc_late() + [m for m in (doc33_all(),) if m]
