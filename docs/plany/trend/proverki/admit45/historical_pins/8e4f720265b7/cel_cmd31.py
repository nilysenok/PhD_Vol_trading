"""Т-009, Л63: команды круга 31 для `cel.py` — `--run krug31` (семейства A1A, A1B — карточка AA, AB; AC не считалось: остановка до счёта; только S4, на разработке ≤ 30.12.2021, дозапись в реестр (прежние строки не
меняются), ряды узлов, кандидатов, отпавших и основ, `cel/vol_krug31.json`, `cel/grp_krug31.json`, CEL_KRUG31.md), пересборка документа (`--doc`), проверка реестра круга 31 (`--check`). Ворота не открываются; бары,
индекс, ставка и дивиденды позже 30.12.2021 не читаются. Здесь же сводные вызовы кругов 9–31 для `cel.py` (`check_late`, `doc_late`); проверки реестра — как у круга 30 (`cel_cmd30`)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_cmd7 as C7  # noqa: E402
import cel_cmd30 as C30  # noqa: E402
import cel_doc31 as DOC31  # noqa: E402
import cel_doc31c as GR31  # noqa: E402
import cel_grid31 as G31  # noqa: E402
import cel_metr as M  # noqa: E402
import cel_run as R  # noqa: E402
import cel_run9 as R9  # noqa: E402
import cel_run13 as R13  # noqa: E402
import cel_run31 as R31  # noqa: E402
import cel_vorota as V  # noqa: E402
import cel_wrt as W  # noqa: E402

TOL, CAP = C30.TOL, C30.CAP                                                       # вес одной бумаги не больше 50 % капитала (`wS50`); плеча нет: сумма весов ≤ 1


def cmd_run31():
    df0 = R.read_reestr_all() if R.REESTR.exists() else None
    d_prev, d31 = R31.split31(df0) if df0 is not None else (None, None)
    if d_prev is None or "ret_k" not in df0 or not (d_prev["krug"] == 30).any():
        raise SystemExit("--run krug31: нужен реестр кругов 1–30 со столбцами ret_k, tpy_k, mera_k, K_k")
    if len(d31):
        raise SystemExit(f"{R.REESTR}: круг 31 уже записан ({len(d31)} точек); реестр только дополняется")
    mk, rate = C7.market7()
    bundle = R9.Bundle(mk)
    df31, stats, grp = R31.run_krug31(bundle, rate, d_prev)
    R9.append_reestr9(df31)
    R31.VOL31.write_text(json.dumps(stats, ensure_ascii=False, indent=1, sort_keys=True), encoding="utf-8")
    GR31.GRP31.write_text(json.dumps(grp, ensure_ascii=False, indent=1, sort_keys=True), encoding="utf-8")
    df = R.read_reestr_all()
    save_series31(bundle, df)
    DOC31.DOC31.write_text(DOC31.build(df), encoding="utf-8")
    named, dropped, _, none = DOC31.select31(df, V.opened_pairs(31))
    print(f"посчитано {len(df31)} строк круга 31; допущено {int(df31['admitted'].sum())}; названо: {named}; отпали: {[(a, c) for a, c, *_ in dropped]}; без кандидата: {none}")


def ensure_series(bundle, df):
    """Функция: досчитать и сохранить ряд точки (реестр — `cel/<имя>/`), если его нет."""
    pts, names = G31.all_by_name31(), DOC31.own_names(df)

    def ensure(n):
        p = DOC31.series_path(n, names)
        if not p.exists():
            wc, wn = R13.wides13(bundle, pts[n])
            R.save_series(p, wc, wn)
    return ensure


def save_series31(bundle, df):
    """Ряды узлов семейств, кандидатов, отпавших и основ без дивидендов кандидатов (существующие не пересчитываются); S4w и ряды открытых точек — уже сохранены (`cel/<имя>/` или `cel/otkr_razrabotka/<имя>/`)."""
    ensure = ensure_series(bundle, df)
    named, dropped, _, _ = DOC31.select31(df, V.opened_pairs(31), ensure=ensure)
    by = df.set_index("name", drop=False)
    for n in [x for f in G31.FAMILY_RU31 for x in G31.family_nodes(f)]:
        ensure(n)
    for n in list(named.values()) + [a for a, *_ in dropped]:
        ensure(n)
        ensure(by.loc[n, "base"])


def check_reestr31(d_prev, d31):
    """Круг 31: имена и порядок — как в сетке, номера подряд, K и K_t по соседям решётки, мера, mera_t, допуск, семейство, база, веса, dd_port, круг 31, стратегия."""
    pts = G31.krug31()
    if list(d31["name"]) != [p.name for p in pts] or list(d31["num"]) != list(range(len(d_prev) + 1, len(d_prev) + len(d31) + 1)):
        return ["реестр круга 31: имена или номера не равны сетке круга 31"]
    bad = []
    for col, key in (("K", "mera"), ("K_t", "mera_t")):
        m = {**dict(zip(d_prev["name"], d_prev[key])), **dict(zip(d31["name"], d31[key]))}
        k = {n: sum([m[n]] + [m[x] for x in G31.neighbours_names(n)]) / (1 + len(G31.neighbours_names(n))) for n in d31["name"]}
        if max(abs(d31[col] - d31["name"].map(k))) > TOL:
            bad.append(f"реестр круга 31: {col} не совпадает с пересчётом по соседям")
    if max(abs(d31["mera"] - d31[["lag_sharpe", "lag_ret", "lag_dd", "lag_wr"]].max(axis=1))) > TOL:
        bad.append("реестр круга 31: мера не равна наибольшему из четырёх отставаний")
    if max(abs(d31["mera_t"] - d31[["lag_sharpe", "lag_ret", "lag_dd", "lag_wr_t"]].max(axis=1))) > TOL:
        bad.append("реестр круга 31: mera_t не равна наибольшему из четырёх отставаний с lag_wr_t")
    if max(abs(d31["lag_wr_t"] - d31.apply(lambda r: W.lag_wr_t(r["strat"], r["wr_t"]), axis=1))) > TOL:
        bad.append("реестр круга 31: lag_wr_t не совпадает с пересчётом по wr_t")
    if list(d31["admitted"]) != [M.admitted(r.sharpe, r.sharpe_h1, r.sharpe_h2, r.sharpe_next) for r in d31.itertuples()]:
        bad.append("реестр круга 31: допуск не совпадает с пересчётом")
    if [list(d31[c]) for c in ("fam", "base", "wts", "strat")] != [[getattr(p, c) for p in pts] for c in ("fam", "base", "wts", "strat")]:
        bad.append("реестр круга 31: семейство, база, веса или стратегия не совпадают с сеткой")
    if d31["dd_port"].isna().any() or (d31["krug"] != 31).any():
        bad.append("реестр круга 31: dd_port не задан или круг не 31")
    return bad + check_stats31(pts)


def check_stats31(pts):
    """`cel/vol_krug31.json`: у каждой точки есть статистика (веса, волатильность, заходы в отбор, `maxn`, оборот `turn`, `compose` и `empty` в [0; 1]); сумма весов не больше 1 (плеча нет), вес одной бумаги не больше
    50 %, число бумаг на местах не больше числа мест; `cel/grp_krug31.json`: у каждой точки с `dv` и у S4w четыре группы бумаго-дней (число, прибыльных не больше числа)."""
    st = DOC31.load_json(R31.VOL31)
    bad = [f"cel/vol_krug31.json: нет статистики у {p.name}" for p in pts if p.name not in st or "sel_runs" not in st[p.name] or "maxn" not in st[p.name]]
    bad += [f"cel/vol_krug31.json: {p.name}: одновременно {st[p.name]['maxn']} бумаг при {p.o('top')} местах" for p in pts if p.name in st and st[p.name].get("maxn", 0) > p.o("top")]
    bad += [f"cel/vol_krug31.json: {p.name}: нет оборота отбора, состава мест или пустых мест в [0; 1]" for p in pts
            if p.name in st and not all(0 <= st[p.name].get(k, -1) <= 1 for k in ("turn", "compose", "empty"))]
    bad += [f"cel/vol_krug31.json: {n}: сумма весов {v['wsum']:.4f} > 1 или вес бумаги {v['wmax']:.4f} > {CAP:.2f}" for n, v in st.items() if v["wsum"] > 1 + TOL or v["wmax"] > CAP + TOL]
    grp = GR31.load_groups()
    for n in [p.name for p in G31.dv_points()] + [G31.S4W]:
        g = grp.get(n)
        if g is None or set(g) != set(GR31.KEYS) or any(not (0 <= v[1] <= v[0]) for v in g.values()):
            bad.append(f"cel/grp_krug31.json: нет или неверны группы бумаго-дней у {n}")
    return bad


def check_doc31(df):
    if not DOC31.DOC31.exists():
        return ["CEL_KRUG31.md нет"]
    return [] if DOC31.DOC31.read_text(encoding="utf-8") == DOC31.build(df) else ["CEL_KRUG31.md не совпадает с пересборкой из реестра"]


def doc31_all():
    """`--doc`: документ круга 31 из полного реестра (None — круг 31 не посчитан); недостающие ряды досчитываются."""
    df = R.read_reestr_all()
    if not (df["krug"] == 31).any():
        return None
    try:
        text = DOC31.build(df)
    except FileNotFoundError:
        mk, _ = C7.market7()
        save_series31(R9.Bundle(mk), df)
        text = DOC31.build(df)
    DOC31.DOC31.write_text(text, encoding="utf-8")
    return "CEL_KRUG31.md пересобран"


def check31(df_all=None):
    """Все проверки круга 31 для `--check` (реестр и документ); нет строк круга 31 — пусто."""
    df_all = R.read_reestr_all() if df_all is None else df_all
    d_prev, d31 = R31.split31(df_all)
    if not len(d31):
        return []
    bad = check_reestr31(d_prev, d31)
    return bad + (check_doc31(df_all) if not bad else [])


def check_late():
    """Проверки кругов 9–31 (реестр, документ) для `--check`."""
    return C30.check_late() + check31()


def doc_late():
    """Пересборка документов кругов 9–31 для `--doc`: сообщения о том, что пересобрано."""
    return C30.doc_late() + [m for m in (doc31_all(),) if m]
