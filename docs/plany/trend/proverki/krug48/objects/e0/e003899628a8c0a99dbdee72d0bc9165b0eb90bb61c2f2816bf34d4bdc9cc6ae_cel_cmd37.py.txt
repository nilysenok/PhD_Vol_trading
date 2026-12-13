"""Т-009, Л70: команды круга 37 для `cel.py` — `--run krug37` (семейства G7A, G7B, G7C — карточка GA, GB, GC; только S4, на разработке ≤ 30.12.2021, дозапись в реестр (прежние строки не меняются), ряды узлов,
кандидатов, отпавших и основ, `cel/vol_krug37.json`, CEL_KRUG37.md), пересборка документа (`--doc`), проверка реестра круга 37 (`--check`). Ворота не открываются; бары, индекс, ставка и дивиденды позже
30.12.2021 не читаются. Здесь же сводные вызовы кругов 9–37 для `cel.py` (`check_late`, `doc_late`); проверки реестра — как у круга 36 (`cel_cmd36`)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_cmd7 as C7  # noqa: E402
import cel_cmd36 as C36  # noqa: E402
import cel_doc37 as DOC37  # noqa: E402
import cel_grid37 as G37  # noqa: E402
import cel_metr as M  # noqa: E402
import cel_run as R  # noqa: E402
import cel_run9 as R9  # noqa: E402
import cel_run13 as R13  # noqa: E402
import cel_run37 as R37  # noqa: E402
import cel_vorota as V  # noqa: E402
import cel_wrt as W  # noqa: E402

TOL, CAP = C36.TOL, C36.CAP                                                       # вес одной бумаги не больше 50 % капитала (`wS50`); плеча нет: сумма весов ≤ 1


def cmd_run37():
    df0 = R.read_reestr_all() if R.REESTR.exists() else None
    d_prev, d37 = R37.split37(df0) if df0 is not None else (None, None)
    if d_prev is None or "ret_k" not in df0 or not (d_prev["krug"] == 36).any():
        raise SystemExit("--run krug37: нужен реестр кругов 1–36 со столбцами ret_k, tpy_k, mera_k, K_k")
    if len(d37):
        raise SystemExit(f"{R.REESTR}: круг 37 уже записан ({len(d37)} точек); реестр только дополняется")
    mk, rate = C7.market7()
    bundle = R9.Bundle(mk)
    df37, stats = R37.run_krug37(bundle, rate, d_prev)
    R9.append_reestr9(df37)
    R37.VOL37.write_text(json.dumps(stats, ensure_ascii=False, indent=1, sort_keys=True), encoding="utf-8")
    df = R.read_reestr_all()
    save_series37(bundle, df)
    DOC37.DOC37.write_text(DOC37.build(df), encoding="utf-8")
    named, dropped, _, none = DOC37.select37(df, V.opened_pairs(37))
    print(f"посчитано {len(df37)} строк круга 37; допущено {int(df37['admitted'].sum())}; названо: {named}; отпали: {[(a, c) for a, c, *_ in dropped]}; без кандидата: {none}")


def ensure_series(bundle, df):
    """Функция: досчитать и сохранить ряд точки (реестр — `cel/<имя>/`), если его нет."""
    pts, names = G37.all_by_name37(), DOC37.own_names(df)

    def ensure(n):
        p = DOC37.series_path(n, names)
        if not p.exists():
            wc, wn = R13.wides13(bundle, pts[n])
            R.save_series(p, wc, wn)
    return ensure


def save_series37(bundle, df):
    """Ряды узлов семейств, кандидатов, отпавших и основ без дивидендов кандидатов (существующие не пересчитываются); S4w, S4x и ряды открытых точек — уже сохранены."""
    ensure = ensure_series(bundle, df)
    named, dropped, _, _ = DOC37.select37(df, V.opened_pairs(37), ensure=ensure)
    by = df.set_index("name", drop=False)
    for n in [x for f in G37.FAMILY_RU37 for x in G37.family_nodes(f)]:
        ensure(n)
    for n in list(named.values()) + [a for a, *_ in dropped]:
        ensure(n)
        ensure(by.loc[n, "base"])


def check_reestr37(d_prev, d37):
    """Круг 37: имена и порядок — как в сетке, номера подряд, K и K_t по соседям решётки, мера, mera_t, допуск, семейство, база, веса, dd_port, круг 37, стратегия."""
    pts = G37.krug37()
    if list(d37["name"]) != [p.name for p in pts] or list(d37["num"]) != list(range(len(d_prev) + 1, len(d_prev) + len(d37) + 1)):
        return ["реестр круга 37: имена или номера не равны сетке круга 37"]
    bad = []
    for col, key in (("K", "mera"), ("K_t", "mera_t")):
        m = {**dict(zip(d_prev["name"], d_prev[key])), **dict(zip(d37["name"], d37[key]))}
        k = {n: sum([m[n]] + [m[x] for x in G37.neighbours_names(n)]) / (1 + len(G37.neighbours_names(n))) for n in d37["name"]}
        if max(abs(d37[col] - d37["name"].map(k))) > TOL:
            bad.append(f"реестр круга 37: {col} не совпадает с пересчётом по соседям")
    if max(abs(d37["mera"] - d37[["lag_sharpe", "lag_ret", "lag_dd", "lag_wr"]].max(axis=1))) > TOL:
        bad.append("реестр круга 37: мера не равна наибольшему из четырёх отставаний")
    if max(abs(d37["mera_t"] - d37[["lag_sharpe", "lag_ret", "lag_dd", "lag_wr_t"]].max(axis=1))) > TOL:
        bad.append("реестр круга 37: mera_t не равна наибольшему из четырёх отставаний с lag_wr_t")
    if max(abs(d37["lag_wr_t"] - d37.apply(lambda r: W.lag_wr_t(r["strat"], r["wr_t"]), axis=1))) > TOL:
        bad.append("реестр круга 37: lag_wr_t не совпадает с пересчётом по wr_t")
    if list(d37["admitted"]) != [M.admitted(r.sharpe, r.sharpe_h1, r.sharpe_h2, r.sharpe_next) for r in d37.itertuples()]:
        bad.append("реестр круга 37: допуск не совпадает с пересчётом")
    if [list(d37[c]) for c in ("fam", "base", "wts", "strat")] != [[getattr(p, c) for p in pts] for c in ("fam", "base", "wts", "strat")]:
        bad.append("реестр круга 37: семейство, база, веса или стратегия не совпадают с сеткой")
    if d37["dd_port"].isna().any() or (d37["krug"] != 37).any():
        bad.append("реестр круга 37: dd_port не задан или круг не 37")
    return bad + check_stats37(pts)


def check_stats37(pts):
    """`cel/vol_krug37.json`: у каждой точки есть статистика (веса, волатильность, заходы в отбор, `maxn`, оборот `turn`, `compose`, `compose_x` и `empty` в [0; 1]); у `eqK` — доля выключенных сессий по годам в [0; 1],
    число сессий и переключений; у `xuK` — бумаго-дни, пропуски, бумаго-дни с местом и пропуски при месте (0 ≤ пропуски при месте ≤ пропуски, бумаго-дни с местом ≤ бумаго-дни); сумма весов не больше 1 (плеча нет),
    вес одной бумаги не больше 50 %, число бумаг на местах не больше числа мест."""
    st = DOC37.load_json(R37.VOL37)
    bad = [f"cel/vol_krug37.json: нет статистики у {p.name}" for p in pts if p.name not in st or "sel_runs" not in st[p.name] or "maxn" not in st[p.name]]
    bad += [f"cel/vol_krug37.json: {p.name}: одновременно {st[p.name]['maxn']} бумаг при {p.o('top')} местах" for p in pts if p.name in st and st[p.name].get("maxn", 0) > p.o("top")]
    bad += [f"cel/vol_krug37.json: {p.name}: нет оборота отбора, состава мест или пустых мест в [0; 1]" for p in pts
            if p.name in st and not all(0 <= st[p.name].get(k, -1) <= 1 for k in ("turn", "compose", "compose_x", "empty"))]
    bad += [f"cel/vol_krug37.json: {p.name}: нет статистики выключенных сессий (доли по годам в [0; 1], сессий, переключений)" for p in pts
            if p.eq and p.name in st and not (st[p.name].get("eq_n", 0) > 0 and st[p.name].get("eq_sw", -1) >= 0 and st[p.name].get("eq_off") and all(0 <= v <= 1 for v in st[p.name]["eq_off"].values()))]
    bad += [f"cel/vol_krug37.json: {p.name}: нет статистики пропусков (бумаго-дни, пропуски, места, пропуски при месте)" for p in pts
            if p.xu and p.name in st and not (st[p.name].get("xu_days", 0) > 0 and 0 <= st[p.name].get("xu_hit", -1) <= st[p.name].get("xu_trig", -1) and 0 < st[p.name].get("xu_pos", 0) <= st[p.name]["xu_days"])]
    bad += [f"cel/vol_krug37.json: {n}: сумма весов {v['wsum']:.4f} > 1 или вес бумаги {v['wmax']:.4f} > {CAP:.2f}" for n, v in st.items() if v["wsum"] > 1 + TOL or v["wmax"] > CAP + TOL]
    return bad


def check_doc37(df):
    if not DOC37.DOC37.exists():
        return ["CEL_KRUG37.md нет"]
    return [] if DOC37.DOC37.read_text(encoding="utf-8") == DOC37.build(df) else ["CEL_KRUG37.md не совпадает с пересборкой из реестра"]


def doc37_all():
    """`--doc`: документ круга 37 из полного реестра (None — круг 37 не посчитан); недостающие ряды досчитываются."""
    df = R.read_reestr_all()
    if not (df["krug"] == 37).any():
        return None
    try:
        text = DOC37.build(df)
    except FileNotFoundError:
        mk, _ = C7.market7()
        save_series37(R9.Bundle(mk), df)
        text = DOC37.build(df)
    DOC37.DOC37.write_text(text, encoding="utf-8")
    return "CEL_KRUG37.md пересобран"


def check37(df_all=None):
    """Все проверки круга 37 для `--check` (реестр и документ); нет строк круга 37 — пусто."""
    df_all = R.read_reestr_all() if df_all is None else df_all
    d_prev, d37 = R37.split37(df_all)
    if not len(d37):
        return []
    bad = check_reestr37(d_prev, d37)
    return bad + (check_doc37(df_all) if not bad else [])


def check_late():
    """Проверки кругов 9–37 (реестр, документ) для `--check`."""
    return C36.check_late() + check37()


def doc_late():
    """Пересборка документов кругов 9–37 для `--doc`: сообщения о том, что пересобрано."""
    return C36.doc_late() + [m for m in (doc37_all(),) if m]
