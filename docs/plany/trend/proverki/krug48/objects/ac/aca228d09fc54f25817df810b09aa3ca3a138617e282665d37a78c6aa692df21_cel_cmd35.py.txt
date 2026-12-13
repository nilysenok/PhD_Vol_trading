"""Т-009, Л68: команды круга 35 для `cel.py` — `--run krug35` (семейства E5A, E5B, E5C — карточка EA, EB, EC; только S4, на разработке ≤ 30.12.2021, дозапись в реестр (прежние строки не меняются), ряды узлов,
кандидатов, отпавших и основ, `cel/vol_krug35.json`, `cel/bear_krug35.json`, CEL_KRUG35.md), пересборка документа (`--doc`), проверка реестра круга 35 (`--check`). Ворота не открываются; бары, индекс, ставка и
дивиденды позже 30.12.2021 не читаются. Здесь же сводные вызовы кругов 9–35 для `cel.py` (`check_late`, `doc_late`); проверки реестра — как у круга 34 (`cel_cmd34`)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_cmd7 as C7  # noqa: E402
import cel_cmd34 as C34  # noqa: E402
import cel_doc35 as DOC35  # noqa: E402
import cel_grid35 as G35  # noqa: E402
import cel_metr as M  # noqa: E402
import cel_run as R  # noqa: E402
import cel_run9 as R9  # noqa: E402
import cel_run13 as R13  # noqa: E402
import cel_run35 as R35  # noqa: E402
import cel_vorota as V  # noqa: E402
import cel_wrt as W  # noqa: E402

TOL, CAP = C34.TOL, C34.CAP                                                       # вес одной бумаги не больше 50 % капитала (`wS50`); плеча нет: сумма весов ≤ 1


def cmd_run35():
    df0 = R.read_reestr_all() if R.REESTR.exists() else None
    d_prev, d35 = R35.split35(df0) if df0 is not None else (None, None)
    if d_prev is None or "ret_k" not in df0 or not (d_prev["krug"] == 34).any():
        raise SystemExit("--run krug35: нужен реестр кругов 1–34 со столбцами ret_k, tpy_k, mera_k, K_k")
    if len(d35):
        raise SystemExit(f"{R.REESTR}: круг 35 уже записан ({len(d35)} точек); реестр только дополняется")
    mk, rate = C7.market7()
    bundle = R9.Bundle(mk)
    df35, stats = R35.run_krug35(bundle, rate, d_prev)
    R9.append_reestr9(df35)
    R35.VOL35.write_text(json.dumps(stats, ensure_ascii=False, indent=1, sort_keys=True), encoding="utf-8")
    R35.BEAR35.write_text(json.dumps({"days": R35.bear_days35(mk)}, ensure_ascii=False, indent=1), encoding="utf-8")
    df = R.read_reestr_all()
    save_series35(bundle, df)
    DOC35.DOC35.write_text(DOC35.build(df), encoding="utf-8")
    named, dropped, _, none = DOC35.select35(df, V.opened_pairs(35))
    print(f"посчитано {len(df35)} строк круга 35; допущено {int(df35['admitted'].sum())}; названо: {named}; отпали: {[(a, c) for a, c, *_ in dropped]}; без кандидата: {none}")


def ensure_series(bundle, df):
    """Функция: досчитать и сохранить ряд точки (реестр — `cel/<имя>/`), если его нет."""
    pts, names = G35.all_by_name35(), DOC35.own_names(df)

    def ensure(n):
        p = DOC35.series_path(n, names)
        if not p.exists():
            wc, wn = R13.wides13(bundle, pts[n])
            R.save_series(p, wc, wn)
    return ensure


def save_series35(bundle, df):
    """Ряды узлов семейств, кандидатов, отпавших и основ без дивидендов кандидатов (существующие не пересчитываются); S4w, S4x, S4r и ряды открытых точек — уже сохранены (S4r — узел круга 34)."""
    ensure = ensure_series(bundle, df)
    named, dropped, _, _ = DOC35.select35(df, V.opened_pairs(35), ensure=ensure)
    by = df.set_index("name", drop=False)
    for n in [x for f in G35.FAMILY_RU35 for x in G35.family_nodes(f)]:
        ensure(n)
    for n in list(named.values()) + [a for a, *_ in dropped]:
        ensure(n)
        ensure(by.loc[n, "base"])


def check_reestr35(d_prev, d35):
    """Круг 35: имена и порядок — как в сетке, номера подряд, K и K_t по соседям решётки, мера, mera_t, допуск, семейство, база, веса, dd_port, круг 35, стратегия."""
    pts = G35.krug35()
    if list(d35["name"]) != [p.name for p in pts] or list(d35["num"]) != list(range(len(d_prev) + 1, len(d_prev) + len(d35) + 1)):
        return ["реестр круга 35: имена или номера не равны сетке круга 35"]
    bad = []
    for col, key in (("K", "mera"), ("K_t", "mera_t")):
        m = {**dict(zip(d_prev["name"], d_prev[key])), **dict(zip(d35["name"], d35[key]))}
        k = {n: sum([m[n]] + [m[x] for x in G35.neighbours_names(n)]) / (1 + len(G35.neighbours_names(n))) for n in d35["name"]}
        if max(abs(d35[col] - d35["name"].map(k))) > TOL:
            bad.append(f"реестр круга 35: {col} не совпадает с пересчётом по соседям")
    if max(abs(d35["mera"] - d35[["lag_sharpe", "lag_ret", "lag_dd", "lag_wr"]].max(axis=1))) > TOL:
        bad.append("реестр круга 35: мера не равна наибольшему из четырёх отставаний")
    if max(abs(d35["mera_t"] - d35[["lag_sharpe", "lag_ret", "lag_dd", "lag_wr_t"]].max(axis=1))) > TOL:
        bad.append("реестр круга 35: mera_t не равна наибольшему из четырёх отставаний с lag_wr_t")
    if max(abs(d35["lag_wr_t"] - d35.apply(lambda r: W.lag_wr_t(r["strat"], r["wr_t"]), axis=1))) > TOL:
        bad.append("реестр круга 35: lag_wr_t не совпадает с пересчётом по wr_t")
    if list(d35["admitted"]) != [M.admitted(r.sharpe, r.sharpe_h1, r.sharpe_h2, r.sharpe_next) for r in d35.itertuples()]:
        bad.append("реестр круга 35: допуск не совпадает с пересчётом")
    if [list(d35[c]) for c in ("fam", "base", "wts", "strat")] != [[getattr(p, c) for p in pts] for c in ("fam", "base", "wts", "strat")]:
        bad.append("реестр круга 35: семейство, база, веса или стратегия не совпадают с сеткой")
    if d35["dd_port"].isna().any() or (d35["krug"] != 35).any():
        bad.append("реестр круга 35: dd_port не задан или круг не 35")
    return bad + check_stats35(pts)


def check_stats35(pts):
    """`cel/vol_krug35.json`: у каждой точки есть статистика (веса, волатильность, заходы в отбор, `maxn`, оборот `turn`, `compose`, `compose_x` и `empty` в [0; 1]); сумма весов не больше 1 (плеча нет), вес одной
    бумаги не больше 50 %, число бумаг на местах не больше числа мест; `cel/bear_krug35.json` — непустой отсортированный список дат."""
    st = DOC35.load_json(R35.VOL35)
    bad = [f"cel/vol_krug35.json: нет статистики у {p.name}" for p in pts if p.name not in st or "sel_runs" not in st[p.name] or "maxn" not in st[p.name]]
    bad += [f"cel/vol_krug35.json: {p.name}: одновременно {st[p.name]['maxn']} бумаг при {p.o('top')} местах" for p in pts if p.name in st and st[p.name].get("maxn", 0) > p.o("top")]
    bad += [f"cel/vol_krug35.json: {p.name}: нет оборота отбора, состава мест или пустых мест в [0; 1]" for p in pts
            if p.name in st and not all(0 <= st[p.name].get(k, -1) <= 1 for k in ("turn", "compose", "compose_x", "empty"))]
    bad += [f"cel/vol_krug35.json: {n}: сумма весов {v['wsum']:.4f} > 1 или вес бумаги {v['wmax']:.4f} > {CAP:.2f}" for n, v in st.items() if v["wsum"] > 1 + TOL or v["wmax"] > CAP + TOL]
    days = DOC35.load_json(R35.BEAR35).get("days", [])
    return bad + ([] if days and days == sorted(set(days)) else ["cel/bear_krug35.json: нет списка дат или он не отсортирован"])


def check_doc35(df):
    if not DOC35.DOC35.exists():
        return ["CEL_KRUG35.md нет"]
    return [] if DOC35.DOC35.read_text(encoding="utf-8") == DOC35.build(df) else ["CEL_KRUG35.md не совпадает с пересборкой из реестра"]


def doc35_all():
    """`--doc`: документ круга 35 из полного реестра (None — круг 35 не посчитан); недостающие ряды досчитываются."""
    df = R.read_reestr_all()
    if not (df["krug"] == 35).any():
        return None
    try:
        text = DOC35.build(df)
    except FileNotFoundError:
        mk, _ = C7.market7()
        save_series35(R9.Bundle(mk), df)
        text = DOC35.build(df)
    DOC35.DOC35.write_text(text, encoding="utf-8")
    return "CEL_KRUG35.md пересобран"


def check35(df_all=None):
    """Все проверки круга 35 для `--check` (реестр и документ); нет строк круга 35 — пусто."""
    df_all = R.read_reestr_all() if df_all is None else df_all
    d_prev, d35 = R35.split35(df_all)
    if not len(d35):
        return []
    bad = check_reestr35(d_prev, d35)
    return bad + (check_doc35(df_all) if not bad else [])


def check_late():
    """Проверки кругов 9–35 (реестр, документ) для `--check`."""
    return C34.check_late() + check35()


def doc_late():
    """Пересборка документов кругов 9–35 для `--doc`: сообщения о том, что пересобрано."""
    return C34.doc_late() + [m for m in (doc35_all(),) if m]
