"""Т-009, Л64: команды круга 32 для `cel.py` — `--run krug32` (семейства B2A, B2B, B2C — карточка BA, BB, BC; только S4, на разработке ≤ 30.12.2021, дозапись в реестр (прежние строки не меняются), ряды узлов,
кандидатов, отпавших и основ, `cel/vol_krug32.json`, CEL_KRUG32.md), пересборка документа (`--doc`), проверка реестра круга 32 (`--check`). Ворота не открываются; бары, индекс, ставка и дивиденды позже 30.12.2021 не
читаются. Здесь же сводные вызовы кругов 9–32 для `cel.py` (`check_late`, `doc_late`); проверки реестра — как у круга 31 (`cel_cmd31`)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_cmd7 as C7  # noqa: E402
import cel_cmd31 as C31  # noqa: E402
import cel_doc32 as DOC32  # noqa: E402
import cel_grid32 as G32  # noqa: E402
import cel_metr as M  # noqa: E402
import cel_run as R  # noqa: E402
import cel_run9 as R9  # noqa: E402
import cel_run13 as R13  # noqa: E402
import cel_run32 as R32  # noqa: E402
import cel_vorota as V  # noqa: E402
import cel_wrt as W  # noqa: E402

TOL, CAP = C31.TOL, C31.CAP                                                       # вес одной бумаги не больше 50 % капитала (`wS50`); плеча нет: сумма весов ≤ 1


def cmd_run32():
    df0 = R.read_reestr_all() if R.REESTR.exists() else None
    d_prev, d32 = R32.split32(df0) if df0 is not None else (None, None)
    if d_prev is None or "ret_k" not in df0 or not (d_prev["krug"] == 31).any():
        raise SystemExit("--run krug32: нужен реестр кругов 1–31 со столбцами ret_k, tpy_k, mera_k, K_k")
    if len(d32):
        raise SystemExit(f"{R.REESTR}: круг 32 уже записан ({len(d32)} точек); реестр только дополняется")
    mk, rate = C7.market7()
    bundle = R9.Bundle(mk)
    df32, stats = R32.run_krug32(bundle, rate, d_prev)
    R9.append_reestr9(df32)
    R32.VOL32.write_text(json.dumps(stats, ensure_ascii=False, indent=1, sort_keys=True), encoding="utf-8")
    df = R.read_reestr_all()
    save_series32(bundle, df)
    DOC32.DOC32.write_text(DOC32.build(df), encoding="utf-8")
    named, dropped, _, none = DOC32.select32(df, V.opened_pairs(32))
    print(f"посчитано {len(df32)} строк круга 32; допущено {int(df32['admitted'].sum())}; названо: {named}; отпали: {[(a, c) for a, c, *_ in dropped]}; без кандидата: {none}")


def ensure_series(bundle, df):
    """Функция: досчитать и сохранить ряд точки (реестр — `cel/<имя>/`), если его нет."""
    pts, names = G32.all_by_name32(), DOC32.own_names(df)

    def ensure(n):
        p = DOC32.series_path(n, names)
        if not p.exists():
            wc, wn = R13.wides13(bundle, pts[n])
            R.save_series(p, wc, wn)
    return ensure


def save_series32(bundle, df):
    """Ряды узлов семейств, кандидатов, отпавших и основ без дивидендов кандидатов (существующие не пересчитываются); S4w, S4x и ряды открытых точек — уже сохранены."""
    ensure = ensure_series(bundle, df)
    named, dropped, _, _ = DOC32.select32(df, V.opened_pairs(32), ensure=ensure)
    by = df.set_index("name", drop=False)
    for n in [x for f in G32.FAMILY_RU32 for x in G32.family_nodes(f)]:
        ensure(n)
    for n in list(named.values()) + [a for a, *_ in dropped]:
        ensure(n)
        ensure(by.loc[n, "base"])


def check_reestr32(d_prev, d32):
    """Круг 32: имена и порядок — как в сетке, номера подряд, K и K_t по соседям решётки, мера, mera_t, допуск, семейство, база, веса, dd_port, круг 32, стратегия."""
    pts = G32.krug32()
    if list(d32["name"]) != [p.name for p in pts] or list(d32["num"]) != list(range(len(d_prev) + 1, len(d_prev) + len(d32) + 1)):
        return ["реестр круга 32: имена или номера не равны сетке круга 32"]
    bad = []
    for col, key in (("K", "mera"), ("K_t", "mera_t")):
        m = {**dict(zip(d_prev["name"], d_prev[key])), **dict(zip(d32["name"], d32[key]))}
        k = {n: sum([m[n]] + [m[x] for x in G32.neighbours_names(n)]) / (1 + len(G32.neighbours_names(n))) for n in d32["name"]}
        if max(abs(d32[col] - d32["name"].map(k))) > TOL:
            bad.append(f"реестр круга 32: {col} не совпадает с пересчётом по соседям")
    if max(abs(d32["mera"] - d32[["lag_sharpe", "lag_ret", "lag_dd", "lag_wr"]].max(axis=1))) > TOL:
        bad.append("реестр круга 32: мера не равна наибольшему из четырёх отставаний")
    if max(abs(d32["mera_t"] - d32[["lag_sharpe", "lag_ret", "lag_dd", "lag_wr_t"]].max(axis=1))) > TOL:
        bad.append("реестр круга 32: mera_t не равна наибольшему из четырёх отставаний с lag_wr_t")
    if max(abs(d32["lag_wr_t"] - d32.apply(lambda r: W.lag_wr_t(r["strat"], r["wr_t"]), axis=1))) > TOL:
        bad.append("реестр круга 32: lag_wr_t не совпадает с пересчётом по wr_t")
    if list(d32["admitted"]) != [M.admitted(r.sharpe, r.sharpe_h1, r.sharpe_h2, r.sharpe_next) for r in d32.itertuples()]:
        bad.append("реестр круга 32: допуск не совпадает с пересчётом")
    if [list(d32[c]) for c in ("fam", "base", "wts", "strat")] != [[getattr(p, c) for p in pts] for c in ("fam", "base", "wts", "strat")]:
        bad.append("реестр круга 32: семейство, база, веса или стратегия не совпадают с сеткой")
    if d32["dd_port"].isna().any() or (d32["krug"] != 32).any():
        bad.append("реестр круга 32: dd_port не задан или круг не 32")
    return bad + check_stats32(pts)


def check_stats32(pts):
    """`cel/vol_krug32.json`: у каждой точки есть статистика (веса, волатильность, заходы в отбор, `maxn`, оборот `turn`, `compose`, `compose_x` и `empty` в [0; 1]); сумма весов не больше 1 (плеча нет), вес одной
    бумаги не больше 50 %, число бумаг на местах не больше числа мест; у `xwK` есть `xw` (пересмотры и исключения не больше K за пересмотр)."""
    st = DOC32.load_json(R32.VOL32)
    bad = [f"cel/vol_krug32.json: нет статистики у {p.name}" for p in pts if p.name not in st or "sel_runs" not in st[p.name] or "maxn" not in st[p.name]]
    bad += [f"cel/vol_krug32.json: {p.name}: одновременно {st[p.name]['maxn']} бумаг при {p.o('top')} местах" for p in pts if p.name in st and st[p.name].get("maxn", 0) > p.o("top")]
    bad += [f"cel/vol_krug32.json: {p.name}: нет оборота отбора, состава мест или пустых мест в [0; 1]" for p in pts
            if p.name in st and not all(0 <= st[p.name].get(k, -1) <= 1 for k in ("turn", "compose", "compose_x", "empty"))]
    bad += [f"cel/vol_krug32.json: {n}: сумма весов {v['wsum']:.4f} > 1 или вес бумаги {v['wmax']:.4f} > {CAP:.2f}" for n, v in st.items() if v["wsum"] > 1 + TOL or v["wmax"] > CAP + TOL]
    for p in pts:
        x = st.get(p.name, {}).get("xw")
        if p.xw and (x is None or x["reviews"] <= 0 or sum(x["counts"].values()) > p.xw * x["reviews"]):
            bad.append(f"cel/vol_krug32.json: {p.name}: нет или неверна статистика исключений")
    return bad


def check_doc32(df):
    if not DOC32.DOC32.exists():
        return ["CEL_KRUG32.md нет"]
    return [] if DOC32.DOC32.read_text(encoding="utf-8") == DOC32.build(df) else ["CEL_KRUG32.md не совпадает с пересборкой из реестра"]


def doc32_all():
    """`--doc`: документ круга 32 из полного реестра (None — круг 32 не посчитан); недостающие ряды досчитываются."""
    df = R.read_reestr_all()
    if not (df["krug"] == 32).any():
        return None
    try:
        text = DOC32.build(df)
    except FileNotFoundError:
        mk, _ = C7.market7()
        save_series32(R9.Bundle(mk), df)
        text = DOC32.build(df)
    DOC32.DOC32.write_text(text, encoding="utf-8")
    return "CEL_KRUG32.md пересобран"


def check32(df_all=None):
    """Все проверки круга 32 для `--check` (реестр и документ); нет строк круга 32 — пусто."""
    df_all = R.read_reestr_all() if df_all is None else df_all
    d_prev, d32 = R32.split32(df_all)
    if not len(d32):
        return []
    bad = check_reestr32(d_prev, d32)
    return bad + (check_doc32(df_all) if not bad else [])


def check_late():
    """Проверки кругов 9–32 (реестр, документ) для `--check`."""
    return C31.check_late() + check32()


def doc_late():
    """Пересборка документов кругов 9–32 для `--doc`: сообщения о том, что пересобрано."""
    return C31.doc_late() + [m for m in (doc32_all(),) if m]
