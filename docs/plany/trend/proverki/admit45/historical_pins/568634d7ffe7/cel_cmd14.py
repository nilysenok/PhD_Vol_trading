"""Т-009, Л42: команды круга 14 для `cel.py` — `--run krug14` (семейства HA…HG на разработке ≤ 30.12.2021, дозапись в реестр (прежние строки не меняются), ряды кандидатов, отпавших, S3f, точек сравнения и их основ,
`cel/vol_krug14.json`, `cel/pauzy_krug14.json`, CEL_KRUG14.md), пересборка документа (`--doc`), проверка реестра круга 14 (`--check`). Ворота не открываются; бары, индекс и дивиденды позже 30.12.2021 не читаются.
Здесь же сводные вызовы кругов 9–14 для `cel.py` (`check_late`, `doc_late`)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_cmd7 as C7  # noqa: E402
import cel_cmd13 as C13  # noqa: E402
import cel_doc14 as DOC14  # noqa: E402
import cel_grid14 as G14  # noqa: E402
import cel_metr as M  # noqa: E402
import cel_run as R  # noqa: E402
import cel_run9 as R9  # noqa: E402
import cel_run13 as R13  # noqa: E402
import cel_run14 as R14  # noqa: E402
import cel_vorota as V  # noqa: E402
import cel_wrt as W  # noqa: E402

TOL = 1e-9


def cmd_run14():
    df0 = R.read_reestr_all() if R.REESTR.exists() else None
    d_prev, d14 = R14.split14(df0) if df0 is not None else (None, None)
    if d_prev is None or "ret_k" not in df0 or not (d_prev["krug"] == 13).any():
        raise SystemExit("--run krug14: нужен реестр кругов 1–13 со столбцами ret_k, tpy_k, mera_k, K_k")
    if len(d14):
        raise SystemExit(f"{R.REESTR}: круг 14 уже записан ({len(d14)} точек); реестр только дополняется")
    mk, rate = C7.market7()
    bundle = R9.Bundle(mk)
    df14, stats = R14.run_krug14(bundle, rate, d_prev)
    R9.append_reestr9(df14)
    R14.VOL14.write_text(json.dumps(stats, ensure_ascii=False, indent=1, sort_keys=True), encoding="utf-8")
    R14.PAUSE14.write_text(json.dumps(R14.pause_counts(bundle), ensure_ascii=False, indent=1, sort_keys=True), encoding="utf-8")
    df = R.read_reestr_all()
    save_series14(bundle, df)
    DOC14.DOC14.write_text(DOC14.build(df), encoding="utf-8")
    named, dropped, _, none = DOC14.select14(df, V.opened_pairs(14))
    print(f"посчитано {len(df14)} строк круга 14; допущено {int(df14['admitted'].sum())}; названо: {named}; отпали: {[(a, c) for a, c, *_ in dropped]}; без кандидата: {none}")


def ensure_series(bundle, df):
    """Функция: досчитать и сохранить ряд точки (реестр — `cel/<имя>/`), если его нет."""
    pts, names = G14.all_by_name14(), DOC14.own_names(df)

    def ensure(n):
        p = DOC14.series_path(n, names)
        if not p.exists():
            wc, wn = R13.wides13(bundle, pts[n])
            R.save_series(p, wc, wn)
    return ensure


def save_series14(bundle, df):
    """Ряды кандидатов, отпавших, S3f, точек сравнения и их основ без дивидендов (существующие не пересчитываются)."""
    ensure = ensure_series(bundle, df)
    named, dropped, _, _ = DOC14.select14(df, V.opened_pairs(14), ensure=ensure)
    by = df.set_index("name", drop=False)
    for n in list(named.values()) + [a for a, *_ in dropped] + [G14.S3_FIXED, G14.S4B, G14.S4C]:
        ensure(n)
        ensure(by.loc[n, "base"])


def check_reestr14(d_prev, d14):
    """Круг 14: имена и порядок — как в сетке, номера подряд, K и K_t по соседям решётки, мера, mera_t, допуск, семейство, база, веса, dd_port, круг 14, стратегия, статистика весов (плеча нет)."""
    pts = G14.krug14()
    if list(d14["name"]) != [p.name for p in pts] or list(d14["num"]) != list(range(len(d_prev) + 1, len(d_prev) + len(d14) + 1)):
        return ["реестр круга 14: имена или номера не равны сетке круга 14"]
    bad = []
    for col, key in (("K", "mera"), ("K_t", "mera_t")):
        m = {**dict(zip(d_prev["name"], d_prev[key])), **dict(zip(d14["name"], d14[key]))}
        k = {n: sum([m[n]] + [m[x] for x in G14.neighbours_names(n)]) / (1 + len(G14.neighbours_names(n))) for n in d14["name"]}
        if max(abs(d14[col] - d14["name"].map(k))) > TOL:
            bad.append(f"реестр круга 14: {col} не совпадает с пересчётом по соседям")
    if max(abs(d14["mera"] - d14[["lag_sharpe", "lag_ret", "lag_dd", "lag_wr"]].max(axis=1))) > TOL:
        bad.append("реестр круга 14: мера не равна наибольшему из четырёх отставаний")
    if max(abs(d14["mera_t"] - d14[["lag_sharpe", "lag_ret", "lag_dd", "lag_wr_t"]].max(axis=1))) > TOL:
        bad.append("реестр круга 14: mera_t не равна наибольшему из четырёх отставаний с lag_wr_t")
    if max(abs(d14["lag_wr_t"] - d14.apply(lambda r: W.lag_wr_t(r["strat"], r["wr_t"]), axis=1))) > TOL:
        bad.append("реестр круга 14: lag_wr_t не совпадает с пересчётом по wr_t")
    if list(d14["admitted"]) != [M.admitted(r.sharpe, r.sharpe_h1, r.sharpe_h2, r.sharpe_next) for r in d14.itertuples()]:
        bad.append("реестр круга 14: допуск не совпадает с пересчётом")
    if [list(d14[c]) for c in ("fam", "base", "wts", "strat")] != [[getattr(p, c) for p in pts] for c in ("fam", "base", "wts", "strat")]:
        bad.append("реестр круга 14: семейство, база, веса или стратегия не совпадают с сеткой")
    if d14["dd_port"].isna().any() or (d14["krug"] != 14).any():
        bad.append("реестр круга 14: dd_port не задан или круг не 14")
    return bad + check_stats14(pts)


def check_stats14(pts):
    """`cel/vol_krug14.json`: у каждой точки есть статистика; сумма весов не больше 1 (плеча нет); `cel/pauzy_krug14.json`: у каждой точки HB есть счёт по годам."""
    st, pz = DOC14.load_json(R14.VOL14), DOC14.load_json(R14.PAUSE14)
    bad = [f"cel/vol_krug14.json: нет статистики у {p.name}" for p in pts if p.name not in st]
    bad += [f"cel/vol_krug14.json: {n}: сумма весов {v['wsum']:.4f} > 1 или вес бумаги {v['wmax']:.4f} > 1" for n, v in st.items() if v["wsum"] > 1 + TOL or v["wmax"] > 1 + TOL]
    return bad + [f"cel/pauzy_krug14.json: нет счёта у {n}" for n in G14.family_nodes("HB") if n not in pz]


def check_doc14(df):
    if not DOC14.DOC14.exists():
        return ["CEL_KRUG14.md нет"]
    return [] if DOC14.DOC14.read_text(encoding="utf-8") == DOC14.build(df) else ["CEL_KRUG14.md не совпадает с пересборкой из реестра"]


def doc14_all():
    """`--doc`: документ круга 14 из полного реестра (None — круг 14 не посчитан); недостающие ряды досчитываются."""
    df = R.read_reestr_all()
    if not (df["krug"] == 14).any():
        return None
    try:
        text = DOC14.build(df)
    except FileNotFoundError:
        mk, _ = C7.market7()
        save_series14(R9.Bundle(mk), df)
        text = DOC14.build(df)
    DOC14.DOC14.write_text(text, encoding="utf-8")
    return "CEL_KRUG14.md пересобран"


def check14(df_all=None):
    """Все проверки круга 14 для `--check` (реестр и документ); нет строк круга 14 — пусто."""
    df_all = R.read_reestr_all() if df_all is None else df_all
    d_prev, d14 = R14.split14(df_all)
    if not len(d14):
        return []
    bad = check_reestr14(d_prev, d14)
    return bad + (check_doc14(df_all) if not bad else [])


def check_late():
    """Проверки кругов 9–14 (реестр, документ) для `--check`."""
    return C13.check_late() + check14()


def doc_late():
    """Пересборка документов кругов 9–14 для `--doc`: сообщения о том, что пересобрано."""
    return C13.doc_late() + [m for m in (doc14_all(),) if m]
