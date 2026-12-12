"""Т-009, Л43: команды круга 15 для `cel.py` — `--run krug15` (семейства JA…JE на разработке ≤ 30.12.2021, дозапись в реестр (прежние строки не меняются), ряды кандидатов, отпавших, S3f, S4u и их основ,
`cel/vol_krug15.json`, CEL_KRUG15.md), пересборка документа (`--doc`), проверка реестра круга 15 (`--check`). Ворота не открываются; бары, индекс и дивиденды позже 30.12.2021 не читаются.
Здесь же сводные вызовы кругов 9–15 для `cel.py` (`check_late`, `doc_late`)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_cmd7 as C7  # noqa: E402
import cel_cmd14 as C14  # noqa: E402
import cel_doc15 as DOC15  # noqa: E402
import cel_grid15 as G15  # noqa: E402
import cel_metr as M  # noqa: E402
import cel_run as R  # noqa: E402
import cel_run9 as R9  # noqa: E402
import cel_run13 as R13  # noqa: E402
import cel_run15 as R15  # noqa: E402
import cel_vorota as V  # noqa: E402
import cel_wrt as W  # noqa: E402

TOL = 1e-9


def cmd_run15():
    df0 = R.read_reestr_all() if R.REESTR.exists() else None
    d_prev, d15 = R15.split15(df0) if df0 is not None else (None, None)
    if d_prev is None or "ret_k" not in df0 or not (d_prev["krug"] == 14).any():
        raise SystemExit("--run krug15: нужен реестр кругов 1–14 со столбцами ret_k, tpy_k, mera_k, K_k")
    if len(d15):
        raise SystemExit(f"{R.REESTR}: круг 15 уже записан ({len(d15)} точек); реестр только дополняется")
    mk, rate = C7.market7()
    bundle = R9.Bundle(mk)
    df15, stats = R15.run_krug15(bundle, rate, d_prev)
    R9.append_reestr9(df15)
    R15.VOL15.write_text(json.dumps(stats, ensure_ascii=False, indent=1, sort_keys=True), encoding="utf-8")
    df = R.read_reestr_all()
    save_series15(bundle, df)
    DOC15.DOC15.write_text(DOC15.build(df), encoding="utf-8")
    named, dropped, _, none, rep = DOC15.select15(df, V.opened_pairs(15))
    print(f"посчитано {len(df15)} строк круга 15; допущено {int(df15['admitted'].sum())}; названо: {named}; отпали: {[(a, c) for a, c, *_ in dropped]}; без кандидата: {none}; представлено главным: {rep}")


def ensure_series(bundle, df):
    """Функция: досчитать и сохранить ряд точки (реестр — `cel/<имя>/`), если его нет."""
    pts, names = G15.all_by_name15(), DOC15.own_names(df)

    def ensure(n):
        p = DOC15.series_path(n, names)
        if not p.exists():
            wc, wn = R13.wides13(bundle, pts[n])
            R.save_series(p, wc, wn)
    return ensure


def save_series15(bundle, df):
    """Ряды кандидатов, отпавших, S3f, S4u и их основ без дивидендов (существующие не пересчитываются)."""
    ensure = ensure_series(bundle, df)
    named, dropped, _, _, _ = DOC15.select15(df, V.opened_pairs(15), ensure=ensure)
    by = df.set_index("name", drop=False)
    for n in list(named.values()) + [a for a, *_ in dropped] + [G15.S3_FIXED, G15.S4U]:
        ensure(n)
        ensure(by.loc[n, "base"])


def check_reestr15(d_prev, d15):
    """Круг 15: имена и порядок — как в сетке, номера подряд, K и K_t по соседям решётки, мера, mera_t, допуск, семейство, база, веса, dd_port, круг 15, стратегия, статистика весов (плеча нет)."""
    pts = G15.krug15()
    if list(d15["name"]) != [p.name for p in pts] or list(d15["num"]) != list(range(len(d_prev) + 1, len(d_prev) + len(d15) + 1)):
        return ["реестр круга 15: имена или номера не равны сетке круга 15"]
    bad = []
    for col, key in (("K", "mera"), ("K_t", "mera_t")):
        m = {**dict(zip(d_prev["name"], d_prev[key])), **dict(zip(d15["name"], d15[key]))}
        k = {n: sum([m[n]] + [m[x] for x in G15.neighbours_names(n)]) / (1 + len(G15.neighbours_names(n))) for n in d15["name"]}
        if max(abs(d15[col] - d15["name"].map(k))) > TOL:
            bad.append(f"реестр круга 15: {col} не совпадает с пересчётом по соседям")
    if max(abs(d15["mera"] - d15[["lag_sharpe", "lag_ret", "lag_dd", "lag_wr"]].max(axis=1))) > TOL:
        bad.append("реестр круга 15: мера не равна наибольшему из четырёх отставаний")
    if max(abs(d15["mera_t"] - d15[["lag_sharpe", "lag_ret", "lag_dd", "lag_wr_t"]].max(axis=1))) > TOL:
        bad.append("реестр круга 15: mera_t не равна наибольшему из четырёх отставаний с lag_wr_t")
    if max(abs(d15["lag_wr_t"] - d15.apply(lambda r: W.lag_wr_t(r["strat"], r["wr_t"]), axis=1))) > TOL:
        bad.append("реестр круга 15: lag_wr_t не совпадает с пересчётом по wr_t")
    if list(d15["admitted"]) != [M.admitted(r.sharpe, r.sharpe_h1, r.sharpe_h2, r.sharpe_next) for r in d15.itertuples()]:
        bad.append("реестр круга 15: допуск не совпадает с пересчётом")
    if [list(d15[c]) for c in ("fam", "base", "wts", "strat")] != [[getattr(p, c) for p in pts] for c in ("fam", "base", "wts", "strat")]:
        bad.append("реестр круга 15: семейство, база, веса или стратегия не совпадают с сеткой")
    if d15["dd_port"].isna().any() or (d15["krug"] != 15).any():
        bad.append("реестр круга 15: dd_port не задан или круг не 15")
    return bad + check_stats15(pts)


def check_stats15(pts):
    """`cel/vol_krug15.json`: у каждой точки есть статистика; сумма весов не больше 1 (плеча нет)."""
    st = DOC15.load_json(R15.VOL15)
    bad = [f"cel/vol_krug15.json: нет статистики у {p.name}" for p in pts if p.name not in st]
    return bad + [f"cel/vol_krug15.json: {n}: сумма весов {v['wsum']:.4f} > 1 или вес бумаги {v['wmax']:.4f} > 1" for n, v in st.items() if v["wsum"] > 1 + TOL or v["wmax"] > 1 + TOL]


def check_doc15(df):
    if not DOC15.DOC15.exists():
        return ["CEL_KRUG15.md нет"]
    return [] if DOC15.DOC15.read_text(encoding="utf-8") == DOC15.build(df) else ["CEL_KRUG15.md не совпадает с пересборкой из реестра"]


def doc15_all():
    """`--doc`: документ круга 15 из полного реестра (None — круг 15 не посчитан); недостающие ряды досчитываются."""
    df = R.read_reestr_all()
    if not (df["krug"] == 15).any():
        return None
    try:
        text = DOC15.build(df)
    except FileNotFoundError:
        mk, _ = C7.market7()
        save_series15(R9.Bundle(mk), df)
        text = DOC15.build(df)
    DOC15.DOC15.write_text(text, encoding="utf-8")
    return "CEL_KRUG15.md пересобран"


def check15(df_all=None):
    """Все проверки круга 15 для `--check` (реестр и документ); нет строк круга 15 — пусто."""
    df_all = R.read_reestr_all() if df_all is None else df_all
    d_prev, d15 = R15.split15(df_all)
    if not len(d15):
        return []
    bad = check_reestr15(d_prev, d15)
    return bad + (check_doc15(df_all) if not bad else [])


def check_late():
    """Проверки кругов 9–15 (реестр, документ) для `--check`."""
    return C14.check_late() + check15()


def doc_late():
    """Пересборка документов кругов 9–15 для `--doc`: сообщения о том, что пересобрано."""
    return C14.doc_late() + [m for m in (doc15_all(),) if m]
