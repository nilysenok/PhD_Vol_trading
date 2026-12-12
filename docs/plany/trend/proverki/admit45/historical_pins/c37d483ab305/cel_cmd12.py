"""Т-008, Л38: команды круга 12 для `cel.py` — `--run krug12` (семейства FA…FE на разработке ≤ 30.12.2021, дозапись в реестр (прежние строки не меняются), ряды кандидатов, основ и открытых точек для
проверки совпадения рядов, `cel/vol_krug12.json`, CEL_KRUG12.md), пересборка документа (`--doc`), проверка реестра круга 12 (`--check`). Ворота не открываются; бары, индекс и дивиденды позже 30.12.2021
не читаются. Здесь же сводные вызовы кругов 9–12 для `cel.py` (`check_late`, `doc_late`)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_cmd7 as C7  # noqa: E402
import cel_cmd9 as C9  # noqa: E402
import cel_cmd10 as C10  # noqa: E402
import cel_cmd11 as C11  # noqa: E402
import cel_doc12 as DOC12  # noqa: E402
import cel_grid12 as G12  # noqa: E402
import cel_metr as M  # noqa: E402
import cel_run as R  # noqa: E402
import cel_run9 as R9  # noqa: E402
import cel_run12 as R12  # noqa: E402
import cel_vorota as V  # noqa: E402
import cel_wrt as W  # noqa: E402

TOL = 1e-9


def cmd_run12():
    df0 = R.read_reestr_all() if R.REESTR.exists() else None
    d_prev, d12 = R12.split12(df0) if df0 is not None else (None, None)
    if d_prev is None or "ret_k" not in df0:
        raise SystemExit("--run krug12: нужен реестр кругов 1–11 со столбцами ret_k, tpy_k, mera_k, K_k")
    if len(d12):
        raise SystemExit(f"{R.REESTR}: круг 12 уже записан ({len(d12)} точек); реестр только дополняется")
    mk, rate = C7.market7()
    bundle = R9.Bundle(mk)
    df12, stats = R12.run_krug12(bundle, rate, d_prev)
    R9.append_reestr9(df12)
    R12.VOL12.write_text(json.dumps(stats, ensure_ascii=False, indent=1, sort_keys=True), encoding="utf-8")
    df = R.read_reestr_all()
    save_series12(bundle, df)
    DOC12.DOC12.write_text(DOC12.build(df), encoding="utf-8")
    nm, dropped = DOC12.select12(df, [p[1] for p in V.opened_pairs(12)])
    print(f"посчитано {len(df12)} строк круга 12; допущено {int(df12['admitted'].sum())}; названо: {nm}; отпали: {[(a, c) for a, _, c in dropped]}")


def ensure_series(bundle, df):
    """Функция: досчитать и сохранить ряд точки (реестр — `cel/<имя>/`, открытая точка без строки реестра — `cel/otkr_razrabotka/<имя>/`), если его нет."""
    pts, names = G12.all_by_name12(), DOC12.own_names(df)

    def ensure(n):
        p = DOC12.series_path(n, names)
        if not p.exists():
            wc, wn = R12.wides12(bundle, pts[n])
            R.save_series(p, wc, wn)
    return ensure


def save_series12(bundle, df):
    """Ряды кандидатов, отпавших, точки сравнения и их основ без дивидендов; ряды открытых S4, нужные для сверки (существующие не пересчитываются)."""
    ensure = ensure_series(bundle, df)
    named, dropped = DOC12.select12(df, [p[1] for p in V.opened_pairs(12)], ensure=ensure)
    by = df.set_index("name", drop=False)
    for n in list(named.values()) + [a for a, _, _ in dropped] + [G12.REF12]:
        ensure(n)
        ensure(by.loc[n, "base"])


def check_reestr12(d_prev, d12):
    """Круг 12: имена и порядок — как в сетке, номера подряд, K и K_t по соседям решётки, мера, mera_t, допуск, семейство, база, веса, dd_port, круг 12, S4, статистика весов (плеча нет)."""
    pts = G12.krug12()
    if list(d12["name"]) != [p.name for p in pts] or list(d12["num"]) != list(range(len(d_prev) + 1, len(d_prev) + len(d12) + 1)):
        return ["реестр круга 12: имена или номера не равны сетке круга 12"]
    bad = []
    for col, key in (("K", "mera"), ("K_t", "mera_t")):
        m = {**dict(zip(d_prev["name"], d_prev[key])), **dict(zip(d12["name"], d12[key]))}
        k = {n: sum([m[n]] + [m[x] for x in G12.neighbours_names(n)]) / (1 + len(G12.neighbours_names(n))) for n in d12["name"]}
        if max(abs(d12[col] - d12["name"].map(k))) > TOL:
            bad.append(f"реестр круга 12: {col} не совпадает с пересчётом по соседям")
    if max(abs(d12["mera"] - d12[["lag_sharpe", "lag_ret", "lag_dd", "lag_wr"]].max(axis=1))) > TOL:
        bad.append("реестр круга 12: мера не равна наибольшему из четырёх отставаний")
    if max(abs(d12["mera_t"] - d12[["lag_sharpe", "lag_ret", "lag_dd", "lag_wr_t"]].max(axis=1))) > TOL:
        bad.append("реестр круга 12: mera_t не равна наибольшему из четырёх отставаний с lag_wr_t")
    if max(abs(d12["lag_wr_t"] - d12.apply(lambda r: W.lag_wr_t(r["strat"], r["wr_t"]), axis=1))) > TOL:
        bad.append("реестр круга 12: lag_wr_t не совпадает с пересчётом по wr_t")
    if list(d12["admitted"]) != [M.admitted(r.sharpe, r.sharpe_h1, r.sharpe_h2, r.sharpe_next) for r in d12.itertuples()]:
        bad.append("реестр круга 12: допуск не совпадает с пересчётом")
    if [list(d12[c]) for c in ("fam", "base", "wts")] != [[getattr(p, c) for p in pts] for c in ("fam", "base", "wts")]:
        bad.append("реестр круга 12: семейство, база или веса не совпадают с сеткой")
    if d12["dd_port"].isna().any() or (d12["krug"] != 12).any() or (d12["strat"] != "S4").any():
        bad.append("реестр круга 12: dd_port не задан, круг не 12 или стратегия не S4")
    return bad + check_stats12(pts)


def check_stats12(pts):
    """`cel/vol_krug12.json`: у каждой точки есть статистика; сумма весов не больше 1 (плеча нет); у `wS50` вес одной бумаги не больше 50 %."""
    st = DOC12.load_stats()
    bad = [f"cel/vol_krug12.json: нет статистики у {p.name}" for p in pts if p.name not in st]
    bad += [f"cel/vol_krug12.json: {n}: сумма весов {v['wsum']:.4f} > 1 или вес бумаги {v['wmax']:.4f} > 1" for n, v in st.items() if v["wsum"] > 1 + TOL or v["wmax"] > 1 + TOL]
    bad += [f"cel/vol_krug12.json: {p.name}: вес бумаги {st[p.name]['wmax']:.4f} > 50 %" for p in pts if getattr(p, "wm", "") == "S50" and p.name in st and st[p.name]["wmax"] > 0.5 + TOL]
    return bad


def check_doc12(df):
    if not DOC12.DOC12.exists():
        return ["CEL_KRUG12.md нет"]
    return [] if DOC12.DOC12.read_text(encoding="utf-8") == DOC12.build(df) else ["CEL_KRUG12.md не совпадает с пересборкой из реестра"]


def doc12_all():
    """`--doc`: документ круга 12 из полного реестра (None — круг 12 не посчитан); недостающие ряды досчитываются."""
    df = R.read_reestr_all()
    if not (df["krug"] == 12).any():
        return None
    try:
        text = DOC12.build(df)
    except FileNotFoundError:
        mk, _ = C7.market7()
        save_series12(R9.Bundle(mk), df)
        text = DOC12.build(df)
    DOC12.DOC12.write_text(text, encoding="utf-8")
    return "CEL_KRUG12.md пересобран"


def check12(df_all=None):
    """Все проверки круга 12 для `--check` (реестр и документ); нет строк круга 12 — пусто."""
    df_all = R.read_reestr_all() if df_all is None else df_all
    d_prev, d12 = R12.split12(df_all)
    if not len(d12):
        return []
    bad = check_reestr12(d_prev, d12)
    return bad + (check_doc12(df_all) if not bad else [])


def check_late():
    """Проверки кругов 9–12 (реестр, документ) для `--check`."""
    return C9.check9() + C10.check10() + C11.check11() + check12()


def doc_late():
    """Пересборка документов кругов 9–12 для `--doc`: сообщения о том, что пересобрано."""
    return [m for m in (C9.doc9_all(), C10.doc10_all(), C11.doc11_all(), doc12_all()) if m]
