"""Т-009, Л41: команды круга 13 для `cel.py` — `--run krug13` (семейства GA…GE на разработке ≤ 30.12.2021, дозапись в реестр (прежние строки не меняются), ряды кандидатов, основ и открытых точек для проверки
совпадения рядов, `cel/vol_krug13.json`, CEL_KRUG13.md), пересборка документа (`--doc`), проверка реестра круга 13 (`--check`). Ворота не открываются; бары, индекс и дивиденды позже 30.12.2021 не читаются.
Здесь же сводные вызовы кругов 9–13 для `cel.py` (`check_late`, `doc_late`)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_cmd7 as C7  # noqa: E402
import cel_cmd12 as C12  # noqa: E402
import cel_dannye13 as D13  # noqa: E402
import cel_doc13 as DOC13  # noqa: E402
import cel_grid13 as G13  # noqa: E402
import cel_metr as M  # noqa: E402
import cel_run as R  # noqa: E402
import cel_run9 as R9  # noqa: E402
import cel_run13 as R13  # noqa: E402
import cel_vorota as V  # noqa: E402
import cel_wrt as W  # noqa: E402

TOL = 1e-9


def market13():
    """Рынок разработки с дневными high, low IMOEX (для `mxSTp`): ряд режется при чтении, закрытие сверяется с рядом рынка."""
    mk, rate = C7.market7()
    D13.attach_idx_hl(mk)
    D13.idx_flag_close(mk)
    return mk, rate


def cmd_run13():
    df0 = R.read_reestr_all() if R.REESTR.exists() else None
    d_prev, d13 = R13.split13(df0) if df0 is not None else (None, None)
    if d_prev is None or "ret_k" not in df0 or not (d_prev["krug"] == 12).any():
        raise SystemExit("--run krug13: нужен реестр кругов 1–12 со столбцами ret_k, tpy_k, mera_k, K_k")
    if len(d13):
        raise SystemExit(f"{R.REESTR}: круг 13 уже записан ({len(d13)} точек); реестр только дополняется")
    mk, rate = market13()
    bundle = R9.Bundle(mk)
    df13, stats = R13.run_krug13(bundle, rate, d_prev)
    R9.append_reestr9(df13)
    R13.VOL13.write_text(json.dumps(stats, ensure_ascii=False, indent=1, sort_keys=True), encoding="utf-8")
    df = R.read_reestr_all()
    save_series13(bundle, df)
    DOC13.DOC13.write_text(DOC13.build(df), encoding="utf-8")
    nm, dropped = DOC13.select13(df, V.opened_pairs(13))
    print(f"посчитано {len(df13)} строк круга 13; допущено {int(df13['admitted'].sum())}; названо: {nm}; отпали: {[(a, c) for a, _, c in dropped]}")


def ensure_series(bundle, df):
    """Функция: досчитать и сохранить ряд точки (реестр — `cel/<имя>/`, открытая точка без строки реестра — `cel/otkr_razrabotka/<имя>/`), если его нет."""
    pts, names = G13.all_by_name13(), DOC13.own_names(df)

    def ensure(n):
        p = DOC13.series_path(n, names)
        if not p.exists():
            wc, wn = R13.wides13(bundle, pts[n])
            R.save_series(p, wc, wn)
    return ensure


def save_series13(bundle, df):
    """Ряды кандидатов, отпавших, S3f, точек сравнения и их основ без дивидендов; ряды открытых точек, нужные для сверки (существующие не пересчитываются)."""
    ensure = ensure_series(bundle, df)
    named, dropped = DOC13.select13(df, V.opened_pairs(13), ensure=ensure)
    by = df.set_index("name", drop=False)
    for n in list(named.values()) + [a for a, _, _ in dropped] + [G13.S3_FIXED, *G13.REF13]:
        ensure(n)
        ensure(by.loc[n, "base"])


def check_reestr13(d_prev, d13):
    """Круг 13: имена и порядок — как в сетке, номера подряд, K и K_t по соседям решётки, мера, mera_t, допуск, семейство, база, веса, dd_port, круг 13, стратегия, статистика весов (плеча нет)."""
    pts = G13.krug13()
    if list(d13["name"]) != [p.name for p in pts] or list(d13["num"]) != list(range(len(d_prev) + 1, len(d_prev) + len(d13) + 1)):
        return ["реестр круга 13: имена или номера не равны сетке круга 13"]
    bad = []
    for col, key in (("K", "mera"), ("K_t", "mera_t")):
        m = {**dict(zip(d_prev["name"], d_prev[key])), **dict(zip(d13["name"], d13[key]))}
        k = {n: sum([m[n]] + [m[x] for x in G13.neighbours_names(n)]) / (1 + len(G13.neighbours_names(n))) for n in d13["name"]}
        if max(abs(d13[col] - d13["name"].map(k))) > TOL:
            bad.append(f"реестр круга 13: {col} не совпадает с пересчётом по соседям")
    if max(abs(d13["mera"] - d13[["lag_sharpe", "lag_ret", "lag_dd", "lag_wr"]].max(axis=1))) > TOL:
        bad.append("реестр круга 13: мера не равна наибольшему из четырёх отставаний")
    if max(abs(d13["mera_t"] - d13[["lag_sharpe", "lag_ret", "lag_dd", "lag_wr_t"]].max(axis=1))) > TOL:
        bad.append("реестр круга 13: mera_t не равна наибольшему из четырёх отставаний с lag_wr_t")
    if max(abs(d13["lag_wr_t"] - d13.apply(lambda r: W.lag_wr_t(r["strat"], r["wr_t"]), axis=1))) > TOL:
        bad.append("реестр круга 13: lag_wr_t не совпадает с пересчётом по wr_t")
    if list(d13["admitted"]) != [M.admitted(r.sharpe, r.sharpe_h1, r.sharpe_h2, r.sharpe_next) for r in d13.itertuples()]:
        bad.append("реестр круга 13: допуск не совпадает с пересчётом")
    if [list(d13[c]) for c in ("fam", "base", "wts", "strat")] != [[getattr(p, c) for p in pts] for c in ("fam", "base", "wts", "strat")]:
        bad.append("реестр круга 13: семейство, база, веса или стратегия не совпадают с сеткой")
    if d13["dd_port"].isna().any() or (d13["krug"] != 13).any():
        bad.append("реестр круга 13: dd_port не задан или круг не 13")
    return bad + check_stats13(pts)


def check_stats13(pts):
    """`cel/vol_krug13.json`: у каждой точки есть статистика; сумма весов не больше 1 (плеча нет)."""
    st = DOC13.load_stats()
    bad = [f"cel/vol_krug13.json: нет статистики у {p.name}" for p in pts if p.name not in st]
    return bad + [f"cel/vol_krug13.json: {n}: сумма весов {v['wsum']:.4f} > 1 или вес бумаги {v['wmax']:.4f} > 1" for n, v in st.items() if v["wsum"] > 1 + TOL or v["wmax"] > 1 + TOL]


def check_doc13(df):
    if not DOC13.DOC13.exists():
        return ["CEL_KRUG13.md нет"]
    return [] if DOC13.DOC13.read_text(encoding="utf-8") == DOC13.build(df) else ["CEL_KRUG13.md не совпадает с пересборкой из реестра"]


def doc13_all():
    """`--doc`: документ круга 13 из полного реестра (None — круг 13 не посчитан); недостающие ряды досчитываются."""
    df = R.read_reestr_all()
    if not (df["krug"] == 13).any():
        return None
    try:
        text = DOC13.build(df)
    except FileNotFoundError:
        mk, _ = market13()
        save_series13(R9.Bundle(mk), df)
        text = DOC13.build(df)
    DOC13.DOC13.write_text(text, encoding="utf-8")
    return "CEL_KRUG13.md пересобран"


def check13(df_all=None):
    """Все проверки круга 13 для `--check` (реестр и документ); нет строк круга 13 — пусто."""
    df_all = R.read_reestr_all() if df_all is None else df_all
    d_prev, d13 = R13.split13(df_all)
    if not len(d13):
        return []
    bad = check_reestr13(d_prev, d13)
    return bad + (check_doc13(df_all) if not bad else [])


def check_late():
    """Проверки кругов 9–13 (реестр, документ) для `--check`."""
    return C12.check_late() + check13()


def doc_late():
    """Пересборка документов кругов 9–13 для `--doc`: сообщения о том, что пересобрано."""
    return C12.doc_late() + [m for m in (doc13_all(),) if m]
