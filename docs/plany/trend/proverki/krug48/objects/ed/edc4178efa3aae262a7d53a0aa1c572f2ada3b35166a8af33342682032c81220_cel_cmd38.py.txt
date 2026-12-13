"""Т-009, Л70: команды круга 38 для `cel.py` — `--run krug38` (семейства G7A, G7B, G7C — карточка GA, GB, GC; только S4, на разработке ≤ 30.12.2021, дозапись в реестр (прежние строки не меняются), ряды узлов,
кандидатов, отпавших и основ, `cel/vol_krug38.json`, CEL_KRUG38.md), пересборка документа (`--doc`), проверка реестра круга 38 (`--check`). Ворота не открываются; бары, индекс, ставка и дивиденды позже
30.12.2021 не читаются. Здесь же сводные вызовы кругов 9–38 для `cel.py` (`check_late`, `doc_late`); проверки реестра — как у круга 36 (`cel_cmd37`)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_cmd7 as C7  # noqa: E402
import cel_cmd37 as C37  # noqa: E402
import cel_doc38 as DOC38  # noqa: E402
import cel_grid38 as G38  # noqa: E402
import cel_metr as M  # noqa: E402
import cel_run as R  # noqa: E402
import cel_run9 as R9  # noqa: E402
import cel_run13 as R13  # noqa: E402
import cel_run38 as R38  # noqa: E402
import cel_vorota as V  # noqa: E402
import cel_wrt as W  # noqa: E402

TOL, CAP = C37.TOL, C37.CAP                                                       # вес одной бумаги не больше 50 % капитала (`wS50`); плеча нет: сумма весов ≤ 1

def validate_rows(df, previous):
    import numpy as np
    pts=G38.krug38()
    if len(df)!=22 or list(df['name'])!=[p.name for p in pts] or not df['name'].is_unique:
        raise ValueError('round38 names/count/order')
    if set(df['name'])&set(previous['name']): raise ValueError('round38 duplicate')
    if list(df['num'])!=list(range(len(previous)+1,len(previous)+23)): raise ValueError('round38 numbers')
    if not set(R9.COLS9)<=set(df): raise ValueError('round38 schema')
    for col in ('sharpe','ret_k','wr_t','mera_k','K_k','dd_port','sharpe_h1','sharpe_h2'):
        if not np.isfinite(df[col]).all(): raise ValueError('round38 nonfinite '+col)
    if list(df['fam'])!=[p.fam for p in pts] or (df['krug']!=38).any(): raise ValueError('round38 metadata')
    want=R38.add_k38(df,previous)
    for col in ('K','K_t'):
        if not np.allclose(df[col],want[col],atol=TOL,rtol=0): raise ValueError('round38 '+col)
    want=R9.add_kal9(want,previous)
    for col in ('ret_k','tpy_k','mera_k','K_k'):
        if not np.allclose(df[col],want[col],atol=TOL,rtol=0): raise ValueError('round38 '+col)
    bad=check_reestr38(previous,df,stats=False)
    if bad: raise ValueError('; '.join(bad))

def append38(df,path,snapshot):
    import fcntl
    import pandas as pd
    path=Path(path)
    with path.open('r+b') as handle:
        fcntl.flock(handle,fcntl.LOCK_EX)
        if handle.read()!=snapshot: raise ValueError('registry changed since snapshot')
        previous=pd.read_csv(path)
        validate_rows(df,previous)
        if not snapshot.endswith(b'\n'): raise ValueError('registry newline')
        payload=df[R9.COLS9].to_csv(header=False,index=False,float_format='%.10g').encode()
        handle.seek(0,2)
        handle.write(payload)

def verify_control(bundle):
    import numpy as np
    import cel_grid37 as G37
    from dataclasses import replace
    for n in (G38.CONTROL,G38.CONTROL[:-3]):
        pt=G37.all_by_name37()[n]
        probe=G38.P38(**{**{f.name:getattr(pt,f.name) for f in __import__('dataclasses').fields(G37.P37)},'wp_win':252,'wp_level_pct':50})
        got=R13.wides13(bundle,probe)
        saved=R.load_series(R.CEL/n/'daily.parquet')
        for a,b in zip(got,saved):
            ix=np.searchsorted(a.dates,b.dates)
            if not np.array_equal(a.dates[ix],b.dates) or a.scale!=b.scale: raise ValueError('control dates/scale')
            for key in ('P','G','C','E','M'):
                av,bv=getattr(a,key),getattr(b,key)
                if av is None or bv is None:
                    if av is not None or bv is not None: raise ValueError('control '+key)
                elif not np.array_equal(av[ix],bv,equal_nan=True): raise ValueError('control '+key)


def cmd_run38():
    snapshot = R.REESTR.read_bytes()
    df0 = R.read_reestr_all() if R.REESTR.exists() else None
    d_prev, d38 = R38.split38(df0) if df0 is not None else (None, None)
    if d_prev is None or "ret_k" not in df0 or not (d_prev["krug"] == 37).any():
        raise SystemExit("--run krug38: нужен реестр кругов 1–37 со столбцами ret_k, tpy_k, mera_k, K_k")
    if len(d38):
        raise SystemExit(f"{R.REESTR}: круг 38 уже записан ({len(d38)} точек); реестр только дополняется")
    if set(df0['name']) & {p.name for p in G38.krug38()}:
        raise SystemExit('round38 name collision; no writes')
    mk, rate = C7.market7()
    bundle = R9.Bundle(mk)
    verify_control(bundle)
    df38, stats = R38.run_krug38(bundle, rate, d_prev)
    append38(df38, R.REESTR, snapshot)
    R38.VOL38.write_text(json.dumps(stats, ensure_ascii=False, indent=1, sort_keys=True), encoding="utf-8")
    df = R.read_reestr_all()
    save_series38(bundle, df)
    DOC38.DOC38.write_text(DOC38.build(df), encoding="utf-8")
    named, dropped, _, none = DOC38.select38(df, V.opened_pairs(38))
    print(f"посчитано {len(df38)} строк круга 38; допущено {int(df38['admitted'].sum())}; названо: {named}; отпали: {[(a, c) for a, c, *_ in dropped]}; без кандидата: {none}")


def ensure_series(bundle, df):
    """Функция: досчитать и сохранить ряд точки (реестр — `cel/<имя>/`), если его нет."""
    pts, names = G38.all_by_name38(), DOC38.own_names(df)

    def ensure(n):
        p = DOC38.series_path(n, names)
        if not p.exists():
            wc, wn = R13.wides13(bundle, pts[n])
            R.save_series(p, wc, wn)
    return ensure


def save_series38(bundle, df):
    """Ряды узлов семейств, кандидатов, отпавших и основ без дивидендов кандидатов (существующие не пересчитываются); S4w, S4x и ряды открытых точек — уже сохранены."""
    ensure = ensure_series(bundle, df)
    named, dropped, _, _ = DOC38.select38(df, V.opened_pairs(38), ensure=ensure)
    by = df.set_index("name", drop=False)
    for n in [p.name for p in G38.krug38()]:
        ensure(n)
    for n in list(named.values()) + [a for a, *_ in dropped]:
        ensure(n)
        ensure(by.loc[n, "base"])


def check_reestr38(d_prev, d38, stats=True):
    """Круг 38: имена и порядок — как в сетке, номера подряд, K и K_t по соседям решётки, мера, mera_t, допуск, семейство, база, веса, dd_port, круг 38, стратегия."""
    pts = G38.krug38()
    if list(d38["name"]) != [p.name for p in pts] or list(d38["num"]) != list(range(len(d_prev) + 1, len(d_prev) + len(d38) + 1)):
        return ["реестр круга 38: имена или номера не равны сетке круга 38"]
    bad = []
    for col, key in (("K", "mera"), ("K_t", "mera_t")):
        m = {**dict(zip(d_prev["name"], d_prev[key])), **dict(zip(d38["name"], d38[key]))}
        k = {n: sum([m[n]] + [m[x] for x in G38.neighbours_names(n)]) / (1 + len(G38.neighbours_names(n))) for n in d38["name"]}
        if max(abs(d38[col] - d38["name"].map(k))) > TOL:
            bad.append(f"реестр круга 38: {col} не совпадает с пересчётом по соседям")
    if max(abs(d38["mera"] - d38[["lag_sharpe", "lag_ret", "lag_dd", "lag_wr"]].max(axis=1))) > TOL:
        bad.append("реестр круга 38: мера не равна наибольшему из четырёх отставаний")
    if max(abs(d38["mera_t"] - d38[["lag_sharpe", "lag_ret", "lag_dd", "lag_wr_t"]].max(axis=1))) > TOL:
        bad.append("реестр круга 38: mera_t не равна наибольшему из четырёх отставаний с lag_wr_t")
    if max(abs(d38["lag_wr_t"] - d38.apply(lambda r: W.lag_wr_t(r["strat"], r["wr_t"]), axis=1))) > TOL:
        bad.append("реестр круга 38: lag_wr_t не совпадает с пересчётом по wr_t")
    if list(d38["admitted"]) != [M.admitted(r.sharpe, r.sharpe_h1, r.sharpe_h2, r.sharpe_next) for r in d38.itertuples()]:
        bad.append("реестр круга 38: допуск не совпадает с пересчётом")
    if [list(d38[c]) for c in ("fam", "base", "wts", "strat")] != [[getattr(p, c) for p in pts] for c in ("fam", "base", "wts", "strat")]:
        bad.append("реестр круга 38: семейство, база, веса или стратегия не совпадают с сеткой")
    if d38["dd_port"].isna().any() or (d38["krug"] != 38).any():
        bad.append("реестр круга 38: dd_port не задан или круг не 38")
    return bad + (check_stats38(pts) if stats else [])


def check_stats38(pts):
    """`cel/vol_krug38.json`: у каждой точки есть статистика (веса, волатильность, заходы в отбор, `maxn`, оборот `turn`, `compose`, `compose_x` и `empty` в [0; 1]); у `eqK` — доля выключенных сессий по годам в [0; 1],
    число сессий и переключений; у `xuK` — бумаго-дни, пропуски, бумаго-дни с местом и пропуски при месте (0 ≤ пропуски при месте ≤ пропуски, бумаго-дни с местом ≤ бумаго-дни); сумма весов не больше 1 (плеча нет),
    вес одной бумаги не больше 50 %, число бумаг на местах не больше числа мест."""
    st = DOC38.load_json(R38.VOL38)
    bad = [f"cel/vol_krug38.json: нет статистики у {p.name}" for p in pts if p.name not in st or "sel_runs" not in st[p.name] or "maxn" not in st[p.name]]
    bad += [f"cel/vol_krug38.json: {p.name}: одновременно {st[p.name]['maxn']} бумаг при {p.o('top')} местах" for p in pts if p.name in st and st[p.name].get("maxn", 0) > p.o("top")]
    bad += [f"cel/vol_krug38.json: {p.name}: нет оборота отбора, состава мест или пустых мест в [0; 1]" for p in pts
            if p.name in st and not all(0 <= st[p.name].get(k, -1) <= 1 for k in ("turn", "compose", "compose_x", "empty"))]
    bad += [f"cel/vol_krug38.json: {p.name}: нет статистики выключенных сессий (доли по годам в [0; 1], сессий, переключений)" for p in pts
            if p.eq and p.name in st and not (st[p.name].get("eq_n", 0) > 0 and st[p.name].get("eq_sw", -1) >= 0 and st[p.name].get("eq_off") and all(0 <= v <= 1 for v in st[p.name]["eq_off"].values()))]
    bad += [f"cel/vol_krug38.json: {p.name}: нет статистики пропусков (бумаго-дни, пропуски, места, пропуски при месте)" for p in pts
            if p.xu and p.name in st and not (st[p.name].get("xu_days", 0) > 0 and 0 <= st[p.name].get("xu_hit", -1) <= st[p.name].get("xu_trig", -1) and 0 < st[p.name].get("xu_pos", 0) <= st[p.name]["xu_days"])]
    bad += [f"cel/vol_krug38.json: {n}: сумма весов {v['wsum']:.4f} > 1 или вес бумаги {v['wmax']:.4f} > {CAP:.2f}" for n, v in st.items() if v["wsum"] > 1 + TOL or v["wmax"] > CAP + TOL]
    return bad


def check_doc38(df):
    if not DOC38.DOC38.exists():
        return ["CEL_KRUG38.md нет"]
    return [] if DOC38.DOC38.read_text(encoding="utf-8") == DOC38.build(df) else ["CEL_KRUG38.md не совпадает с пересборкой из реестра"]


def doc38_all():
    """`--doc`: документ круга 38 из полного реестра (None — круг 38 не посчитан); недостающие ряды досчитываются."""
    df = R.read_reestr_all()
    if not (df["krug"] == 38).any():
        return None
    try:
        text = DOC38.build(df)
    except FileNotFoundError:
        mk, _ = C7.market7()
        save_series38(R9.Bundle(mk), df)
        text = DOC38.build(df)
    DOC38.DOC38.write_text(text, encoding="utf-8")
    return "CEL_KRUG38.md пересобран"


def check38(df_all=None):
    """Все проверки круга 38 для `--check` (реестр и документ); нет строк круга 38 — пусто."""
    df_all = R.read_reestr_all() if df_all is None else df_all
    d_prev, d38 = R38.split38(df_all)
    if not len(d38):
        return []
    bad = check_reestr38(d_prev, d38)
    return bad + (check_doc38(df_all) if not bad else [])


def check_late():
    """Проверки кругов 9–38 (реестр, документ) для `--check`."""
    return C37.check_late() + check38()


def doc_late():
    """Пересборка документов кругов 9–38 для `--doc`: сообщения о том, что пересобрано."""
    return C37.doc_late() + [m for m in (doc38_all(),) if m]

