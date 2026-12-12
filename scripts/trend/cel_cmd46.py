"""Л79: append24 и отдельная selection46 orig17-calendar, G46A/B/C.
Only bounded development: lag1 autocorrelation, downside squares, gap/body disagreement.
Legacy fields, execution and accounting stay unchanged."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_cmd7 as C7  # noqa: E402
import cel_cmd45 as C45  # noqa: E402
import cel_doc46 as DOC46  # noqa: E402
import cel_grid46 as G46  # noqa: E402
import cel_metr as M  # noqa: E402
import cel_run as R  # noqa: E402
import cel_run9 as R9  # noqa: E402
import cel_run13 as R13  # noqa: E402
import cel_run46 as R46  # noqa: E402
import cel_vorota as V  # noqa: E402
import cel_wrt as W  # noqa: E402

TOL, CAP = C45.TOL, C45.CAP                                                       # вес одной бумаги не больше 50 % капитала (`wS50`); плеча нет: сумма весов ≤ 1

def measure_control(path=None):
    import hashlib
    import cel_select46 as PICK
    path=Path(path) if path is not None else R.CEL/G46.S4X/'daily.parquet'
    w=R.load_series(path)[0]
    value=PICK.orig_share(w,M.rows_of(w,*R.WIN['full']))
    comparison_path=R.CEL/G46.CONTROL/'daily.parquet'
    comparison=R.load_series(comparison_path)[0]
    comparison_value=PICK.orig_share(comparison,M.rows_of(comparison,*R.WIN['full']))
    return {'name':G46.S4X,'wr_orig':value,'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'definition':'legacy mean17, inactive ticker0; historical S4x admission floor unchanged','version':PICK.VERSION,
            'comparison_name':G46.CONTROL,'comparison_wr_orig':comparison_value,'comparison_sha256':hashlib.sha256(comparison_path.read_bytes()).hexdigest()}

def check_selection46(df):
    import pandas as pd
    import numpy as np
    import cel_select46 as PICK
    if not R46.SELECTION46.exists(): return ['selection46.csv missing']
    got=pd.read_csv(R46.SELECTION46,keep_default_na=False)
    if list(got.name)!=list(df.name): return ['selection46 names/order']
    values={};duplicates=[]
    reference=R.load_series(R.CEL/G46.CONTROL/'daily.parquet')[0]
    for n in df.name:
        w=R.load_series(R.CEL/n/'daily.parquet')[0]
        values[n]=PICK.orig_share(w,M.rows_of(w,*R.WIN['full']))
        if all(np.array_equal(getattr(w,k),getattr(reference,k)) for k in ('P','G','C')): duplicates.append(n)
    control=measure_control()
    stored=json.loads((R.CEL/'control46.json').read_text())
    if stored!=control: return ['control46 changed or not measured exactly']
    expected=PICK.selection46(df,control['wr_orig'],values,duplicates)
    if set(expected.columns)!=set(got.columns): return ['selection46 schema']
    bad=[]
    for col in expected:
        if expected[col].dtype.kind in 'fiu':
            if not np.allclose(expected[col].astype(float),got[col].astype(float),rtol=0,atol=1e-12): bad.append('selection46 '+col)
        elif list(expected[col].astype(str))!=list(got[col].astype(str)): bad.append('selection46 '+col)
    return bad

def validate_rows(df, previous):
    import numpy as np
    pts=G46.krug46()
    if len(df)!=24 or list(df['name'])!=[p.name for p in pts] or not df['name'].is_unique:
        raise ValueError('round46 names/count/order')
    if set(df['name'])&set(previous['name']): raise ValueError('round46 duplicate')
    if list(df['num'])!=list(range(len(previous)+1,len(previous)+25)): raise ValueError('round46 numbers')
    if not set(R9.COLS9)<=set(df): raise ValueError('round46 schema')
    for col in ('sharpe','ret_k','wr_t','mera_k','K_k','dd_port','sharpe_h1','sharpe_h2'):
        if not np.isfinite(df[col]).all(): raise ValueError('round46 nonfinite '+col)
    if list(df['fam'])!=[p.fam for p in pts] or (df['krug']!=46).any(): raise ValueError('round46 metadata')
    want=R46.add_k46(df,previous)
    for col in ('K','K_t'):
        if not np.allclose(df[col],want[col],atol=TOL,rtol=0): raise ValueError('round46 '+col)
    want=R9.add_kal9(want,previous)
    for col in ('ret_k','tpy_k','mera_k','K_k'):
        if not np.allclose(df[col],want[col],atol=TOL,rtol=0): raise ValueError('round46 '+col)
    bad=check_reestr46(previous,df,stats=False)
    if bad: raise ValueError('; '.join(bad))

def append46(df,path,snapshot):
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
    import cel_grid38 as G38
    from dataclasses import replace
    for n in (G46.S4X,G46.S4X[:-3],G46.CONTROL):
        pt=G38.all_by_name38()[n]
        probe=G46.P46(**{**{f.name:getattr(pt,f.name) for f in __import__('dataclasses').fields(__import__('cel_grid43').P43) if hasattr(pt,f.name)},'wp_win':getattr(pt,'wp_win',0),'wp_level_pct':getattr(pt,'wp_level_pct',0),'quality_kind':''})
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


def cmd_run46():
    snapshot = R.REESTR.read_bytes()
    df0 = R.read_reestr_all() if R.REESTR.exists() else None
    d_prev, d46 = R46.split46(df0) if df0 is not None else (None, None)
    if d_prev is None or "ret_k" not in df0 or not (d_prev["krug"] == 45).any():
        raise SystemExit("--run krug46: нужен реестр кругов 1–45 со столбцами ret_k, tpy_k, mera_k, K_k")
    if len(d46):
        raise SystemExit(f"{R.REESTR}: круг 46 уже записан ({len(d46)} точек); реестр только дополняется")
    if set(df0['name']) & {p.name for p in G46.krug46()}:
        raise SystemExit('round46 name collision; no writes')
    mk, rate = C7.market7()
    bundle = R9.Bundle(mk)
    control=measure_control()
    verify_control(bundle)
    ledger=R46.development_ledger46(bundle,rate)
    sink=lambda pt,wc,wn:R.save_series(R.CEL/pt.name/'daily.parquet',wc,wn)
    df46, stats, selection = R46.run_krug46(bundle, rate, d_prev, control['wr_orig'],ledger=ledger,series_sink=sink)
    append46(df46, R.REESTR, snapshot)
    (R.CEL/'control46.json').write_text(json.dumps(control,indent=2))
    R46.SELECTION46.write_text(selection.to_csv(index=False,float_format='%.17g'))
    R46.VOL46.write_text(json.dumps(stats, ensure_ascii=False, indent=1, sort_keys=True), encoding="utf-8")
    df = R.read_reestr_all()
    if any(not (R.CEL/pt.name/'daily.parquet').exists() for pt in G46.krug46()):
        raise ValueError('same-pass46 series missing; no silent model recount')
    DOC46.DOC46.write_text(DOC46.build(df), encoding="utf-8")
    named, none, dropped = DOC46.PICK.select46(selection)
    print(f"посчитано {len(df46)} строк круга 46; допущено {int(df46['admitted'].sum())}; названо: {named}; отпали: {[(a, c) for a, c, *_ in dropped]}; без кандидата: {none}")


def check_reestr46(d_prev, d46, stats=True):
    """Круг 46: имена и порядок — как в сетке, номера подряд, K и K_t по соседям решётки, мера, mera_t, допуск, семейство, база, веса, dd_port, круг 46, стратегия."""
    pts = G46.krug46()
    if list(d46["name"]) != [p.name for p in pts] or list(d46["num"]) != list(range(len(d_prev) + 1, len(d_prev) + len(d46) + 1)):
        return ["реестр круга 46: имена или номера не равны сетке круга 46"]
    bad = []
    for col, key in (("K", "mera"), ("K_t", "mera_t")):
        m = {**dict(zip(d_prev["name"], d_prev[key])), **dict(zip(d46["name"], d46[key]))}
        k = {n: sum([m[n]] + [m[x] for x in G46.neighbours_names(n)]) / (1 + len(G46.neighbours_names(n))) for n in d46["name"]}
        if max(abs(d46[col] - d46["name"].map(k))) > TOL:
            bad.append(f"реестр круга 46: {col} не совпадает с пересчётом по соседям")
    if max(abs(d46["mera"] - d46[["lag_sharpe", "lag_ret", "lag_dd", "lag_wr"]].max(axis=1))) > TOL:
        bad.append("реестр круга 46: мера не равна наибольшему из четырёх отставаний")
    if max(abs(d46["mera_t"] - d46[["lag_sharpe", "lag_ret", "lag_dd", "lag_wr_t"]].max(axis=1))) > TOL:
        bad.append("реестр круга 46: mera_t не равна наибольшему из четырёх отставаний с lag_wr_t")
    if max(abs(d46["lag_wr_t"] - d46.apply(lambda r: W.lag_wr_t(r["strat"], r["wr_t"]), axis=1))) > TOL:
        bad.append("реестр круга 46: lag_wr_t не совпадает с пересчётом по wr_t")
    if list(d46["admitted"]) != [M.admitted(r.sharpe, r.sharpe_h1, r.sharpe_h2, r.sharpe_next) for r in d46.itertuples()]:
        bad.append("реестр круга 46: допуск не совпадает с пересчётом")
    if [list(d46[c]) for c in ("fam", "base", "wts", "strat")] != [[getattr(p, c) for p in pts] for c in ("fam", "base", "wts", "strat")]:
        bad.append("реестр круга 46: семейство, база, веса или стратегия не совпадают с сеткой")
    if d46["dd_port"].isna().any() or (d46["krug"] != 46).any():
        bad.append("реестр круга 46: dd_port не задан или круг не 46")
    return bad + (check_stats46(pts) if stats else [])


def check_stats46(pts):
    """`cel/vol_krug46.json`: у каждой точки есть статистика (веса, волатильность, заходы в отбор, `maxn`, оборот `turn`, `compose`, `compose_x` и `empty` в [0; 1]); у `eqK` — доля выключенных сессий по годам в [0; 1],
    число сессий и переключений; у `xuK` — бумаго-дни, пропуски, бумаго-дни с местом и пропуски при месте (0 ≤ пропуски при месте ≤ пропуски, бумаго-дни с местом ≤ бумаго-дни); сумма весов не больше 1 (плеча нет),
    вес одной бумаги не больше 50 %, число бумаг на местах не больше числа мест."""
    st = json.loads(R46.VOL46.read_text()) if R46.VOL46.exists() else {}
    bad = [f"cel/vol_krug46.json: нет статистики у {p.name}" for p in pts if p.name not in st or "sel_runs" not in st[p.name] or "maxn" not in st[p.name]]
    bad += [f"cel/vol_krug46.json: {p.name}: одновременно {st[p.name]['maxn']} бумаг при {p.o('top')} местах" for p in pts if p.name in st and st[p.name].get("maxn", 0) > p.o("top")]
    bad += [f"cel/vol_krug46.json: {p.name}: нет оборота отбора, состава мест или пустых мест в [0; 1]" for p in pts
            if p.name in st and not all(0 <= st[p.name].get(k, -1) <= 1 for k in ("turn", "compose", "compose_x", "empty"))]
    bad += [f"cel/vol_krug46.json: {p.name}: нет статистики выключенных сессий (доли по годам в [0; 1], сессий, переключений)" for p in pts
            if p.eq and p.name in st and not (st[p.name].get("eq_n", 0) > 0 and st[p.name].get("eq_sw", -1) >= 0 and st[p.name].get("eq_off") and all(0 <= v <= 1 for v in st[p.name]["eq_off"].values()))]
    bad += [f"cel/vol_krug46.json: {p.name}: нет статистики пропусков (бумаго-дни, пропуски, места, пропуски при месте)" for p in pts
            if p.xu and p.name in st and not (st[p.name].get("xu_days", 0) > 0 and 0 <= st[p.name].get("xu_hit", -1) <= st[p.name].get("xu_trig", -1) and 0 < st[p.name].get("xu_pos", 0) <= st[p.name]["xu_days"])]
    bad += [f"cel/vol_krug46.json: {n}: сумма весов {v['wsum']:.4f} > 1 или вес бумаги {v['wmax']:.4f} > {CAP:.2f}" for n, v in st.items() if v["wsum"] > 1 + TOL or v["wmax"] > CAP + TOL]
    return bad


def check_doc46(df):
    if not DOC46.DOC46.exists():
        return ["CEL_KRUG46.md нет"]
    return [] if DOC46.DOC46.read_text(encoding="utf-8") == DOC46.build(df) else ["CEL_KRUG46.md не совпадает с пересборкой из реестра"]


def doc46_all():
    """`--doc`: документ круга 46 из полного реестра (None — круг 46 не посчитан); недостающие ряды не пересчитываются."""
    df = R.read_reestr_all()
    if not (df["krug"] == 46).any():
        return None
    text = DOC46.build(df)
    DOC46.DOC46.write_text(text, encoding="utf-8")
    return "CEL_KRUG46.md пересобран"


def check46(df_all=None):
    """Все проверки круга 46 для `--check` (реестр и документ); нет строк круга 46 — пусто."""
    df_all = R.read_reestr_all() if df_all is None else df_all
    d_prev, d46 = R46.split46(df_all)
    if not len(d46):
        return []
    bad = check_reestr46(d_prev, d46)
    return bad + (check_selection46(d46) + check_doc46(df_all) if not bad else [])


def check_late():
    """Проверки кругов 9–46 (реестр, документ) для `--check`."""
    return C45.check_late() + check46()


def doc_late():
    """Пересборка документов кругов 9–46 для `--doc`: сообщения о том, что пересобрано."""
    return C45.doc_late() + [m for m in (doc46_all(),) if m]



