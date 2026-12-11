"""Л73: append24 и отдельная selection40 orig17-calendar, G40A/B/C.
Only bounded development. Time40 preserves original H1 provenance;
no measured external close is invented. Legacy fields stay unchanged."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_cmd7 as C7  # noqa: E402
import cel_cmd39 as C39  # noqa: E402
import cel_doc40 as DOC40  # noqa: E402
import cel_grid40 as G40  # noqa: E402
import cel_metr as M  # noqa: E402
import cel_run as R  # noqa: E402
import cel_run9 as R9  # noqa: E402
import cel_run13 as R13  # noqa: E402
import cel_run40 as R40  # noqa: E402
import cel_vorota as V  # noqa: E402
import cel_wrt as W  # noqa: E402

TOL, CAP = C39.TOL, C39.CAP                                                       # вес одной бумаги не больше 50 % капитала (`wS50`); плеча нет: сумма весов ≤ 1

def measure_control(path=None):
    import hashlib
    import cel_select40 as PICK
    path=Path(path) if path is not None else R.CEL/G40.S4X/'daily.parquet'
    w=R.load_series(path)[0]
    value=PICK.orig_share(w,M.rows_of(w,*R.WIN['full']))
    return {'name':G40.S4X,'wr_orig':value,'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'definition':'legacy mean17, inactive ticker0','version':PICK.VERSION}

def check_selection40(df):
    import pandas as pd
    import numpy as np
    import cel_select40 as PICK
    if not R40.SELECTION40.exists(): return ['selection40.csv missing']
    got=pd.read_csv(R40.SELECTION40,keep_default_na=False)
    if list(got.name)!=list(df.name): return ['selection40 names/order']
    values={};duplicates=[]
    reference=R.load_series(R.CEL/G40.S4X/'daily.parquet')[0]
    for n in df.name:
        w=R.load_series(R.CEL/n/'daily.parquet')[0]
        values[n]=PICK.orig_share(w,M.rows_of(w,*R.WIN['full']))
        if all(np.array_equal(getattr(w,k),getattr(reference,k)) for k in ('P','G','C')): duplicates.append(n)
    control=measure_control()
    stored=json.loads((R.CEL/'control40.json').read_text())
    if stored!=control: return ['control40 changed or not measured exactly']
    expected=PICK.selection40(df,control['wr_orig'],values,duplicates)
    if set(expected.columns)!=set(got.columns): return ['selection40 schema']
    bad=[]
    for col in expected:
        if expected[col].dtype.kind in 'fiu':
            if not np.allclose(expected[col].astype(float),got[col].astype(float),rtol=0,atol=1e-12): bad.append('selection40 '+col)
        elif list(expected[col].astype(str))!=list(got[col].astype(str)): bad.append('selection40 '+col)
    return bad

def validate_rows(df, previous):
    import numpy as np
    pts=G40.krug40()
    if len(df)!=24 or list(df['name'])!=[p.name for p in pts] or not df['name'].is_unique:
        raise ValueError('round40 names/count/order')
    if set(df['name'])&set(previous['name']): raise ValueError('round40 duplicate')
    if list(df['num'])!=list(range(len(previous)+1,len(previous)+25)): raise ValueError('round40 numbers')
    if not set(R9.COLS9)<=set(df): raise ValueError('round40 schema')
    for col in ('sharpe','ret_k','wr_t','mera_k','K_k','dd_port','sharpe_h1','sharpe_h2'):
        if not np.isfinite(df[col]).all(): raise ValueError('round40 nonfinite '+col)
    if list(df['fam'])!=[p.fam for p in pts] or (df['krug']!=40).any(): raise ValueError('round40 metadata')
    want=R40.add_k40(df,previous)
    for col in ('K','K_t'):
        if not np.allclose(df[col],want[col],atol=TOL,rtol=0): raise ValueError('round40 '+col)
    want=R9.add_kal9(want,previous)
    for col in ('ret_k','tpy_k','mera_k','K_k'):
        if not np.allclose(df[col],want[col],atol=TOL,rtol=0): raise ValueError('round40 '+col)
    bad=check_reestr40(previous,df,stats=False)
    if bad: raise ValueError('; '.join(bad))

def append40(df,path,snapshot):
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
    for n in (G40.S4X,G40.S4X[:-3]):
        pt=G38.all_by_name38()[n]
        probe=G40.P40(**{**{f.name:getattr(pt,f.name) for f in __import__('dataclasses').fields(__import__('cel_grid39').P39) if hasattr(pt,f.name)},'wp_win':0,'wp_level_pct':0,'quality_kind':''})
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


def cmd_run40():
    snapshot = R.REESTR.read_bytes()
    df0 = R.read_reestr_all() if R.REESTR.exists() else None
    d_prev, d40 = R40.split40(df0) if df0 is not None else (None, None)
    if d_prev is None or "ret_k" not in df0 or not (d_prev["krug"] == 39).any():
        raise SystemExit("--run krug40: нужен реестр кругов 1–39 со столбцами ret_k, tpy_k, mera_k, K_k")
    if len(d40):
        raise SystemExit(f"{R.REESTR}: круг 40 уже записан ({len(d40)} точек); реестр только дополняется")
    if set(df0['name']) & {p.name for p in G40.krug40()}:
        raise SystemExit('round40 name collision; no writes')
    mk, rate = __import__('cel_dannye40').market40()
    bundle = R9.Bundle(mk)
    control=measure_control()
    verify_control(bundle)
    df40, stats, selection = R40.run_krug40(bundle, rate, d_prev, control['wr_orig'])
    append40(df40, R.REESTR, snapshot)
    (R.CEL/'control40.json').write_text(json.dumps(control,indent=2))
    R40.SELECTION40.write_text(selection.to_csv(index=False,float_format='%.17g'))
    R40.VOL40.write_text(json.dumps(stats, ensure_ascii=False, indent=1, sort_keys=True), encoding="utf-8")
    df = R.read_reestr_all()
    save_series40(bundle, df)
    DOC40.DOC40.write_text(DOC40.build(df), encoding="utf-8")
    named, none, dropped = DOC40.PICK.select40(selection)
    print(f"посчитано {len(df40)} строк круга 40; допущено {int(df40['admitted'].sum())}; названо: {named}; отпали: {[(a, c) for a, c, *_ in dropped]}; без кандидата: {none}")


def ensure_series(bundle, df):
    """Функция: досчитать и сохранить ряд точки (реестр — `cel/<имя>/`), если его нет."""
    pts, names = G40.all_by_name40(), set(df.loc[df.krug==40,"name"])

    def ensure(n):
        p = (R.CEL/n/"daily.parquet")
        if not p.exists():
            wc, wn = R13.wides13(bundle, pts[n])
            R.save_series(p, wc, wn)
    return ensure


def save_series40(bundle, df):
    """Ряды узлов семейств, кандидатов, отпавших и основ без дивидендов кандидатов (существующие не пересчитываются); S4w, S4x и ряды открытых точек — уже сохранены."""
    ensure = ensure_series(bundle, df)
    named, _, _ = DOC40.PICK.select40(__import__("pandas").read_csv(R40.SELECTION40))
    dropped=[]
    by = df.set_index("name", drop=False)
    for n in [p.name for p in G40.krug40()]:
        ensure(n)
    for n in list(named.values()) + [a for a, *_ in dropped]:
        ensure(n)
        ensure(by.loc[n, "base"])


def check_reestr40(d_prev, d40, stats=True):
    """Круг 40: имена и порядок — как в сетке, номера подряд, K и K_t по соседям решётки, мера, mera_t, допуск, семейство, база, веса, dd_port, круг 40, стратегия."""
    pts = G40.krug40()
    if list(d40["name"]) != [p.name for p in pts] or list(d40["num"]) != list(range(len(d_prev) + 1, len(d_prev) + len(d40) + 1)):
        return ["реестр круга 40: имена или номера не равны сетке круга 40"]
    bad = []
    for col, key in (("K", "mera"), ("K_t", "mera_t")):
        m = {**dict(zip(d_prev["name"], d_prev[key])), **dict(zip(d40["name"], d40[key]))}
        k = {n: sum([m[n]] + [m[x] for x in G40.neighbours_names(n)]) / (1 + len(G40.neighbours_names(n))) for n in d40["name"]}
        if max(abs(d40[col] - d40["name"].map(k))) > TOL:
            bad.append(f"реестр круга 40: {col} не совпадает с пересчётом по соседям")
    if max(abs(d40["mera"] - d40[["lag_sharpe", "lag_ret", "lag_dd", "lag_wr"]].max(axis=1))) > TOL:
        bad.append("реестр круга 40: мера не равна наибольшему из четырёх отставаний")
    if max(abs(d40["mera_t"] - d40[["lag_sharpe", "lag_ret", "lag_dd", "lag_wr_t"]].max(axis=1))) > TOL:
        bad.append("реестр круга 40: mera_t не равна наибольшему из четырёх отставаний с lag_wr_t")
    if max(abs(d40["lag_wr_t"] - d40.apply(lambda r: W.lag_wr_t(r["strat"], r["wr_t"]), axis=1))) > TOL:
        bad.append("реестр круга 40: lag_wr_t не совпадает с пересчётом по wr_t")
    if list(d40["admitted"]) != [M.admitted(r.sharpe, r.sharpe_h1, r.sharpe_h2, r.sharpe_next) for r in d40.itertuples()]:
        bad.append("реестр круга 40: допуск не совпадает с пересчётом")
    if [list(d40[c]) for c in ("fam", "base", "wts", "strat")] != [[getattr(p, c) for p in pts] for c in ("fam", "base", "wts", "strat")]:
        bad.append("реестр круга 40: семейство, база, веса или стратегия не совпадают с сеткой")
    if d40["dd_port"].isna().any() or (d40["krug"] != 40).any():
        bad.append("реестр круга 40: dd_port не задан или круг не 40")
    return bad + (check_stats40(pts) if stats else [])


def check_stats40(pts):
    """`cel/vol_krug40.json`: у каждой точки есть статистика (веса, волатильность, заходы в отбор, `maxn`, оборот `turn`, `compose`, `compose_x` и `empty` в [0; 1]); у `eqK` — доля выключенных сессий по годам в [0; 1],
    число сессий и переключений; у `xuK` — бумаго-дни, пропуски, бумаго-дни с местом и пропуски при месте (0 ≤ пропуски при месте ≤ пропуски, бумаго-дни с местом ≤ бумаго-дни); сумма весов не больше 1 (плеча нет),
    вес одной бумаги не больше 50 %, число бумаг на местах не больше числа мест."""
    st = json.loads(R40.VOL40.read_text()) if R40.VOL40.exists() else {}
    bad = [f"cel/vol_krug40.json: нет статистики у {p.name}" for p in pts if p.name not in st or "sel_runs" not in st[p.name] or "maxn" not in st[p.name]]
    bad += [f"cel/vol_krug40.json: {p.name}: одновременно {st[p.name]['maxn']} бумаг при {p.o('top')} местах" for p in pts if p.name in st and st[p.name].get("maxn", 0) > p.o("top")]
    bad += [f"cel/vol_krug40.json: {p.name}: нет оборота отбора, состава мест или пустых мест в [0; 1]" for p in pts
            if p.name in st and not all(0 <= st[p.name].get(k, -1) <= 1 for k in ("turn", "compose", "compose_x", "empty"))]
    bad += [f"cel/vol_krug40.json: {p.name}: нет статистики выключенных сессий (доли по годам в [0; 1], сессий, переключений)" for p in pts
            if p.eq and p.name in st and not (st[p.name].get("eq_n", 0) > 0 and st[p.name].get("eq_sw", -1) >= 0 and st[p.name].get("eq_off") and all(0 <= v <= 1 for v in st[p.name]["eq_off"].values()))]
    bad += [f"cel/vol_krug40.json: {p.name}: нет статистики пропусков (бумаго-дни, пропуски, места, пропуски при месте)" for p in pts
            if p.xu and p.name in st and not (st[p.name].get("xu_days", 0) > 0 and 0 <= st[p.name].get("xu_hit", -1) <= st[p.name].get("xu_trig", -1) and 0 < st[p.name].get("xu_pos", 0) <= st[p.name]["xu_days"])]
    bad += [f"cel/vol_krug40.json: {n}: сумма весов {v['wsum']:.4f} > 1 или вес бумаги {v['wmax']:.4f} > {CAP:.2f}" for n, v in st.items() if v["wsum"] > 1 + TOL or v["wmax"] > CAP + TOL]
    return bad


def check_doc40(df):
    if not DOC40.DOC40.exists():
        return ["CEL_KRUG40.md нет"]
    return [] if DOC40.DOC40.read_text(encoding="utf-8") == DOC40.build(df) else ["CEL_KRUG40.md не совпадает с пересборкой из реестра"]


def doc40_all():
    """`--doc`: документ круга 40 из полного реестра (None — круг 40 не посчитан); недостающие ряды досчитываются."""
    df = R.read_reestr_all()
    if not (df["krug"] == 40).any():
        return None
    text = DOC40.build(df)
    DOC40.DOC40.write_text(text, encoding="utf-8")
    return "CEL_KRUG40.md пересобран"


def check40(df_all=None):
    """Все проверки круга 40 для `--check` (реестр и документ); нет строк круга 40 — пусто."""
    df_all = R.read_reestr_all() if df_all is None else df_all
    d_prev, d40 = R40.split40(df_all)
    if not len(d40):
        return []
    bad = check_reestr40(d_prev, d40)
    return bad + (check_selection40(d40) + check_doc40(df_all) if not bad else [])


def check_late():
    """Проверки кругов 9–40 (реестр, документ) для `--check`."""
    return C39.check_late() + check40()


def doc_late():
    """Пересборка документов кругов 9–40 для `--doc`: сообщения о том, что пересобрано."""
    return C39.doc_late() + [m for m in (doc40_all(),) if m]



