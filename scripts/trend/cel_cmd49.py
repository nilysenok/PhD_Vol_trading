# coding: utf-8
"""Round49: append8 и отдельная selection49 orig17-calendar, G49A.
Only bounded development: fixed native A128 plus original H1 teacher.
Legacy fields, execution and accounting stay unchanged."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_cmd7 as C7  # noqa: E402
import cel_cmd48 as C48  # noqa: E402
import cel_doc49 as DOC49  # noqa: E402
import cel_grid49 as G49  # noqa: E402
import cel_metr as M  # noqa: E402
import cel_run as R  # noqa: E402
import cel_run9 as R9  # noqa: E402
import cel_run13 as R13  # noqa: E402
import cel_run49 as R49  # noqa: E402
import cel_vorota as V  # noqa: E402
import cel_wrt as W  # noqa: E402

TOL, CAP = C48.TOL, C48.CAP                                                       # вес одной бумаги не больше 50 % капитала (`wS50`); плеча нет: сумма весов ≤ 1

def measure_control(path=None):
    import hashlib
    import cel_select49 as PICK
    path=Path(path) if path is not None else R.CEL/G49.S4X/'daily.parquet'
    w=R.load_series(path)[0]
    value=PICK.orig_share(w,M.rows_of(w,*R.WIN['full']))
    comparison_path=R.CEL/G49.CONTROL/'daily.parquet'
    comparison=R.load_series(comparison_path)[0]
    comparison_value=PICK.orig_share(comparison,M.rows_of(comparison,*R.WIN['full']))
    return {'name':G49.S4X,'wr_orig':value,'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'definition':'legacy mean17, inactive ticker0; historical S4x admission floor unchanged','version':PICK.VERSION,
            'comparison_name':G49.CONTROL,'comparison_wr_orig':comparison_value,'comparison_sha256':hashlib.sha256(comparison_path.read_bytes()).hexdigest()}

def _outcomes(df,*,saved_paths=None):
    namespace=R49.validate_saved_paths49(saved_paths)
    return R49.validate_saved_outcomes49(json.loads(namespace['OUTCOMES49'].read_text()),list(df.name))

def _same(a,b):
    import numpy as np
    a,b=np.asarray(a,float),np.asarray(b,float)
    return a.shape==b.shape and np.array_equal(np.isnan(a),np.isnan(b)) and np.isfinite(a[~np.isnan(a)]).all() and np.isfinite(b[~np.isnan(b)]).all() and np.allclose(a[~np.isnan(a)],b[~np.isnan(b)],rtol=0,atol=TOL)

def check_selection49(df,*,saved_paths=None):
    namespace=R49.validate_saved_paths49(saved_paths)
    import pandas as pd
    import numpy as np
    import cel_select49 as PICK
    if not namespace['SELECTION49'].exists():return ['selection49.csv missing']
    got=PICK.load_selection49(namespace['SELECTION49'],saved_paths=namespace)
    if list(got.name)!=list(df.name):return ['selection49 names/order']
    status=_outcomes(df,saved_paths=namespace);values={};duplicates=[]
    reference=R.load_series(namespace['CEL']/G49.CONTROL/'daily.parquet')[0]
    for n in df.name:
        w=R.load_series(namespace['CEL']/n/'daily.parquet')[0];values[n]=PICK.orig_share(w,M.rows_of(w,*R.WIN['full']))
        if all(np.array_equal(getattr(w,k),getattr(reference,k)) for k in ('P','G','C')):duplicates.append(n)
    control=measure_control();stored=json.loads((namespace['CEL']/'control49.json').read_text())
    if stored!=control:return ['control49 changed or not measured exactly']
    expected=PICK.selection49(df,control['wr_orig'],values,duplicates,outcomes=status)
    if set(expected.columns)!=set(got.columns):return ['selection49 schema']
    bad=[]
    for col in expected:
        if expected[col].dtype.kind in 'fiu':
            recorded=pd.to_numeric(got[col].replace('',np.nan),errors='raise')
            if not _same(expected[col],recorded):bad.append('selection49 '+col)
        elif list(expected[col].astype(str))!=list(got[col].astype(str)):bad.append('selection49 '+col)
    return bad

def validate_rows(df,previous):
    import numpy as np
    status=_outcomes(df);by={p.name:p for p in G49.krug49()};pts=[by[n] for n in status['completed_names']]
    if len(df)!=status['valid_rows'] or list(df.name)!=[p.name for p in pts] or not df.name.is_unique:raise ValueError('round49 genuine completed names/order')
    if set(df.name)&set(previous.name):raise ValueError('round49 duplicate')
    if list(df.num)!=list(range(len(previous)+1,len(previous)+len(pts)+1)):raise ValueError('round49 numbers')
    if not set(R9.COLS9)<=set(df):raise ValueError('round49 schema')
    for col in ('sharpe','ret_k','wr_t','mera_k','dd_port','sharpe_h1','sharpe_h2','sharpe_next','lag_sharpe','lag_ret','lag_dd','lag_wr','lag_wr_t'):
        if not np.isfinite(np.asarray(df[col],float)).all():raise ValueError('round49 nonfinite '+col)
    if list(df.fam)!=[p.fam for p in pts] or (df.krug!=49).any():raise ValueError('round49 metadata')
    want=R49.add_k49(df,previous)
    for col in ('K','K_t'):
        if not _same(df[col],want[col]):raise ValueError('round49 known/incomplete '+col)
    if len(df):
        want=R9.add_kal9(want,previous)
        for col in ('ret_k','tpy_k','mera_k','K_k'):
            if not _same(df[col],want[col]):raise ValueError('round49 '+col)
    bad=check_reestr49(previous,df,stats=False)
    if bad:raise ValueError('; '.join(bad))

def append49(df,path,snapshot):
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
    for n in (G49.S4X,G49.S4X[:-3],G49.CONTROL):
        pt=G38.all_by_name38()[n]
        probe=G49.P49(**{**{f.name:getattr(pt,f.name) for f in __import__('dataclasses').fields(__import__('cel_grid43').P43) if hasattr(pt,f.name)},'wp_win':getattr(pt,'wp_win',0),'wp_level_pct':getattr(pt,'wp_level_pct',0),'quality_kind':''})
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


def cmd_run49():
    snapshot = R.REESTR.read_bytes()
    df0 = R.read_reestr_all() if R.REESTR.exists() else None
    d_prev, d49 = R49.split49(df0) if df0 is not None else (None, None)
    if d_prev is None or "ret_k" not in df0 or not (d_prev["krug"] == 48).any():
        raise SystemExit("--run krug49: нужен реестр кругов 1–48 со столбцами ret_k, tpy_k, mera_k, K_k")
    if len(d49) or R49.OUTCOMES49.exists():
        raise SystemExit(f"{R.REESTR}: круг 49 уже записан ({len(d49)} точек); реестр только дополняется")
    if set(df0['name']) & {p.name for p in G49.krug49()}:
        raise SystemExit('round49 name collision; no writes')
    if any((R.CEL/p.name/'daily.parquet').exists() for p in G49.krug49()):raise ValueError('round49 prior native exists; no silent model replay')
    mk, rate = C7.market7()
    bundle = R9.Bundle(mk)
    control=measure_control()
    verify_control(bundle)
    ledger=R49.development_ledger49(bundle,rate)
    def sink(pt,wc,wn):
        path=R.CEL/pt.name/'daily.parquet'
        if path.exists():raise FileExistsError('round49 single native save required')
        R.save_series(path,wc,wn)
    df49, stats, selection = R49.run_krug49(bundle, rate, d_prev, control['wr_orig'],ledger=ledger,series_sink=sink)
    append49(df49, R.REESTR, snapshot)
    (R.CEL/'control49.json').write_text(json.dumps(control,indent=2))
    R49.SELECTION49.write_text(selection.to_csv(index=False,float_format='%.17g'))
    R49.VOL49.write_text(json.dumps(stats, ensure_ascii=False, indent=1, sort_keys=True), encoding="utf-8")
    df = R.read_reestr_all()
    if any(not (R.CEL/name/'daily.parquet').exists() for name in df49.name):
        raise ValueError('same-pass49 series missing; no silent model recount')
    DOC49.DOC49.write_text(DOC49.build(df), encoding="utf-8")
    named, none, dropped = DOC49.PICK.select49(selection)
    print(f"посчитано {len(df49)} строк круга 49; допущено {int(df49['admitted'].sum())}; названо: {named}; отпали: {[(a, c) for a, c, *_ in dropped]}; без кандидата: {none}")


def check_reestr49(d_prev,d49,stats=True,*,saved_paths=None):
    namespace=R49.validate_saved_paths49(saved_paths)
    import numpy as np
    status=_outcomes(d49,saved_paths=namespace);by={p.name:p for p in G49.krug49()};pts=[by[n] for n in status['completed_names']];bad=[]
    if list(d49.name)!=[p.name for p in pts] or list(d49.num)!=list(range(len(d_prev)+1,len(d_prev)+len(pts)+1)):return ['round49 genuine completed names/numbers']
    for c in ('sharpe','sharpe_h1','sharpe_h2','sharpe_next','mera','mera_t','lag_sharpe','lag_ret','lag_dd','lag_wr','lag_wr_t','dd_port','ret_k','mera_k'):
        if not np.isfinite(np.asarray(d49[c],float)).all():bad.append('round49 nonfinite '+c)
    want=R49.add_k49(d49,d_prev,saved_paths=namespace)
    for c in ('K','K_t'):
        if not _same(d49[c],want[c]):bad.append('round49 known/incomplete '+c)
    if len(d49):
        want=R9.add_kal9(want,d_prev)
        if not _same(d49.K_k,want.K_k):bad.append('round49 known/incomplete K_k')
    for c,lag in (('mera','lag_wr'),('mera_t','lag_wr_t')):
        if not _same(d49[c],d49[['lag_sharpe','lag_ret','lag_dd',lag]].max(axis=1)):bad.append('round49 '+c)
    if list(d49.admitted)!=[M.admitted(r.sharpe,r.sharpe_h1,r.sharpe_h2,r.sharpe_next) for r in d49.itertuples()]:bad.append('round49 admitted')
    if [list(d49[c]) for c in ('fam','base','wts','strat')]!=[[getattr(p,c) for p in pts] for c in ('fam','base','wts','strat')]:bad.append('round49 metadata')
    if (d49.krug!=49).any():bad.append('round49 round')
    for n in status['blocked_points']:
        if (namespace['CEL']/n['name']/'daily.parquet').exists():bad.append('round49 blocked point has fake native series')
    return bad+(check_stats49(pts,saved_paths=namespace) if stats else [])

def check_stats49(pts,*,saved_paths=None):
    """New book-aware schema; never applies old single-book maxn<=top validator."""
    namespace=R49.validate_saved_paths49(saved_paths)
    import math
    import cel_dannye as D
    st=json.loads(namespace['VOL49'].read_text()) if namespace['VOL49'].exists() else {};bad=[]
    def number(x):return type(x) in (int,float) and math.isfinite(x)
    def integer(x):return type(x) is int and x>=0
    for p in pts:
        v=st.get(p.name)
        if not isinstance(v,dict):bad.append('stats49 missing '+p.name);continue
        count=2;limit=3
        maxima=v.get('maxn_by_book',[]);books=v.get('book_detail',[])
        valid=(v.get('book_count')==count and type(v.get('book_count')) is int and v.get('book_weights')==[1-p.q49_a/3,p.q49_a/3] and v.get('shared_monthly_top3') is True
               and integer(v.get('maxn')) and v['maxn']<=limit and len(maxima)==count and all(integer(x) and x<=3 for x in maxima)
               and len(books)==count and number(v.get('nominal_legacy_scale')) and v['nominal_legacy_scale']==17/3)
        if not valid:bad.append('stats49 book structure/maxima/scale '+p.name);continue
        inner=v.get('anchor_internals',{})
        if (inner.get('book_count')!=2 or inner.get('book_weights')!=[1-2/3,2/3] or not integer(inner.get('maxn')) or inner['maxn']>3
            or len(inner.get('maxn_by_book',[]))!=2 or any(not integer(x) or x>3 for x in inner['maxn_by_book'])):bad.append('stats49 anchor internals '+p.name)
        for key,bound in (('desired_weight_max',.5),('desired_weight_sum_max',1.),('actual_bar_weight_max',.5),('actual_bar_weight_sum_max',1.),('actual_pp_weight_max',.5),('actual_pp_weight_sum_max',1.)):
            if not number(v.get(key)) or not 0<=v[key]<=bound+TOL:bad.append('stats49 cap '+key+' '+p.name)
        for i,book in enumerate(books):
            if not isinstance(book,dict) or not integer(book.get('selection_runs')) or not integer(book.get('reviews')) or book.get('max_live')!=maxima[i]:bad.append('stats49 book counters '+p.name);continue
            for key in ('turnover','empty_fraction'):
                if not number(book.get(key)) or not 0<=book[key]<=1:bad.append('stats49 book fraction '+p.name)
            if not number(book.get('desired_turnover')) or book['desired_turnover']<0:bad.append('stats49 book turnover '+p.name)
            for row in book.get('constituents',[]):
                ticks=row.get('tickers',[])
                if len(ticks)>3 or len(ticks)!=len(set(ticks)) or not set(ticks)<=set(D.TICKERS):bad.append('stats49 constituents '+p.name)
        if set(x.get('ticker') for x in v.get('individual',[]))!=set(D.TICKERS) or len(v.get('individual',[]))!=17:bad.append('stats49 individual17 '+p.name)
        if v.get('wpa_shadow_control')!=G49.CONTROL or v.get('unit_policy')!=__import__('cel_unit44').VERSION:bad.append('stats49 shadow/unit '+p.name)
    if set(st)!={p.name for p in pts}:bad.append('stats49 unexpected names')
    return bad


def check_doc49(df,*,saved_paths=None):
    namespace=R49.validate_saved_paths49(saved_paths)
    if not namespace['DOC49'].exists():
        return ["CEL_KRUG49.md нет"]
    return [] if namespace['DOC49'].read_text(encoding="utf-8") == DOC49.build(df,saved_paths=namespace) else ["CEL_KRUG49.md не совпадает с пересборкой из реестра"]


def doc49_all(*,saved_paths=None):
    """`--doc`: документ круга 49 из полного реестра (None — круг 49 не посчитан); недостающие ряды не пересчитываются."""
    namespace=R49.validate_saved_paths49(saved_paths)
    df = R.read_reestr_all()
    if not (df["krug"] == 49).any() and not namespace['OUTCOMES49'].exists():
        return None
    text = DOC49.build(df,saved_paths=namespace)
    namespace['DOC49'].write_text(text, encoding="utf-8")
    return "CEL_KRUG49.md пересобран"


def check49(df_all=None,*,saved_paths=None):
    """Все проверки круга 49 для `--check` (реестр и документ); нет строк круга 49 — пусто."""
    namespace=R49.validate_saved_paths49(saved_paths)
    df_all = R.read_reestr_all() if df_all is None else df_all
    d_prev, d49 = R49.split49(df_all)
    if not len(d49) and not namespace['OUTCOMES49'].exists():
        return []
    bad = check_reestr49(d_prev, d49,saved_paths=namespace)
    return bad + (check_selection49(d49,saved_paths=namespace) + check_doc49(df_all,saved_paths=namespace) if not bad else [])


def check_late():
    """Проверки кругов 9–49 (реестр, документ) для `--check`."""
    return C48.check_late() + check49()


def doc_late():
    """Пересборка документов кругов 9–49 для `--doc`: сообщения о том, что пересобрано."""
    return C48.doc_late() + [m for m in (doc49_all(),) if m]



