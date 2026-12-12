"""L80: append24 и отдельная selection47 orig17-calendar, G47A/B/C.
Only bounded development: calendar books, three voters, core/pullback books.
Legacy fields, execution and accounting stay unchanged."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_cmd7 as C7  # noqa: E402
import cel_cmd46 as C46  # noqa: E402
import cel_doc47 as DOC47  # noqa: E402
import cel_grid47 as G47  # noqa: E402
import cel_metr as M  # noqa: E402
import cel_run as R  # noqa: E402
import cel_run9 as R9  # noqa: E402
import cel_run13 as R13  # noqa: E402
import cel_run47 as R47  # noqa: E402
import cel_vorota as V  # noqa: E402
import cel_wrt as W  # noqa: E402

TOL, CAP = C46.TOL, C46.CAP                                                       # вес одной бумаги не больше 50 % капитала (`wS50`); плеча нет: сумма весов ≤ 1

def measure_control(path=None):
    import hashlib
    import cel_select47 as PICK
    path=Path(path) if path is not None else R.CEL/G47.S4X/'daily.parquet'
    w=R.load_series(path)[0]
    value=PICK.orig_share(w,M.rows_of(w,*R.WIN['full']))
    comparison_path=R.CEL/G47.CONTROL/'daily.parquet'
    comparison=R.load_series(comparison_path)[0]
    comparison_value=PICK.orig_share(comparison,M.rows_of(comparison,*R.WIN['full']))
    return {'name':G47.S4X,'wr_orig':value,'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'definition':'legacy mean17, inactive ticker0; historical S4x admission floor unchanged','version':PICK.VERSION,
            'comparison_name':G47.CONTROL,'comparison_wr_orig':comparison_value,'comparison_sha256':hashlib.sha256(comparison_path.read_bytes()).hexdigest()}

def _outcomes(df):
    return R47.validate_outcomes47(json.loads(R47.OUTCOMES47.read_text()),list(df.name))

def _same(a,b):
    import numpy as np
    a,b=np.asarray(a,float),np.asarray(b,float)
    return a.shape==b.shape and np.array_equal(np.isnan(a),np.isnan(b)) and np.isfinite(a[~np.isnan(a)]).all() and np.isfinite(b[~np.isnan(b)]).all() and np.allclose(a[~np.isnan(a)],b[~np.isnan(b)],rtol=0,atol=TOL)

def check_selection47(df):
    import pandas as pd
    import numpy as np
    import cel_select47 as PICK
    if not R47.SELECTION47.exists():return ['selection47.csv missing']
    got=PICK.load_selection47(R47.SELECTION47)
    if list(got.name)!=list(df.name):return ['selection47 names/order']
    status=_outcomes(df);values={};duplicates=[]
    reference=R.load_series(R.CEL/G47.CONTROL/'daily.parquet')[0]
    for n in df.name:
        w=R.load_series(R.CEL/n/'daily.parquet')[0];values[n]=PICK.orig_share(w,M.rows_of(w,*R.WIN['full']))
        if all(np.array_equal(getattr(w,k),getattr(reference,k)) for k in ('P','G','C')):duplicates.append(n)
    control=measure_control();stored=json.loads((R.CEL/'control47.json').read_text())
    if stored!=control:return ['control47 changed or not measured exactly']
    expected=PICK.selection47(df,control['wr_orig'],values,duplicates,outcomes=status)
    if set(expected.columns)!=set(got.columns):return ['selection47 schema']
    bad=[]
    for col in expected:
        if expected[col].dtype.kind in 'fiu':
            recorded=pd.to_numeric(got[col].replace('',np.nan),errors='raise')
            if not _same(expected[col],recorded):bad.append('selection47 '+col)
        elif list(expected[col].astype(str))!=list(got[col].astype(str)):bad.append('selection47 '+col)
    return bad

def validate_rows(df,previous):
    import numpy as np
    status=_outcomes(df);by={p.name:p for p in G47.krug47()};pts=[by[n] for n in status['completed_names']]
    if len(df)!=status['valid_rows'] or list(df.name)!=[p.name for p in pts] or not df.name.is_unique:raise ValueError('round47 genuine completed names/order')
    if set(df.name)&set(previous.name):raise ValueError('round47 duplicate')
    if list(df.num)!=list(range(len(previous)+1,len(previous)+len(pts)+1)):raise ValueError('round47 numbers')
    if not set(R9.COLS9)<=set(df):raise ValueError('round47 schema')
    for col in ('sharpe','ret_k','wr_t','mera_k','dd_port','sharpe_h1','sharpe_h2','sharpe_next','lag_sharpe','lag_ret','lag_dd','lag_wr','lag_wr_t'):
        if not np.isfinite(np.asarray(df[col],float)).all():raise ValueError('round47 nonfinite '+col)
    if list(df.fam)!=[p.fam for p in pts] or (df.krug!=47).any():raise ValueError('round47 metadata')
    want=R47.add_k47(df,previous)
    for col in ('K','K_t'):
        if not _same(df[col],want[col]):raise ValueError('round47 known/incomplete '+col)
    if len(df):
        want=R9.add_kal9(want,previous)
        for col in ('ret_k','tpy_k','mera_k','K_k'):
            if not _same(df[col],want[col]):raise ValueError('round47 '+col)
    bad=check_reestr47(previous,df,stats=False)
    if bad:raise ValueError('; '.join(bad))

def append47(df,path,snapshot):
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
    for n in (G47.S4X,G47.S4X[:-3],G47.CONTROL):
        pt=G38.all_by_name38()[n]
        probe=G47.P47(**{**{f.name:getattr(pt,f.name) for f in __import__('dataclasses').fields(__import__('cel_grid43').P43) if hasattr(pt,f.name)},'wp_win':getattr(pt,'wp_win',0),'wp_level_pct':getattr(pt,'wp_level_pct',0),'quality_kind':''})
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


def cmd_run47():
    snapshot = R.REESTR.read_bytes()
    df0 = R.read_reestr_all() if R.REESTR.exists() else None
    d_prev, d47 = R47.split47(df0) if df0 is not None else (None, None)
    if d_prev is None or "ret_k" not in df0 or not (d_prev["krug"] == 46).any():
        raise SystemExit("--run krug47: нужен реестр кругов 1–46 со столбцами ret_k, tpy_k, mera_k, K_k")
    if len(d47) or R47.OUTCOMES47.exists():
        raise SystemExit(f"{R.REESTR}: круг 47 уже записан ({len(d47)} точек); реестр только дополняется")
    if set(df0['name']) & {p.name for p in G47.krug47()}:
        raise SystemExit('round47 name collision; no writes')
    if any((R.CEL/p.name/'daily.parquet').exists() for p in G47.krug47()):raise ValueError('round47 prior native exists; no silent model replay')
    mk, rate = C7.market7()
    bundle = R9.Bundle(mk)
    control=measure_control()
    verify_control(bundle)
    ledger=R47.development_ledger47(bundle,rate)
    def sink(pt,wc,wn):
        path=R.CEL/pt.name/'daily.parquet'
        if path.exists():raise FileExistsError('round47 single native save required')
        R.save_series(path,wc,wn)
    df47, stats, selection = R47.run_krug47(bundle, rate, d_prev, control['wr_orig'],ledger=ledger,series_sink=sink)
    append47(df47, R.REESTR, snapshot)
    (R.CEL/'control47.json').write_text(json.dumps(control,indent=2))
    R47.SELECTION47.write_text(selection.to_csv(index=False,float_format='%.17g'))
    R47.VOL47.write_text(json.dumps(stats, ensure_ascii=False, indent=1, sort_keys=True), encoding="utf-8")
    df = R.read_reestr_all()
    if any(not (R.CEL/name/'daily.parquet').exists() for name in df47.name):
        raise ValueError('same-pass47 series missing; no silent model recount')
    DOC47.DOC47.write_text(DOC47.build(df), encoding="utf-8")
    named, none, dropped = DOC47.PICK.select47(selection)
    print(f"посчитано {len(df47)} строк круга 47; допущено {int(df47['admitted'].sum())}; названо: {named}; отпали: {[(a, c) for a, c, *_ in dropped]}; без кандидата: {none}")


def check_reestr47(d_prev,d47,stats=True):
    import numpy as np
    status=_outcomes(d47);by={p.name:p for p in G47.krug47()};pts=[by[n] for n in status['completed_names']];bad=[]
    if list(d47.name)!=[p.name for p in pts] or list(d47.num)!=list(range(len(d_prev)+1,len(d_prev)+len(pts)+1)):return ['round47 genuine completed names/numbers']
    for c in ('sharpe','sharpe_h1','sharpe_h2','sharpe_next','mera','mera_t','lag_sharpe','lag_ret','lag_dd','lag_wr','lag_wr_t','dd_port','ret_k','mera_k'):
        if not np.isfinite(np.asarray(d47[c],float)).all():bad.append('round47 nonfinite '+c)
    want=R47.add_k47(d47,d_prev)
    for c in ('K','K_t'):
        if not _same(d47[c],want[c]):bad.append('round47 known/incomplete '+c)
    if len(d47):
        want=R9.add_kal9(want,d_prev)
        if not _same(d47.K_k,want.K_k):bad.append('round47 known/incomplete K_k')
    for c,lag in (('mera','lag_wr'),('mera_t','lag_wr_t')):
        if not _same(d47[c],d47[['lag_sharpe','lag_ret','lag_dd',lag]].max(axis=1)):bad.append('round47 '+c)
    if list(d47.admitted)!=[M.admitted(r.sharpe,r.sharpe_h1,r.sharpe_h2,r.sharpe_next) for r in d47.itertuples()]:bad.append('round47 admitted')
    if [list(d47[c]) for c in ('fam','base','wts','strat')]!=[[getattr(p,c) for p in pts] for c in ('fam','base','wts','strat')]:bad.append('round47 metadata')
    if (d47.krug!=47).any():bad.append('round47 round')
    for n in status['blocked_points']:
        if (R.CEL/n['name']/'daily.parquet').exists():bad.append('round47 blocked point has fake native series')
    return bad+(check_stats47(pts) if stats else [])

def check_stats47(pts):
    """New book-aware schema; never applies old single-book maxn<=top validator."""
    import math
    import cel_dannye as D
    st=json.loads(R47.VOL47.read_text()) if R47.VOL47.exists() else {};bad=[]
    def number(x):return type(x) in (int,float) and math.isfinite(x)
    def integer(x):return type(x) is int and x>=0
    for p in pts:
        v=st.get(p.name)
        if not isinstance(v,dict):bad.append('stats47 missing '+p.name);continue
        count=1 if p.q47_kind=='votes' else 2;limit=6 if p.q47_kind=='calendar' else 3
        maxima=v.get('maxn_by_book',[]);books=v.get('book_detail',[])
        valid=(v.get('book_count')==count and type(v.get('book_count')) is int and v.get('book_weights')==([1.] if count==1 else [.5,.5])
               and integer(v.get('maxn')) and v['maxn']<=limit and len(maxima)==count and all(integer(x) and x<=3 for x in maxima)
               and len(books)==count and number(v.get('nominal_legacy_scale')) and v['nominal_legacy_scale']==17/3)
        if not valid:bad.append('stats47 book structure/maxima/scale '+p.name);continue
        for key,bound in (('desired_weight_max',.5),('desired_weight_sum_max',1.),('actual_bar_weight_max',.5),('actual_bar_weight_sum_max',1.),('actual_pp_weight_max',.5),('actual_pp_weight_sum_max',1.)):
            if not number(v.get(key)) or not 0<=v[key]<=bound+TOL:bad.append('stats47 cap '+key+' '+p.name)
        for i,book in enumerate(books):
            if not isinstance(book,dict) or not integer(book.get('selection_runs')) or not integer(book.get('reviews')) or book.get('max_live')!=maxima[i]:bad.append('stats47 book counters '+p.name);continue
            for key in ('turnover','empty_fraction'):
                if not number(book.get(key)) or not 0<=book[key]<=1:bad.append('stats47 book fraction '+p.name)
            if not number(book.get('desired_turnover')) or book['desired_turnover']<0:bad.append('stats47 book turnover '+p.name)
            for row in book.get('constituents',[]):
                ticks=row.get('tickers',[])
                if len(ticks)>3 or len(ticks)!=len(set(ticks)) or not set(ticks)<=set(D.TICKERS):bad.append('stats47 constituents '+p.name)
        if set(x.get('ticker') for x in v.get('individual',[]))!=set(D.TICKERS) or len(v.get('individual',[]))!=17:bad.append('stats47 individual17 '+p.name)
        if v.get('wpa_shadow_control')!=G47.CONTROL or v.get('unit_policy')!=__import__('cel_unit44').VERSION:bad.append('stats47 shadow/unit '+p.name)
    if set(st)!={p.name for p in pts}:bad.append('stats47 unexpected names')
    return bad


def check_doc47(df):
    if not DOC47.DOC47.exists():
        return ["CEL_KRUG47.md нет"]
    return [] if DOC47.DOC47.read_text(encoding="utf-8") == DOC47.build(df) else ["CEL_KRUG47.md не совпадает с пересборкой из реестра"]


def doc47_all():
    """`--doc`: документ круга 47 из полного реестра (None — круг 47 не посчитан); недостающие ряды не пересчитываются."""
    df = R.read_reestr_all()
    if not (df["krug"] == 47).any() and not R47.OUTCOMES47.exists():
        return None
    text = DOC47.build(df)
    DOC47.DOC47.write_text(text, encoding="utf-8")
    return "CEL_KRUG47.md пересобран"


def check47(df_all=None):
    """Все проверки круга 47 для `--check` (реестр и документ); нет строк круга 47 — пусто."""
    df_all = R.read_reestr_all() if df_all is None else df_all
    d_prev, d47 = R47.split47(df_all)
    if not len(d47) and not R47.OUTCOMES47.exists():
        return []
    bad = check_reestr47(d_prev, d47)
    return bad + (check_selection47(d47) + check_doc47(df_all) if not bad else [])


def check_late():
    """Проверки кругов 9–47 (реестр, документ) для `--check`."""
    return C46.check_late() + check47()


def doc_late():
    """Пересборка документов кругов 9–47 для `--doc`: сообщения о том, что пересобрано."""
    return C46.doc_late() + [m for m in (doc47_all(),) if m]



