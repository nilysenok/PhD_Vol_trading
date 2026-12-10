"""Independent C104 persisted money/AUX/legacy-control evidence.

Shared only bounded normalized loader/unit-view, reporting P formulas,
and public E legacy position/child-trade output. No E instrumentation.
"""
import hashlib,json,os
from pathlib import Path
import numpy as np
import pandas as pd


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path,value,append=False):
    with Path(path).open('a' if append else 'x') as stream:
        stream.write(json.dumps(value,default=lambda x:x.item() if isinstance(x,np.generic) else str(x),indent=None if append else 2)+'\n');stream.flush();os.fsync(stream.fileno())


def metrics(days,trades,market,strategy):
    import c_pokazateli as P
    from c102_independent import extra_metrics
    window=(pd.Timestamp('2015-01-01'),pd.Timestamp('2021-12-30'))
    m=P.pokazateli(days,market['stavka'],window,market['bumagi']);m={k:float(m[k]) for k in P.KLYUCHI}
    r=P.ryad_portfelya(days,market['stavka'],window,market['bumagi'])
    m['years']={str(y):P.srez_goda(r,pd.Timestamp(f'{y}-01-01'),min(window[1],pd.Timestamp(f'{y}-12-31')))['sharpe_ew'] for y in range(2015,2022)}
    m.update(extra_metrics(days,trades,market,m,strategy,window))
    for key in m['deviations']:
        if np.isnan(m[key]):m['deviations'][key]=float('nan')
    if any(np.isnan(x) for x in m['deviations'].values()):m['mera']=float('nan')
    return m


def money_view(market,positions,out,strategy,children=None):
    from c103_book_journals import financial_rows,daily_and_series,rank_journal
    out.mkdir(exist_ok=False);frames=[];series=[];hashes={}
    for ticker,b in market['bary'].items():
        p=np.asarray(positions[ticker],dtype=float);assert len(p)==len(b)
        np.save(out/f'{ticker}_position.npy',p);hashes[ticker]=hashlib.sha256(p.astype('<f8').tobytes()).hexdigest()
        full=b.copy();full['position']=p;full.to_parquet(out/f'{ticker}_positions.parquet',index=False)
        previous=np.r_[0.,p[:-1]];idx=np.flatnonzero(p!=previous)
        pd.DataFrame(dict(bar=idx,timestamp=b.vremya.iloc[idx].to_numpy(),old_x=previous[idx],x=p[idx],delta_x=p[idx]-previous[idx],fee=.0005*np.abs(p[idx]-previous[idx]))).to_parquet(out/f'{ticker}_executed_transitions.parquet',index=False)
        rows=financial_rows(b,p,ticker);rows.to_parquet(out/f'{ticker}_bar_book.parquet',index=False)
        day,t=daily_and_series(rows);frames.append(day);series.extend(t)
    days=pd.concat(frames,ignore_index=True);trade_columns=['ticker','entry','end','endday','start_bar','end_bar','profit','right_mark']
    pd.DataFrame(series,columns=trade_columns).to_parquet(out/'own_nonzero_series.parquet',index=False)
    ranked_input=series
    if children is not None:
        children.to_parquet(out/'public_E_child_trades.parquet',index=False);last=days.groupby('ticker').den.max()
        ranked_input=[dict(ticker=r.ticker,entry=r.vhod,end=r.vyhod,endday=pd.Timestamp(r.vyhod).normalize() if pd.notna(r.vyhod) else last.loc[r.ticker],profit=float(r.rezultat),public_trade_id=n) for n,r in enumerate(children.itertuples())]
    journal,totals,k=rank_journal(ranked_input);reduced=days.copy()
    reduced['net']=[value-totals.get((ticker,day),0.) for ticker,day,value in days[['ticker','den','net']].itertuples(index=False,name=None)]
    days.to_parquet(out/'days.parquet',index=False);reduced.to_parquet(out/'without_best5_days.parquet',index=False)
    ranking=pd.DataFrame(journal) if journal else pd.DataFrame(columns=trade_columns+['rank','removed'])
    ranking.to_parquet(out/'series_ranking.parquet',index=False)
    rate=market['stavka'];pd.DataFrame(dict(date=rate.index,rate=rate.to_numpy())).to_parquet(out/'rate.parquet',index=False)
    m=metrics(days,ranked_input,market,strategy)
    assert k==m['removed_best5']
    import c_pokazateli as P
    after=P.pokazateli(reduced,rate,(pd.Timestamp('2015-01-01'),pd.Timestamp('2021-12-30')),market['bumagi'])
    assert np.isclose(after['sharpe_ew'],m['without_best5'],atol=1e-10,rtol=0,equal_nan=True)
    result=dict(metrics=m,position_sha256=hashes,trade_basis='public_E_child_reference' if children is not None else 'independent_nonzero_series',
        frame=dict(n_dates=int(days.den.nunique()),net_zero=int((days.net==0).sum()),right_mark={t:str(b.vremya.iloc[-1]) for t,b in market['bary'].items()}))
    write(out/'result.json',result)
    return result


def cut(p,times):
    out=np.zeros(len(p));inherited=False
    for i,(time,x) in enumerate(zip(times,p)):
        if time<pd.Timestamp('2015-01-01'):inherited=x!=0;continue
        if inherited and x==0:inherited=False
        if not inherited:out[i]=x
    return out


def auxiliary(value,out,prefix='public_E_aux'):
    if isinstance(value,(pd.DataFrame,pd.Series)):
        frame=value.reset_index();frame.to_parquet(out/(prefix+'.parquet'),index=False);return {'type':type(value).__name__,'file':prefix+'.parquet'}
    if isinstance(value,np.ndarray):np.save(out/(prefix+'.npy'),value);return {'type':'ndarray','file':prefix+'.npy'}
    if isinstance(value,dict):return {k:auxiliary(v,out,prefix+'_'+str(k)) for k,v in value.items()}
    if isinstance(value,(tuple,list)):return [auxiliary(v,out,prefix+'_'+str(n)) for n,v in enumerate(value)]
    return value


def controls(full,standard,original,op,strategy,out):
    import c_dvizhok as E
    out.mkdir(exist_ok=False);a=E.poschitat(original,op,s_poziciyami=True);n=E.poschitat(standard,op,s_poziciyami=True)
    a_pos={t:a['pozicii'].loc[a['pozicii'].ticker==t,'poz'].to_numpy(float) for t in original['bary']}
    n_pos={t:n['pozicii'].loc[n['pozicii'].ticker==t,'poz'].to_numpy(float) for t in standard['bary']}
    acut={t:cut(p,original['bary'][t].vremya) for t,p in a_pos.items()};ncut={t:cut(p,standard['bary'][t].vremya) for t,p in n_pos.items()}
    lifted={}
    for t,b in full['bary'].items():
        sb=standard['bary'][t];p=ncut[t];changed=np.flatnonzero(p!=np.r_[0.,p[:-1]])
        assert pd.Index(sb.vremya.iloc[changed]).isin(b.vremya).all(),'legacy transition missing raw timestamp'
        idx=sb.vremya.searchsorted(b.vremya,side='right')-1;lifted[t]=np.where(idx>=0,p[np.maximum(idx,0)],0.)
    views={}
    for name,market,pos,children in [('original_unmasked_standard',original,a_pos,a['sdelki']),('original_cut_standard',original,acut,None),('normalized_cut_standard',standard,ncut,None),('normalized_cut_fullraw',full,lifted,None)]:
        views[name]=money_view(market,pos,out/name,strategy,children)
    write(out/'public_aux.json',dict(original=auxiliary(a['sluzhebnoe'],out,'original_aux'),normalized=auxiliary(n['sluzhebnoe'],out,'normalized_aux')))
    write(out/'legacy_scope.json',dict(raw_signals='unavailable_public_E_API',transitions='executed position changes, not potential events',runtime_E_hooks=False))
    return dict(views=views)


def compare_saved(own,author_run,write_out=None):
    selected=author_run/'selected' if (author_run/'selected').is_dir() else author_run
    events=[json.loads(line) for line in (selected/'lifecycle.jsonl').read_text().splitlines()];manifests={}
    for e in events:
        if e['status']=='SUCCESS':
            assert e['name'] not in manifests;manifests[e['name']]=json.loads((selected/e['manifest']).read_text())
    values=json.loads((own/'result.json').read_text());maximum=0.;arrays=0
    for name,v in values['callbacks'].items():
        author=manifests[name]
        for view,item in v['views'].items():
            theirs=author['views'][view];positions=pd.read_parquet(selected/theirs['artifacts']['positions']['path'])
            for ticker,expected in item['position_sha256'].items():
                p=positions.loc[positions.ticker==ticker,'position'].to_numpy(dtype='<f8')
                assert hashlib.sha256(p.tobytes()).hexdigest()==expected,(name,view,ticker);arrays+=1
            for key,x in item['metrics'].items():
                y=theirs['metrics'][key];pairs=[(x,y)] if not isinstance(x,dict) else [(z,y[k]) for k,z in x.items()]
                for a,b in pairs:
                    assert np.isclose(a,b,rtol=0,atol=1e-8,equal_nan=True),(name,view,key,a,b)
                    if np.isfinite(a) and np.isfinite(b):maximum=max(maximum,abs(a-b))
    result=dict(status='PASS',arrays=arrays,maxdelta=maximum,scope='six centres plus allfour views of twopublicE controls; own book/main/year/AUX journals; publicE childreference basis disclosed')
    if write_out is not None:write(write_out,result)
    return result


def verify_own(out):
    expected=json.loads((out/'artifact_manifest.json').read_text())
    actual={str(p.relative_to(out)) for p in out.rglob('*') if p.is_file()}-{'artifact_manifest.json'}
    assert actual==set(expected),'own inventory changed'
    for relative,value in expected.items():
        path=(out/relative).resolve();assert path.is_relative_to(out.resolve()) and sha(path)==value,relative
    result=json.loads((out/'result.json').read_text());names={f'{s}-{n}' for s in ['S5','S6'] for n in [1,2,3]}|{'control_S5','control_S6'}
    assert result['status']=='OWN_COMPLETE' and set(result['callbacks'])==names
    for name,value in result['callbacks'].items():
        views={'original_unmasked_standard','original_cut_standard','normalized_cut_standard','normalized_cut_fullraw'} if name.startswith('control') else {'primary'}
        assert set(value['views'])==views
        for view,item in value['views'].items():
            assert len(item['position_sha256'])==17
            for ticker,expected_hash in item['position_sha256'].items():
                p=np.load(out/name/view/f'{ticker}_position.npy',allow_pickle=False)
                assert hashlib.sha256(p.astype('<f8').tobytes()).hexdigest()==expected_hash
    return result
