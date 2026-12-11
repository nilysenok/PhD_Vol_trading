"""Deterministic fake-only pipelines and deliberately corrupted saved publishers."""
import numpy as np
import pandas as pd


def positive_market(recovery=False):
    days=list(pd.bdate_range('2014-01-02',periods=90))+list(pd.bdate_range('2015-01-05',periods=4))
    times=pd.DatetimeIndex([d+pd.Timedelta(hours=10,minutes=10*i) for d in days for i in range(49)])
    slot=np.tile(np.arange(49),len(days));op=np.full(len(times),100.5);cl=op.copy()
    if recovery:
        cl[slot==11]=99.;op[slot==12]=98.;cl[slot==12]=101.;op[slot==13]=101.
    else:
        cl[slot==11]=101.;op[slot==12]=99.;cl[slot==17]=101.;op[slot==18]=103.
    frames={}
    for i in range(17):
        frames[f'T{i:02d}']=pd.DataFrame(dict(vremya=times,den=times.normalize(),
            open=op.copy(),close=cl.copy(),high=104.,low=98.,volume=1.,div=0.))
    calendar=pd.date_range(days[0],days[-1],freq='D')
    return dict(bary=frames,bumagi=list(frames),stavka=pd.Series(0.,index=calendar))


def small_market():
    day=pd.Timestamp('2015-01-05');times=pd.date_range(day+pd.Timedelta(hours=10),periods=14,freq='10min')
    frames={f'T{i:02d}':pd.DataFrame(dict(vremya=times,open=100.,close=100.,high=101.,low=99.,volume=1.,div=0.)) for i in range(17)}
    return dict(bary=frames,bumagi=list(frames),stavka=pd.Series(0.,index=[day]))


def callbacks(pipeline,positive=False):
    from c108_independent_pipeline import NAMES
    from c108_independent_book import assemble
    from c108_independent_saved import CONTROL_VIEWS
    recovery=positive_market(True) if positive else small_market()
    accept=positive_market(False) if positive else recovery
    functions={n:lambda name=n:pipeline(recovery if name.endswith('-1') else accept,name,years=[2015]) for n in NAMES}
    def control():
        from c107_book import prepare_market_boundary
        market=prepare_market_boundary(recovery)
        positions={t:np.zeros(len(raw)) for t,raw in market['bary'].items()}
        view=dict(tables=assemble(market,positions),market=market,
            metadata=dict(synthetic_reference='injected cash; legacy E not exercised'))
        return dict(views={key:view for key in CONTROL_VIEWS})
    functions.update(control_S5=control,control_S6=control)
    return functions


def reseal(root):
    """Test-only malicious publisher; update every integrity seal in a TMP copy."""
    import json
    from pathlib import Path
    from c108_independent_saved import sha,canonical
    root=Path(root);events=[json.loads(s) for s in (root/'lifecycle.jsonl').read_text().splitlines()]
    for event in events:
        if event['status']!='SUCCESS':
            continue
        path=root/event['manifest'];manifest=json.loads(path.read_text())
        for key,reference in manifest['views'].items():
            vp=path.parent/key/'manifest.json';view=json.loads(vp.read_text())
            for record in view['tables'].values():
                f=vp.parent/record['path'];frame=pd.read_parquet(f)
                record.update(sha256=sha(f),rows=len(frame),columns=list(frame.columns))
            vp.write_text(canonical(view)+'\n');reference['sha256']=sha(vp)
        path.write_text(canonical(manifest)+'\n');event['manifest_sha256']=sha(path)
    result=json.loads((root/'result.json').read_text());result['records']=[e for e in events if e['status']!='START']
    result['provenance_sha256']=sha(root/'provenance.json')
    (root/'result.json').write_text(canonical(result)+'\n')
    (root/'lifecycle.jsonl').write_text(''.join(canonical(e)+'\n' for e in events))


def market_hash(market):
    import hashlib
    h=hashlib.sha256()
    for ticker,raw in sorted(market['bary'].items()):
        h.update(ticker.encode());h.update(pd.util.hash_pandas_object(raw,index=True).to_numpy('<u8').tobytes())
    h.update(pd.util.hash_pandas_object(market['stavka'],index=True).to_numpy('<u8').tobytes())
    return h.hexdigest()


def execution_case(name,day='2015-01-05'):
    import c108_models as A
    from c108_independent_fit import fit
    from c108_independent_features import prepare
    day=pd.Timestamp(day);times=pd.date_range(day+pd.Timedelta(hours=11,minutes=50),periods=4,freq='10min')
    frames={f'T{i:02d}':pd.DataFrame(dict(vremya=times,open=[100.,97.,96.,100.],
        high=110.,low=90.,close=[100.,98.,100.,100.],volume=1.,div=0.)) for i in range(17)}
    market=dict(bary=frames,bumagi=list(frames),stavka=pd.Series(0.,index=pd.date_range(day-pd.Timedelta(days=1),day)))
    own_rows=[];author_rows=[]
    for ticker in frames:
        row=dict(ticker=ticker,day=day,signal_bar=0,signal_time=times[0]+pd.Timedelta(minutes=10),
            ready=True,eligible=True,features=[0.]*8,C=100.,W=99.,levels=dict(A=2.,P=99.,Q0=1.),
            lower=99.,target=110.,holding=3 if name.endswith('-1') else 2,Aentry=2.)
        own_rows.append(row);author_rows.append(dict(row,A=2.,deadline_days=row['holding'],
            **{f'x{i}':0. for i in range(8)}))
    heads={'M1':(10,10000000)} if name.endswith('-1') else {'N':(8,200000),'D':(8,1000000)} if name.endswith('-2') else {'FRESH':(8,200000),'CONT':(12,-100000)}
    names=dict(M1='scaled',N='nominal',D='duration',FRESH='fresh',CONT='continuation')
    own_fits={};author_fits={}
    for key,(width,value) in heads.items():
        matrix=np.zeros((1000,width),np.uint8);targets=[value]*1000
        own_fits[key]=dict(valid=True,model=fit(matrix.tolist(),targets,histogram=True))
        author_fits[names[key]]=dict(valid=True,model=A.fit_integer(matrix,targets))
    return market,dict(context=prepare(frames),opportunities=own_rows),pd.DataFrame(author_rows),{day.year:own_fits},{day.year:author_fits}


def trace_fixture():
    from c108_independent_fit import fit
    from c108_independent_pipeline import model_tables
    matrix=[[0 if i<101 else 7]+[3]*7 for i in range(1000)]
    targets=[10**12+1 if i<101 else -10**12-3 for i in range(1000)]
    model=fit(matrix,targets,histogram=True)
    fitted=dict(valid=True,n=1000,reason='fit',model=model,selected_ids=[str(i) for i in range(1000)],
                target_ticks=targets,bins=matrix)
    return model_tables({2015:{'N':fitted}}),model


def january_snapshot_check(monkeypatch):
    import c108_execution as A
    import c108_models as AM
    import c108_independent_execution as O
    market,pop,opps,own,author=execution_case('S5-3','2021-12-31')
    dates=pd.to_datetime(['2021-12-31 11:50','2021-12-31 12:00','2022-01-03 12:50','2022-01-03 13:00'])
    for raw in market['bary'].values():raw['vremya']=dates;raw['open']=100.;raw['close']=100.
    point={t:dict(ready=True,C=100.,features=[0.]*8,signal_bar=2,signal_time=pd.Timestamp('2022-01-03 13:00')) for t in market['bary']}
    unavailable={t:dict(ready=False,features=None) for t in point}
    snapshot=lambda context,time:point if pd.Timestamp(time)==pd.Timestamp('2022-01-03 13:00') else unavailable
    monkeypatch.setattr(A,'snapshot',snapshot);monkeypatch.setattr(O,'at_time',snapshot)
    newer=dict(valid=True,model=AM.fit_integer(np.zeros((1000,12),np.uint8),[100000]*1000))
    author[2022]=dict(author[2021],continuation=newer)
    own[2022]=dict(own[2021],CONT=newer)
    for nofit in (False,True):
        if nofit:
            author[2022]={h:dict(valid=False,model=None) for h in author[2022]}
            own[2022]={h:dict(valid=False,model=None) for h in own[2022]}
        a=A.execute(market['bary'],opps,author,'S5-3',feature_context={'calendar':dates.normalize().unique()},annual_rates=market['stavka'])
        o,_=O.execute(market,pop,own,'S5-3')
        assert a['T00']['position'].tolist()==o['T00']['position'].tolist()==[0.,1.,1.,0.]
        pred=a['T00']['model_predictions'];active=pred.loc[pred.role=='continuation']
        assert active.year.tolist()==[2021] and active.score_ticks.tolist()==['-100000']


def future_head_check():
    import c108_training as A
    import c108_execution as E
    from c107_independent_fixtures import training_fixture
    frame=training_fixture('S5-2',1000);frame['N']=.003;frame['D']=1.
    first={h:A.fit_year(frame,'S5-2',2015,h) for h in ('nominal','duration')}
    future=frame.iloc[[0]].copy();future['sample_id']='future';future['label_end']=pd.Timestamp('2015-01-01')
    future['N']=np.nan;future['x0']=np.inf;extended=pd.concat([frame,future],ignore_index=True)
    second={h:A.fit_year(extended,'S5-2',2015,h) for h in first}
    for h in first:assert first[h]['model']==second[h]['model'] and first[h]['selected_ids']==second[h]['selected_ids']
    row=dict(ready=True,signal_time=pd.Timestamp('2015-01-05 12:00'),**{f'x{i}':0. for i in range(8)})
    rates=pd.Series([.0365,10.],index=pd.to_datetime(['2015-01-04','2015-01-05']))
    before=E.entry_score(row,first,'S5-2',rates,150000)
    rates.loc['2015-01-05']=1000.
    assert before==E.entry_score(row,second,'S5-2',rates,150000)
