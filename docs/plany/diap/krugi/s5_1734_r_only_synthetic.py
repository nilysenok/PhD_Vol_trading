"""Fresh-worker synthetic equivalence fixtures. Never opens project prices."""
import json
import os
from pathlib import Path
import sys

BASE=Path(__file__).resolve().parent


def synthetic_market(native):
    import numpy as np
    import pandas as pd
    days=pd.bdate_range('2014-01-02','2015-02-06')
    stamps=pd.DatetimeIndex([d+pd.Timedelta(minutes=m) for d in days for m in (600,620,640,660,900,1110)])
    # Forced missing-session fixture: a delayed buy can meet a clock exit.
    keep=np.ones(len(stamps),bool)
    for number in range(40,len(days),40):
        keep[(number-1)*6+5]=False
        keep[number*6:number*6+4]=False
    stamps=stamps[keep]
    rng=np.random.default_rng(74620);frames=[]
    for number,ticker in enumerate(native.D.BUMAGI):
        returns=rng.normal(.0001,.012,len(stamps))
        close=(20.+number)*np.exp(np.cumsum(returns))
        previous=np.r_[close[0],close[:-1]]
        open_=previous*np.exp(rng.normal(0,.002,len(stamps)))
        volume=np.where(np.arange(len(stamps))%3==0,6000.,1000.)
        frames.append(pd.DataFrame(dict(ticker=ticker,vremya=stamps,open=open_,
            high=np.maximum(close,open_)*1.002,low=np.minimum(close,open_)*.998,close=close,volume=volume)))
    index=pd.Series(1000.*np.exp(.001*np.sin(np.arange(len(stamps))/13.)),index=stamps)
    daily=index.groupby(index.index.normalize()).last()
    rate=pd.Series(.08,index=pd.date_range(days[0],days[-1]))
    dividends=pd.DataFrame(dict(ticker=[native.D.BUMAGI[0]],last_cum=[days[190]],dps=[.1]))
    market=native.D.sobrat_rynok(pd.concat(frames,ignore_index=True),daily,rate,'M10',
        'razrabotka',str(days[-1].date()),dividendy=dividends,indeks=index)
    return market,index,dividends


def reader_fixtures(root,native):
    import numpy as np
    import pandas as pd
    import pyarrow.parquet as pq
    import s5_1734_r_io as IO
    def route(path):
        path=path.resolve()
        return dict(alias=str(path),target=str(path),identity=IO.identity(path.stat()))
    folder=Path(root)/'synthetic_inputs';folder.mkdir()
    stamps=pd.to_datetime(['2021-12-29 10:00','2021-12-29 19:00','2021-12-30 10:00','2022-01-03 10:00'])
    b=pd.DataFrame(dict(timestamp=stamps,open=[10.,11.,12.,99999.],high=[11.,12.,13.,99999.],
        low=[9.,10.,11.,99999.],close=[10.,11.,12.,99999.],volume=100.))
    path=folder/'T.parquet';b.to_parquet(path,index=False)
    observed=[];original=pq.read_table
    def tracked(source,*args,**kwargs):
        observed.append(dict(fd=hasattr(source,'fileno'),filters=kwargs.get('filters')))
        return original(source,*args,**kwargs)
    pq.read_table=tracked
    try:actual,proof=IO.read_prices(route(path),'T','2021-12-30',native)
    finally:pq.read_table=original
    expected=native.D.chitat_bary('M10','2021-12-30',{'M10':folder},['T'])
    pd.testing.assert_frame_equal(actual.reset_index(drop=True),expected)
    assert len(observed)==2 and all(r['fd'] for r in observed)
    assert all(r['filters']==[('timestamp','<',pd.Timestamp('2021-12-31'))] for r in observed)
    for kind in ('timestamp','string'):
        ix=pd.DataFrame(dict(begin=stamps if kind=='timestamp' else stamps.astype(str),close=[10.,11.,12.,99999.]))
        file=folder/('index_'+kind+'.parquet');ix.to_parquet(file,index=False)
        actual,_=IO.read_index(route(file),'2021-12-30',native)
        expected=native.D.chitat_imoex(file,'2021-12-30')
        pd.testing.assert_series_equal(actual['days'],expected)
        assert len(actual['intraday'])==2 and actual['intraday'].iloc[-1]==12.
    return dict(prices=len(actual['days']),fd_filtered_reads=len(observed),index_schemas=2)


def rate_fixture(root,native):
    import pandas as pd
    import s5_1734_r_io as IO
    folder=Path(root)/'synthetic_inputs';cbr=folder/'cbr.parquet';csv=folder/'steps.csv'
    pd.DataFrame(dict(date=pd.to_datetime(['2014-01-01','2014-01-02','2014-01-03','2017-12-18','2030-01-01']),
        value=[8.,8.,9.,999.,999.])).to_parquet(cbr,index=False)
    csv.write_text('# synthetic steps only\ndata_vstupleniya,stavka_pct\n2017-12-18,7.75\n2021-12-30,8.5\n2030-01-01,999\n')
    def route(p):
        p=p.resolve();return dict(alias=str(p),target=str(p),identity=IO.identity(p.stat()))
    actual,_=IO.read_rate(route(cbr),route(csv),'2021-12-30',native)
    expected=native.D.stavka('razrabotka',puti={'stavka_cbr':cbr,'stavka':csv})
    pd.testing.assert_series_equal(actual,expected)
    assert actual.loc['2014-01-02']==.08 and actual.loc['2017-12-18']==.0775 and actual.iloc[-1]==.085
    return dict(days=len(actual),future_filtered=True)


def activation(own,market):
    import numpy as np
    excluded=mixed=growth=0
    for child in own['children']:
        table=child['answer']['admission']
        if table is not None:
            excluded+=int((~table.dopushchena).sum())
            mixed+=int((table.groupby('period_s').dopushchena.nunique()>1).sum())
        if child['description'].get('vyhod_rost') is not None:
            for ticker,p in child['answer']['positions'].items():
                growth+=int(np.count_nonzero(p!=child['answer']['core_positions'][ticker]))
    relative=sum(int(np.count_nonzero(v['index'])) for v in own['relative_trace'].values())
    fractional=sum(int(np.count_nonzero((p>0)&(p<.74))) for p in own['positions'].values())
    return dict(past_excluded=excluded,mixed_admission_periods=mixed,growth_changed_bars=growth,
        relative_nonidentity=relative,fractional_bars=fractional,
        netting_saving=own['reconciliation']['netting_saving'])


def compare(native,market,index,description,dividends):
    import numpy as np
    import pandas as pd
    import s5_1734_r_collector as C
    import s5_1734_r_only_independent as O
    before=native.E.poschitat(market,description,s_poziciyami=True)
    actual=C.collect(market,description,native)
    pd.testing.assert_frame_equal(actual['dni'],before['dni'])
    pd.testing.assert_frame_equal(actual['sdelki'],before['sdelki'])
    pd.testing.assert_frame_equal(actual['pozicii'],before['pozicii'])
    assert actual['raw_potential_sob'] is None and actual['raw_sob_status']=='unavailable_public_API'
    import s5_1734_r_only_money as M
    for ticker,b in market['bary'].items():
        mapped=M.attach_dividends(b,dividends[dividends.ticker==ticker])
        pd.testing.assert_frame_equal(mapped[['div','zapret_div']],b[['div','zapret_div']])
    own=O.evaluate_synthetic_or_selected(market,description,index,native.V.normalizovat,dividends)
    for t,p in actual['positions'].items():np.testing.assert_array_equal(own['positions'][t],p,err_msg=t)
    pd.testing.assert_frame_equal(own['dni'][['ticker','den','net','eksp','vhody','oborot','komissiya']],
        actual['dni'][['ticker','den','net','eksp','vhody','oborot','komissiya']],check_exact=False,atol=1e-12,rtol=0)
    np.testing.assert_allclose(own['sdelki'].rezultat.sum(),actual['sdelki'].rezultat.sum(),rtol=0,atol=1e-12)
    for a,b in zip(own['children'],actual['children']):
        for t,p in b['positions'].items():
            np.testing.assert_array_equal(a['answer']['positions'][t],p,err_msg='child '+t+' '+str(a['description']))
    import s5_1734_r_only_money as M
    own5,n=M.without_best(own['dni'],own['sdelki'],('2015-01-01','2021-12-31'))
    author5,k=native.ST.bez_luchshih_sdelok(actual['dni'],actual['sdelki'],('2015-01-01','2021-12-31'),.05)
    assert n==k
    np.testing.assert_allclose(own5.net,author5.net,atol=1e-12,rtol=0)
    import s5_1734_r_only_metrics as Q
    for window in Q.WINDOWS.values():
        left=Q.metrics(own['dni'],market['stavka'],market['bumagi'],window)
        right=native.P.pokazateli(actual['dni'],market['stavka'],window,market['bumagi'])
        for key in right:np.testing.assert_allclose(left[key],right[key],rtol=0,atol=1e-10,equal_nan=True,err_msg=key)
    series=Q.portfolio(own['dni'],market['stavka'],market['bumagi'],Q.WINDOWS['R'])
    reference=native.P.ryad_portfelya(actual['dni'],market['stavka'],Q.WINDOWS['R'],market['bumagi'])
    for year in range(2015,2022):
        left=Q.year_metrics(series,year);right=native.P.srez_goda(reference,pd.Timestamp(year,1,1),pd.Timestamp(year,12,31))
        for key in right:np.testing.assert_allclose(left[key],right[key],rtol=0,atol=1e-10,equal_nan=True)
    trace=C.irao_carry(market,actual)['paths'];independent=own['irao_direct_trace']['paths']
    columns=[k for k in trace.columns if k!='path']
    pd.testing.assert_frame_equal(independent[columns],trace[columns],check_exact=False,atol=1e-12,rtol=0)
    return dict(trades=len(actual['sdelki']),children=len(actual['children']),bars=len(actual['pozicii']),removed_best5=n,activation=activation(own,market))


def metrics_golden(native):
    import numpy as np
    import pandas as pd
    import s5_1734_r_only_metrics as Q
    dates=pd.to_datetime(['2018-12-31','2019-01-02','2019-01-03'])
    days=pd.DataFrame(dict(ticker='T',den=dates,net=[.1,-.2,.1],eksp=[1.,.5,1.],vhody=[1,0,0]))
    rate=pd.Series(.10,index=pd.date_range(dates[0],dates[-1]))
    full=Q.metrics(days,rate,['T'],Q.WINDOWS['R'])
    assert np.isclose(full['prosadka_pct'],-20.) and np.isclose(full['dolya_pribylnyh_dnej_pct'],200/3)
    second=Q.metrics(days,rate,['T'],Q.WINDOWS['R2'])
    assert second['prosadka_pct']==0. and second['ekspoziciya_pct']==75.
    series=Q.portfolio(days,rate,['T'],Q.WINDOWS['R'])
    assert series.cal.iloc[1]==2.
    for window in Q.WINDOWS.values():
        a=Q.metrics(days,rate,['T'],window);b=native.P.pokazateli(days,rate,window,['T'])
        for k in b:np.testing.assert_allclose(a[k],b[k],rtol=0,atol=1e-12,equal_nan=True)
    yearly=Q.year_metrics(series,2019)
    reference=native.P.srez_goda(native.P.ryad_portfelya(days,rate,Q.WINDOWS['R'],['T']),pd.Timestamp('2019-01-01'),pd.Timestamp('2019-12-31'))
    for k in reference:np.testing.assert_allclose(yearly[k],reference[k],rtol=0,atol=1e-12,equal_nan=True)
    goal=dict(sharpe_ew=2.,dohodnost_pct=10.,prosadka_pct=-20.,dolya_pribylnyh_dnej_pct=60.)
    observed=dict(sharpe_ew=1.,dohodnost_pct=8.,prosadka_pct=-30.,dolya_pribylnyh_dnej_pct=66.)
    assert Q.deviations(observed,goal)==dict(sharpe_ew=.5,dohodnost_pct=.2,prosadka_pct=.5,dolya_pribylnyh_dnej_pct=0.)
    import s5_1734_r_only_money as M
    import s5_1734_r_collector as C
    b=pd.DataFrame(dict(vremya=pd.to_datetime(['2014-12-22 18:30','2015-01-20 10:00']),
        open=[10.,1100.],close=[10.,1100.],div=[0.,.1]))
    own=dict(positions={'IRAO':np.array([.74,0.])},children=[dict(answer=dict(positions={'IRAO':np.array([1.,0.])})) for _ in range(20)])
    trace=M.irao_trace({'bary':{'IRAO':b}},own)['paths']
    assert np.isclose(trace.raw_gap_contribution.iloc[0],.74*np.log(110))
    assert np.isclose(trace.dividend.iloc[0],.74*.87*.1) and np.isclose(trace.fee.iloc[0],.74*.0005)
    reference=dict(positions=own['positions'],children=[dict(hash=str(i),positions=c['answer']['positions']) for i,c in enumerate(own['children'])])
    native_trace=C.irao_carry({'bary':{'IRAO':b}},reference)['paths']
    pd.testing.assert_frame_equal(trace.drop(columns='path'),native_trace.drop(columns='path'))
    return True


def financial_mutations(native,market,description):
    import s5_1734_r_collector as C
    original=native.I.v_dni
    def no_fees(b,p):
        frame=original(b,p).copy();frame['net']+=frame['komissiya']
        return frame
    native.I.v_dni=no_fees
    try:
        try:C.collect(market,description,native)
        except ValueError as error:assert 'reconciliation' in str(error)
        else:raise AssertionError('Actual native daily-fee mutation escaped money oracle')
    finally:native.I.v_dni=original
    portfolio=native.CP.schitat
    def wrong_weight(*args):
        positions,trades,service=portfolio(*args)
        return {t:p*.99 for t,p in positions.items()},trades,service
    native.CP.schitat=wrong_weight
    try:
        try:C.collect(market,description,native)
        except ValueError as error:assert 'reconciliation' in str(error)
        else:raise AssertionError('Actual aggregate-weight mutation escaped reconciliation')
    finally:native.CP.schitat=portfolio
    return dict(native_fee_detected=True,aggregate_weight_detected=True)


def own_source_sha():
    import hashlib
    names=('synthetic','independent','features','engine','money','metrics')
    values={name:hashlib.sha256((BASE/f's5_1734_r_only_{name}.py').read_bytes()).hexdigest() for name in names}
    return hashlib.sha256(json.dumps(values,sort_keys=True).encode()).hexdigest()


def run(root,accepted):
    import s5_1734_r_runtime as R
    root=Path(root);root.mkdir(exist_ok=True)
    snapshot=R.prepare_source(root/'runtime')
    (root/'snapshot.json').write_text(json.dumps(snapshot))
    packages=json.loads((Path(accepted)/'package_imports.json').read_text())
    sys.path.append(str(R.validate_packages(packages)))
    config=R.configure_numba(root/'cache','COLD',environ={},
        context=dict(source_sha256=snapshot['full_closure_sha256'],checker_source_sha256=own_source_sha()))
    os.environ.update(config['numba_env'])
    try:
        native=R.bootstrap(root/'runtime',snapshot,packages,config)
    except ValueError as error:
        import numba
        import llvmlite.binding as llvm
        raise ValueError(str(error)+'; effective='+repr(R.effective_options(numba,llvm))) from error
    metrics_golden(native)
    reader=reader_fixtures(root,native)
    rate=rate_fixture(root,native)
    market,index,dividends=synthetic_market(native)
    from s5_1734_r_artifacts import digest
    fixture_sha256=digest(market)
    config['context']['fixture_sha256']=fixture_sha256
    descriptors=json.loads((Path(accepted)/'descriptors.json').read_text())
    definitions=[descriptors['base']]+[d['opisanie'] for d in descriptors['neighbours']]
    results=[compare(native,market,index,description,dividends) for description in definitions]
    mutations=financial_mutations(native,market,descriptors['base'])
    proof=R.cache_manifest(config,native,fixture_sha256)
    return dict(results=results,reader=reader,rate=rate,mutations=mutations,cold_proof=proof,source_sha256=snapshot['full_closure_sha256'])

def warm(root,accepted,cold_path):
    import s5_1734_r_runtime as R
    root=Path(root);cold=json.loads(Path(cold_path).read_text());proof=cold['cold_proof']
    if proof['context']['checker_source_sha256']!=own_source_sha():raise ValueError('Warm checker sources differ from cold')
    packages=json.loads((Path(accepted)/'package_imports.json').read_text())
    sys.path.append(str(R.validate_packages(packages)))
    config=R.configure_numba(root/'cache','SYNTHETIC_WARM',proof,environ={},context=proof['context'])
    os.environ.update(config['numba_env'])
    snapshot=json.loads((root/'snapshot.json').read_text())
    native=R.bootstrap(root/'runtime',snapshot,packages,config)
    market,index,dividends=synthetic_market(native)
    from s5_1734_r_artifacts import digest
    assert digest(market)==proof['context']['fixture_sha256']
    descriptors=json.loads((Path(accepted)/'descriptors.json').read_text())
    results=[compare(native,market,index,descriptors['base'],dividends)]
    assert R.cache_files(root/'cache')==proof['files']
    return dict(results=results,warm_exact=True,synthetic_only=True)


if __name__=='__main__':
    sys.path.insert(0,str(BASE))
    if sys.argv[1]=='--warm':
        output=warm(sys.argv[2],sys.argv[3],sys.argv[4]);destination=sys.argv[5]
    else:
        output=run(sys.argv[1],sys.argv[2]);destination=sys.argv[3]
    Path(destination).write_text(json.dumps(output,default=str))
