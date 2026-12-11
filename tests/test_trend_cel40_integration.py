"""Round40 atomic storage and synthetic opening integration on temporary data."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import pytest
ROOT=Path('/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_trend')
sys.path.insert(0,str(ROOT/'scripts/trend'));sys.path.insert(0,str(ROOT/'tests'))
import cel_grid40 as G
import cel_cmd40 as C
import cel_run40 as RUN
import cel_run9 as R9
import cel_run as R
import cel_vorota as V
from test_trend_cel38 import synthetic_registry


def rows40(monkeypatch):
    monkeypatch.setattr(R9.KAL,'dev_factor',lambda:1.)
    previous,_=synthetic_registry();template=previous.iloc[0].to_dict();rows=[]
    for i,p in enumerate(G.krug40()):
        rows.append({**template,'name':p.name,'fam':p.fam,'base':p.base,'strat':p.strat,'wts':p.wts,
                     'num':len(previous)+i+1,'krug':40,'ret':20.,'ret_k':20.,'mera':0.,'mera_t':0.,'mera_k':0.,'K_k':0.})
    df=RUN.add_k40(pd.DataFrame(rows),previous)
    return previous,R9.add_kal9(df,previous)


def test_append24_preserves_old_bytes_and_refuses_repeat_or_stale_snapshot(tmp_path,monkeypatch):
    previous,df=rows40(monkeypatch);path=tmp_path/'reestr.csv'
    previous[R9.COLS9].to_csv(path,index=False);snapshot=path.read_bytes()
    C.append40(df,path,snapshot);after=path.read_bytes()
    assert after.startswith(snapshot) and len(pd.read_csv(path))==len(previous)+24
    assert list(pd.read_csv(path).name[-24:])==[p.name for p in G.krug40()]
    for snap in (snapshot,after):
        with pytest.raises(ValueError):C.append40(df,path,snap)
        assert path.read_bytes()==after


def test_bad_last_row_never_partially_appends_or_redefines_existing_trial(tmp_path,monkeypatch):
    previous,df=rows40(monkeypatch);path=tmp_path/'reestr.csv'
    previous[R9.COLS9].to_csv(path,index=False);snapshot=path.read_bytes()
    bads=[df.iloc[:-1].copy()]
    for col,value in [('name',G.S4X),('fam','G40Z'),('ret_k',np.nan),('num',9999),('K_k',99.)]:
        d=df.copy();d.loc[d.index[-1],col]=value;bads.append(d)
    for d in bads:
        with pytest.raises(ValueError):C.append40(d,path,snapshot)
        assert path.read_bytes()==snapshot


def test_measure_control_uses_exact_legacy_mean17_not_active_or_literal_51_88(tmp_path):
    from test_trend_cel40 import small_wide
    w=small_wide();path=tmp_path/'control.parquet'
    # save_series defaults to development years; synthetic frame uses its own explicit bounds.
    R.save_series(path,w,w,win=(pd.Timestamp('2020-01-01'),pd.Timestamp('2020-02-09')))
    result=C.measure_control(path)
    assert result['wr_orig']==pytest.approx(55*16/17) and result['wr_orig']!=55.
    import hashlib
    assert result['sha256']==hashlib.sha256(path.read_bytes()).hexdigest()


def synthetic_timed_gate(mode):
    import cel_dannye as D
    import cel_dannye3 as D3
    import cel_dannye40 as T
    from trend_gate_fixture3839 import integration_gate_market,frame
    mk=integration_gate_market(mode);h,_=frame()
    h=h.sort_values(['ticker','datetime']).reset_index(drop=True).copy()
    # Known zero opening gap, but real intraday movement and the same2021 reset.
    # This admits a new C episode after warm-up; signed/nonzero gaps are tested separately.
    group=h.groupby(['ticker',h.datetime.dt.normalize()],sort=False)
    last=group['close'].last();prior=last.groupby(level=0).shift()
    first=group.head(1).index
    h.loc[first,'open']=prior.fillna(last).to_numpy()
    h['high']=np.maximum(h.high,h.open);h['low']=np.minimum(h.low,h.open)
    # A fully observed intraday warm-up reset re-arms SMA only after rising history.
    flash=h.datetime.between('2021-11-15 10:00:00','2021-11-15 13:00:00')
    h.loc[flash,'close']*=.5
    h['low']=np.minimum(h.low,h.close)
    dated=D3.build_market3(h,pd.Series(mk.ref['idx'][1],index=pd.DatetimeIndex(mk.ref['idx'][0])),mode,D.last_day(mode),mk.rate)
    return T.attach_time40(dated,h)


@pytest.mark.parametrize('fam,w,q,suffix',[('G40A',5,42,'+dv'),('G40B',63,10,'+dv'),('G40C',28,100,'+exd'),('G40A',5,42,'+exd')])
def test_synthetic_gates_new_name_and_exd_have_old_output_contract(tmp_path,monkeypatch,fam,w,q,suffix):
    from test_trend_cel12 import open_kw
    from trend_gate_fixture3839 import actual_performance_rate
    from test_trend_cel3839_fixture import oracle
    import cel_kal as K,cel_kalchk as KC,cel_bd as BD
    s4=G.make40(fam,w,q).name[:-3]+suffix
    s3=G.S3H if suffix=='+dv' else G.S3H[:-3]+'+exd'
    rate=actual_performance_rate();mp=pytest.MonkeyPatch()
    try:
        seen,kw=open_kw(tmp_path,mp,s3,s4,kr=rate);kw['loader3']=synthetic_timed_gate
        row=V.open_pair(s3,s4,**kw)
    finally:mp.undo()
    assert seen==[('vorota',True)] and row['num']==1
    dop=V.read_dop(tmp_path/V.DOP_NAME)[1]
    assert KC.check_vorota_k(tmp_path/'vorota.csv',tmp_path/K.NAME,dop,actual_performance_rate())==[]
    assert BD.check_bd(tmp_path/'vorota.csv',tmp_path/BD.NAME,actual_performance_rate())==[]
    saved=K.read_csv_rows(tmp_path/K.NAME)
    for strat,name in [('S3',s3),('S4',s4)]:
        assert all(np.isfinite(row[f'{strat}_{metric}']) for metric in ('sharpe','ret','dd','wr'))
        wide=R.load_series(tmp_path/'vorota'/'1'/(name+'.parquet'))[0]
        assert np.any(wide.P!=0) and all(np.array_equal(wide.M[:,0],wide.M[:,j]) for j in range(17))
        for period,start,end,years in K.PERIODS[:2]:
            expected=oracle(wide,rate,start,end,years)
            actual=next(z for z in saved if z['period']==period)
            for field,value in expected.items():assert float(actual[strat+'_'+field])==pytest.approx(value,abs=1e-8)
    assert (tmp_path/'vorota'/'1'/(s4+'.parquet')).exists()


def test_bad_40_names_and_mixed_strategy_rejected_before_loading(tmp_path):
    p=G.make40('G40B',63,10).name
    kw=dict(propusk=tmp_path/'p.csv',vorota=tmp_path/'v.csv',outroot=tmp_path/'out')
    for s3,s4 in [(G.S3H,p+'x'),(p,p),(G.S3H,p.replace('smre63k10','smre63k11'))]:
        with pytest.raises(SystemExit):V.open_pair(s3,s4,**kw)


def test_check_svod_itog_on_copy_after_40_synthetic_opening(tmp_path_factory,monkeypatch,capsys):
    # Deferred until integration: this test copies old saved openings, never loads bars.
    import cel as CEL
    import cel_svod as SV
    import cel_itog3 as IT3
    import cel_itog as IT
    import cel_itog2 as IT2
    from test_trend_cel14 import copy_dir
    from test_trend_cel12 import open_kw,gate_market17
    tmp=tmp_path_factory.mktemp('cel40integration');copy_dir(R.CEL,tmp)
    opened={(r['s3'],r['s4']) for r in V.read_rows(tmp/'vorota.csv')}
    free=next(p.name for p in G.dv_points() if (G.S3H,p.name) not in opened)
    from trend_gate_fixture3839 import actual_performance_rate
    rate=actual_performance_rate();mp=pytest.MonkeyPatch();rows=[]
    try:
        for s3,s4 in [(G.S3H,free),(G.S3H[:-3]+'+exd',free[:-3]+'+exd')]:
            _,kw=open_kw(tmp,mp,s3,s4,kr=rate)
            kw.update(propusk=tmp/'propuska.csv',vorota=tmp/'vorota.csv',outroot=tmp/'vorota',loader3=synthetic_timed_gate)
            rows.append(V.open_pair(s3,s4,**kw))
    finally:mp.undo()
    monkeypatch.setattr(V,'VOROTA',tmp/'vorota.csv');monkeypatch.setattr(R,'CEL',tmp)
    assert SV.cmd_svod(path=tmp/'svod40.md')['open']==rows[-1]['num']
    result=IT3.cmd_itog3(rows[0]['num'],path=tmp/'itog40.md',journal=tmp/'ustoj.csv',now='2026-12-11 12:00:00')
    assert result['twin']==rows[-1]['num'] and IT.check_itog()==[] and IT2.check_itog2()==[]
    CEL.cmd_check();assert capsys.readouterr().out.strip().endswith('OK')


def test_verify_control_checks_both_exact_s4x_names_close_next_and_every_field(monkeypatch):
    import copy
    from types import SimpleNamespace
    names=(G.S4X,G.S4X[:-3]);calls=[]
    dates=np.array(['2014-12-30','2015-01-05','2015-01-06'],dtype='datetime64[D]')
    def pair(name,saved=False):
        result=[]
        for mode in range(2):
            data={k:np.arange(51,dtype=float).reshape(3,17)/100+(j+1)+mode+names.index(name)
                  for j,k in enumerate(('P','G','C','E'))}
            data['M']=(np.arange(51).reshape(3,17)+mode)%2==0
            data.update(dates=dates,scale=17/3)
            if saved:
                data={k:(v[1:].copy() if isinstance(v,np.ndarray) else v) for k,v in data.items()}
            result.append(SimpleNamespace(**data))
        return tuple(result)
    def live(bundle,pt):
        assert pt.name in names and pt.quality_kind=='' and pt.wp==pt.wp_win==pt.wp_level_pct==0
        calls.append(pt.name);return pair(pt.name)
    def load(path):
        name=Path(path).parent.name
        assert name in names;return pair(name,True)
    monkeypatch.setattr(C.R13,'wides13',live);monkeypatch.setattr(C.R,'load_series',load)
    C.verify_control(object())
    assert calls==list(names)
    for name in names:
        for mode in (0,1):
            for key in ('P','G','C','E','M','scale'):
                def corrupt(path,name=name,mode=mode,key=key):
                    result=copy.deepcopy(load(path))
                    if Path(path).parent.name==name:
                        if key=='scale':result[mode].scale+=.1
                        elif key=='M':result[mode].M[0,0]^=True
                        else:getattr(result[mode],key)[0,0]+=.001
                    return result
                with monkeypatch.context() as m:
                    m.setattr(C.R,'load_series',corrupt)
                    with pytest.raises(ValueError):C.verify_control(object())


def test_default_gap_gate_loader_dispatch_is_bounded_private_but_old_pairs_unchanged(monkeypatch):
    import cel_dannye3 as D3
    import cel_dannye40 as D40
    seen=[];sentinel=object()
    def gapload(mode):seen.append(('private40',mode));return sentinel
    monkeypatch.setattr(D40,'load_market40',gapload)
    gap=G.make40('G40C',28,100)
    plain=G.all_by_name40()[G.S4X]
    result=V.load_gate_market(plain,gap,None,D3.load_market3)
    assert result=={'dh':sentinel} and seen==[('private40','vorota')]
    custom=lambda mode:(seen.append(('custom',mode)),sentinel)[1]
    assert V.load_gate_market(plain,gap,None,custom)=={'dh':sentinel}
    assert seen[-1]==('custom','vorota')
    assert V.load_gate_market(plain,plain,None,custom)=={'dh':sentinel}
    assert seen[-1]==('custom','vorota')
