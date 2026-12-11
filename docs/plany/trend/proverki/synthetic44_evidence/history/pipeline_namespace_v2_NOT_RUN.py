"""Atomic storage, control safety and money semantics; synthetic only."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import hashlib
import numpy as np
import pandas as pd
import pytest
from adapter44 import module
from oracle44 import scalar_execution

G=module('cel_grid44');C=module('cel_cmd44');RUN=module('cel_run44')
R=module('cel_run');R9=module('cel_run9');M=module('cel_metr')


def rows44(monkeypatch):
    # Existing purely synthetic old-grid fixture; no loader or real registry.
    from test_trend_cel38 import synthetic_registry
    monkeypatch.setattr(R9.KAL,'dev_factor',lambda:1.)
    previous,_=synthetic_registry()
    template=previous.iloc[0].to_dict();values=[]
    for i,p in enumerate(G.krug44(),len(previous)+1):
        values.append({**template,'name':p.name,'fam':p.fam,'base':p.base,
                       'strat':p.strat,'wts':p.wts,'num':i,'krug':44,
                       'ret':20.,'ret_k':20.,'mera':0.,'mera_t':0.,'mera_k':0.,'K_k':0.})
    df=RUN.add_k44(pd.DataFrame(values),previous)
    return previous,R9.add_kal9(df,previous)


def test_atomic_append24_exact_prefix_repeat_and_stale_refused(tmp_path,monkeypatch):
    previous,df=rows44(monkeypatch);path=tmp_path/'registry.csv'
    previous[R9.COLS9].to_csv(path,index=False);snapshot=path.read_bytes()
    C.append44(df,path,snapshot);after=path.read_bytes()
    assert after.startswith(snapshot)
    saved=pd.read_csv(path)
    assert len(saved)==len(previous)+24
    assert list(saved.name[-24:])==[p.name for p in G.krug44()]
    for snap in (snapshot,after):
        with pytest.raises(ValueError):C.append44(df,path,snap)
        assert path.read_bytes()==after


@pytest.mark.parametrize('column,value',[('name','duplicate_bad'),('num',9999),
    ('fam','G44Z'),('ret_k',np.nan),('K_k',99.),('krug',43),('admitted',False)])
def test_bad_last_row_never_partially_writes(tmp_path,monkeypatch,column,value):
    previous,df=rows44(monkeypatch);path=tmp_path/'registry.csv'
    previous[R9.COLS9].to_csv(path,index=False);snapshot=path.read_bytes()
    df.loc[df.index[-1],column]=value
    with pytest.raises((ValueError,SystemExit,KeyError)):
        C.append44(df,path,snapshot)
    assert path.read_bytes()==snapshot


def control_pair(name, saved=False):
    names=(G.S4X,G.S4X[:-3],G.CONTROL)
    dates=np.array(['2014-12-30','2015-01-05','2015-01-06'],dtype='datetime64[D]')
    out=[]
    for mode in (0,1):
        fields={key:np.arange(51,dtype=float).reshape(3,17)/100+j+mode+names.index(name)
                for j,key in enumerate(('P','G','C','E'),1)}
        fields['M']=(np.arange(51).reshape(3,17)+mode)%2==0
        fields.update(dates=dates,scale=17/3)
        if saved:
            fields={key:value[1:].copy() if isinstance(value,np.ndarray) else value for key,value in fields.items()}
        out.append(SimpleNamespace(**fields))
    return tuple(out)


def test_verify_control_preserves_C02_WPA504_instead_of_zero_fallback(monkeypatch):
    calls=[]
    def live(bundle,pt):
        calls.append(pt.name)
        if pt.name==G.CONTROL:
            assert pt.wp_win==504 and pt.wp_level_pct==50
        else:
            assert pt.wp_win==0 and pt.wp_level_pct==0
        assert not pt.q44_kind
        return control_pair(pt.name)
    def load(path):return control_pair(Path(path).parent.name,True)
    monkeypatch.setattr(C.R13,'wides13',live)
    monkeypatch.setattr(C.R,'load_series',load)
    C.verify_control(object())
    assert calls==[G.S4X,G.S4X[:-3],G.CONTROL]


@pytest.mark.parametrize('mode',[0,1])
@pytest.mark.parametrize('key',['P','G','C','E','M','scale'])
def test_control_corruption_in_either_execution_is_rejected(monkeypatch,mode,key):
    monkeypatch.setattr(C.R13,'wides13',lambda bundle,pt:control_pair(pt.name))
    def broken(path):
        result=control_pair(Path(path).parent.name,True)
        if Path(path).parent.name==G.CONTROL:
            if key=='scale':result[mode].scale+=.1
            elif key=='M':result[mode].M[0,0]^=True
            else:getattr(result[mode],key)[0,0]+=.001
        return result
    monkeypatch.setattr(C.R,'load_series',broken)
    with pytest.raises(ValueError):C.verify_control(object())


def test_measure_control_reports_old_floor_and_new_comparison_separately(tmp_path,monkeypatch):
    import cel_select44 as PICK
    monkeypatch.setattr(R,'CEL',tmp_path)
    old=tmp_path/G.S4X/'daily.parquet';new=tmp_path/G.CONTROL/'daily.parquet'
    for p in (old,new):p.parent.mkdir(parents=True);p.write_bytes(p.parent.name.encode())
    dates=np.array(['2020-01-01'],dtype='datetime64[D]')
    monkeypatch.setattr(R,'load_series',lambda path:(SimpleNamespace(dates=dates,marker=Path(path).parent.name),None))
    values={G.S4X:51.882352941176464,G.CONTROL:52.57058823529412}
    monkeypatch.setattr(PICK,'orig_share',lambda w,mask:values[w.marker])
    result=C.measure_control(old)
    assert result['name']==G.S4X and result['comparison_name']==G.CONTROL
    assert result['wr_orig']==values[G.S4X]
    assert result['comparison_wr_orig']==values[G.CONTROL]
    assert result['sha256']==hashlib.sha256(old.read_bytes()).hexdigest()
    assert result['comparison_sha256']==hashlib.sha256(new.read_bytes()).hexdigest()


def test_original17_zero_inactive_is_not_active_only():
    import cel_select44 as PICK
    n=40;dates=np.datetime64('2020-01-01')+np.arange(n).astype('timedelta64[D]')
    P=np.ones((n,17));P[:,-1]=0
    GROSS=np.tile(np.r_[np.full(22,.01),np.full(18,-.01)][:,None],(1,17));GROSS[:,-1]=0
    z=np.zeros_like(P)
    w=M.Wide(dates,P,GROSS,z,z,z,np.ones_like(P,bool))
    # Same rounded55% in each active ticker, inactive contributes0 to mean17.
    assert PICK.orig_share(w,np.ones(n,bool))==pytest.approx(55*16/17)


def test_bar_money_and_next_gap_match_own_scalar_oracle():
    c=np.array([100,100,90,91,92.]);o=np.array([100,100,90,90,91.])
    s=np.array([1,1,0,1,0.]);dv=np.array([0,0,8.7,0,0.])
    day=np.arange(5)
    b=SimpleNamespace(c=c,o=o,rc=None,ro=None,cm=None,xc=None,div=dv,
                      didx=day,days=day)
    expected=scalar_execution(c,o,s,dv)
    got=M.bar_series(b,s)
    for key in ('g_close','g_next','cost','entries'):
        assert np.allclose(got[key],expected[key],atol=1e-12,rtol=0)
    assert np.array_equal(got['pos'],expected['p'])


def synthetic_bundle(mk,mode):
    import cel_div as DIV
    # Explicit synthetic cash; never fall back to production DIV.read_svod.
    svod=pd.DataFrame([('AFLT',pd.Timestamp('2023-05-10'),8.,
                       pd.Timestamp('2023-04-01'),1,1)],columns=DIV.COLS)
    return R9.Bundle(mk,mode,svod=svod)


def protocol_development_context(tmp,name,monkeypatch):
    """Explicit fake development input for report protocol BEFORE real44 count.

    Does not claim strategy44 generated these positions. Real has_dev,
    reports and canonical CHECK stay intact; only the report's input
    registry accessor points to this explicit TEMP development context.
    """
    import cel_svod as SV
    import cel_dannye as D
    previous=SV.read_reestr_all()
    if name in set(previous.name):
        return  # Canonical post-integration fixture uses its existing input.
    n=40;dates=np.datetime64('2020-01-01')+np.arange(n).astype('timedelta64[D]')
    p=np.zeros((n,17));p[:,:4]=17/4
    gross=np.zeros_like(p)
    gross[:,:4]=np.r_[np.full(22,.01),np.full(18,-.01)][:,None]
    z=np.zeros_like(p);w=M.Wide(dates,p,gross,z,z,z,np.ones_like(p,bool),17/4)
    R.save_series(tmp/name/'daily.parquet',w,w,win=(pd.Timestamp(dates[0]),pd.Timestamp(dates[-1])))
    mask=np.ones(n,bool);values=M.indicators(w,mask,D.read_rate('razrabotka'),D.TICKERS)
    kal=R9.KAL.stats_kal(w,mask,7.);pt=G.all_by_name44()[name]
    item=previous.loc[previous.strat=='S4'].iloc[0].to_dict()
    item.update(num=len(previous)+1,name=name,fam=pt.fam,base=pt.base,wts=pt.wts,
                krug=44,strat='S4',**values,ret_k=kal['ret_k'],tpy_k=kal['tpy_k'])
    item.update(wr_t=kal['wr_t'],**{'lag_'+k:v for k,v in M.lags('S4',values).items()})
    item.update(mera_k=M.mera('S4',{'sharpe':values['sharpe'],'ret':kal['ret_k'],
                                  'dd':values['dd'],'wr':kal['wr_t']}))
    explicit=pd.concat([previous,pd.DataFrame([item])],ignore_index=True)
    path=tmp/'protocol_fake_development.csv';explicit.to_csv(path,index=False)
    monkeypatch.setattr(SV,'read_reestr_all',lambda:R.read_reestr(path,last_krug=44))


def test_fullcopy_open_svod_itog_and_check_without_ROOTwrites(tmp_path_factory,monkeypatch,capsys):
    import cel as CEL
    import cel_vorota as V
    import cel_svod as SV
    import cel_itog3 as IT3
    import cel_itog as IT
    import cel_itog2 as IT2
    from adapter44 import ROOT
    from test_trend_cel14 import copy_dir
    from test_trend_cel12 import open_kw
    from trend_gate_fixture3839 import integration_gate_market,actual_performance_rate
    protect=[R.REESTR,V.VOROTA,ROOT/'docs/plany/trend/CEL_SVOD.md',
             ROOT/'docs/plany/trend/CEL_ITOG3.md']
    before={p:hashlib.sha256(p.read_bytes()).hexdigest() for p in protect}
    tmp=tmp_path_factory.mktemp('cel44integration');copy_dir(R.CEL,tmp)
    opened={(r['s3'],r['s4']) for r in V.read_rows(tmp/'vorota.csv')}
    free=next(p.name for p in G.dv_points()
              if p.fam=='G44A' and (G.S3H,p.name) not in opened)
    rate=actual_performance_rate();mp=pytest.MonkeyPatch();result=[]
    try:
        for s3,s4 in [(G.S3H,free),(G.S3H[:-3]+'+exd',free[:-3]+'+exd')]:
            _,kw=open_kw(tmp,mp,s3,s4,kr=rate)
            kw.update(propusk=tmp/'propuska.csv',vorota=tmp/'vorota.csv',
                      outroot=tmp/'vorota',loader3=integration_gate_market)
            result.append(V.open_pair(s3,s4,bundle_factory=synthetic_bundle,**kw))
    finally:
        mp.undo()
    monkeypatch.setattr(V,'VOROTA',tmp/'vorota.csv')
    monkeypatch.setattr(R,'CEL',tmp)
    # Protocol development is a separate explicit input namespace. It must
    # not appear among canonical legacy strategy directories audited by
    # check_saved against the REAL canonical registry, which has no44 yet.
    report_tmp=tmp_path_factory.mktemp('cel44reportcontext')
    copy_dir(tmp,report_tmp)
    with monkeypatch.context() as report_context:
        report_context.setattr(R,'CEL',report_tmp)
        protocol_development_context(report_tmp,free,report_context)
        assert SV.cmd_svod(path=tmp/'svod44.md')['open']==result[-1]['num']
        report=IT3.cmd_itog3(result[0]['num'],path=tmp/'itog44.md',
                            journal=tmp/'ustoj.csv',now='2026-12-11 12:00:00')
        assert report['twin']==result[-1]['num']
        assert IT.check_itog()==[] and IT2.check_itog2()==[]
    assert R.CEL==tmp
    CEL.cmd_check()
    assert capsys.readouterr().out.strip().endswith('OK')
    assert {p:hashlib.sha256(p.read_bytes()).hexdigest() for p in protect}==before
