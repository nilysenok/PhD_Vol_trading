"""Physical partial48 metadata, independent neededness fixtures, saved schema."""
from copy import deepcopy
import hashlib,json
from types import SimpleNamespace
import numpy as np
import pandas as pd
import pytest
import oracle48 as O
from runtime_fixtures48 import bars
from adapter48 import module,source_frozen

def cash_proof(S):
 U=module('cel_unit44');day=np.array(['2014-12-17','2014-12-18','2015-01-20','2015-01-21'],dtype='datetime64[D]')
 b=bars([.006,.007,.79,.80],day);issues=U.cash_issues44(b,np.array([8.5,8.5,0,0]),'IRAO')
 assert issues and all(v['exposure']!=0 and np.isfinite(v['exposure']) for v in issues)
 d=issues[0]['day'];proof=dict(code='unpriceable_actual_carry',needed=True,evidence=dict(ticker='IRAO',decision_day=d,decision_key=int(np.datetime64(d,'D').astype(int))*64,issues=issues))
 return S.validate_refusal48(proof,require_context=True)

def ma_proof(S,mk,l,ratio):
 U=module('cel_unit44');b=mk.bars['H4']['IRAO'];days=b.day;window=l*ratio;n=len(days)
 valid=np.ones(n,bool);levels=np.ones((n,n),bool)
 for i in range(window-1,n):
  left=days[i-window+1:i+1];right=np.full(window,days[i],dtype='datetime64[D]')
  pair=np.asarray(U.pair_ok('IRAO',left,right,days[i],True),bool)
  levels[i,i-window+1:i+1]=pair;valid[i]=pair.all()
 with pytest.raises(O.NeededUnitRefusal) as own:O.ma_phase(b.c,l,ratio,levels)
 with pytest.raises(S.UnitRefusal48) as error:S.ma_phase(b.c,l,ratio,valid)
 p=deepcopy(error.value.record);e=p['evidence'];i=e['bar_index']
 assert own.value.evidence['index']==i and own.value.evidence['held'] is True
 left=days[i-window+1:i+1];right=np.full(window,days[i],dtype='datetime64[D]');pair=levels[i,i-window+1:i+1]
 e.update(ticker='IRAO',decision_day=str(days[i]),decision_key=int(days[i].astype(int))*64,comparison=dict(used_left_days=[str(d) for d in left],used_right_days=[str(d) for d in right],decision_day=str(days[i]),include_current=True,valid=pair.tolist()))
 return S.validate_refusal48(p,require_context=True)

def runtime_census(tmp_path,monkeypatch,blocked):
 from test_trend_cel48_units_execution import known_unit_market
 RUN=module('cel_run48');G=module('cel_grid48');S=module('cel_sel48');mk=known_unit_market()
 svod=pd.DataFrame({'ticker':['AFLT'],'record':pd.to_datetime(['2015-05-01']),'dps':[1.],'announce':pd.to_datetime([None]),'godna':[1],'godna_korr':[1]})
 bundle=SimpleNamespace(mode='razrabotka',mk=mk,svod=svod,market=lambda kind:mk)
 ledger=RUN.development_ledger48(bundle,mk.rate,tmp_path/'attempts48.jsonl','partial48')
 monkeypatch.setattr(RUN.R,'CEL',tmp_path);monkeypatch.setattr(RUN,'CENSUS48',tmp_path/'terminal_census48.json');monkeypatch.setattr(RUN,'OUTCOMES48',tmp_path/'outcomes48.json')
 saved=[];cache={};cash=None
 for point in G.krug48():
  ledger.started(point.name)
  if point.name in blocked:
   if point.fam.rstrip('0')=='G48B':
    key=(point.q48_x,point.q48_y)
    if key not in cache:cache[key]=ma_proof(S,mk,*key)
    proof=cache[key]
   else:
    if cash is None:cash=cash_proof(S)
    proof=cash
   ledger.blocked_unit(point.name,json.dumps(proof,sort_keys=True))
  else:saved.append(point.name);ledger.completed(point.name)
 outcome=RUN.outcomes48(ledger)
 census={k:v for k,v in outcome.items() if k!='completed'};census['status']='TERMINAL_CENSUS_UNFINALIZED'
 RUN.CENSUS48.write_text(json.dumps(census,allow_nan=False));RUN.OUTCOMES48.write_text(json.dumps(outcome,allow_nan=False))
 return RUN,G,ledger,outcome,saved

@pytest.mark.parametrize('which',['B8','one_dv','one_raw','all','none'])
def test_physical_census_exact24_realrows_family8_and_union(tmp_path,monkeypatch,which):
 declared=O.descriptors();allnames=[n for n,*_ in declared]
 blocked=([n for n,f,*_ in declared if f=='G48B'] if which=='B8' else [allnames[0]] if which=='one_dv' else [allnames[12]] if which=='one_raw' else allnames if which=='all' else [])
 RUN,G,ledger,out,saves=runtime_census(tmp_path,monkeypatch,blocked)
 assert out['version']=='declared24-partial-family48-v1' and out['science_sha256']=='8272049543f3c986f8cf08708beb6675b060df637f50aa419e92ca3b025761bf'
 assert out['addendum_sha256']=='df78c8708c963a20a95b83efe56fe26aadafd47457e359b72f2178bf6c371d42'
 assert out['declared24']==out['started24']==24 and out['completed_points']==out['valid_rows']==len(saves)==24-len(blocked)
 assert out['completed_names']==saves and [p['name'] for p in out['blocked_points']]==[n for n in allnames if n in blocked]
 assert RUN.attempt_count48(ledger.path,registry_names=saves)==24
 assert RUN.family_complete48(saves)==O.family_complete(saves)
 for f,known in O.family_complete(saves).items():assert out['family_eligibility'][f]['status']==('complete' if known else 'UNKNOWN/unit-incomplete')
 RUN.validate_outcomes48(out,saves,ledger_path=ledger.path)

@pytest.mark.parametrize('mutation',['sha','started','completed','proof','boolean'])
def test_outcome_mutants_fail_physical_validation(tmp_path,monkeypatch,mutation):
 RUN,G,ledger,out,saves=runtime_census(tmp_path,monkeypatch,[O.descriptors()[0][0]]);bad=deepcopy(out)
 if mutation=='sha':bad['ledger_sha256']='0'*64
 elif mutation=='started':bad['started24']=23
 elif mutation=='completed':bad['completed_names']=saves[:-1]
 elif mutation=='boolean':bad['completed']=float('nan')
 else:bad['blocked_points'][0]['refusal']['evidence']['issues'][0]['exposure']=0.
 with pytest.raises((ValueError,TypeError,KeyError)):RUN.validate_outcomes48(bad,saves,ledger_path=ledger.path)

@pytest.mark.parametrize('forbidden',[True,False,None])
def test_unfinalized_census_forbids_any_completed_key(tmp_path,monkeypatch,forbidden):
 RUN,G,ledger,out,saves=runtime_census(tmp_path,monkeypatch,[O.descriptors()[0][0]])
 values={n:1. for n in saves};edges={n:G.neighbours_names(n) for n in saves}
 actual=RUN.k_values48(values,edges)
 assert all(np.isnan(actual[n]) for n in saves if n.startswith('S4-H4') and '+mx60q50' in n)
 bad=json.loads(RUN.CENSUS48.read_text());bad['completed']=forbidden;RUN.CENSUS48.write_text(json.dumps(bad))
 with pytest.raises(ValueError):RUN.k_values48(values,edges)


def test_partial_requires_physical_outcomes_not_missing_neighbor_deletion():
 from test_trend_cel48_grid_select import rows
 G=module('cel_grid48');P=module('cel_select48');df=rows(G).iloc[1:].copy()
 with pytest.raises(ValueError):P.selection48(df,51.882352941176474,{n:53. for n in df.name})


def test_recognized_refusal_FROM_SINK_aborts_no_continuation(tmp_path,monkeypatch):
 from test_trend_cel48_storage import context,fake_financial_context,records
 RUN=module('cel_run48');G=module('cel_grid48');S=module('cel_sel48');bundle,rate,ledger=context(RUN,tmp_path,'typed_save48')
 finished,wide=fake_financial_context(RUN,bundle,monkeypatch);calls=[];sunk=[]
 v=np.ones(5,bool);v[4]=False
 with pytest.raises(S.UnitRefusal48) as error:S.ma_phase(np.arange(1.,6.),2,2,v)
 fault=error.value
 def producer(bundle,p):calls.append(p.name);return wide(),wide()
 def sink(p,wc,wn):sunk.append(p.name);raise fault
 def forbidden(*a,**kw):raise AssertionError('selection reached after save failure')
 monkeypatch.setattr(RUN.R13,'wides13',producer);monkeypatch.setattr(RUN.PICK,'selection48',forbidden)
 with pytest.raises(S.UnitRefusal48):RUN.run_krug48(bundle,rate,pd.DataFrame(),51.882352941176474,log=lambda *a:None,ledger=ledger,series_sink=sink)
 assert calls==[G.CONTROL,G.krug48()[0].name] and sunk==[G.krug48()[0].name]
 assert [r['status'] for r in records(ledger.path)]==['started'] and not (tmp_path/'outcomes48.json').exists()


def test_saved_allblocked_empty_selection_typed_NONE(tmp_path,monkeypatch):
 from test_trend_cel48_grid_select import rows
 RUN,G,ledger,out,saves=runtime_census(tmp_path,monkeypatch,[n for n,*_ in O.descriptors()]);P=module('cel_select48')
 selection=P.selection48(rows(G).iloc[:0],51.882352941176474,{},outcomes=out);path=tmp_path/'selection48.csv';selection.to_csv(path,index=False)
 saved=P.load_selection48(path,outcomes=out);chosen,none,dropped=P.select48(saved)
 assert chosen=={} and set(none)==set(O.SPECS) and len(selection)==0 and saved.eligible.dtype.kind=='b'
 with pytest.raises(ValueError):P.select48(pd.read_csv(path,keep_default_na=False))


def test_saved_partial_UNKNOWN_K_can_render_without_zero(tmp_path,monkeypatch):
 from test_trend_cel48_grid_select import rows
 RUN,G,ledger,out,saves=runtime_census(tmp_path,monkeypatch,[O.descriptors()[0][0]])
 P=module('cel_select48');DOC=module('cel_doc48');df=rows(G);df=df[df.name.isin(saves)].copy();df.loc[df.fam.str.rstrip('0')=='G48A','K_k']=np.nan
 selection=P.selection48(df,51.882352941176474,{n:53. for n in saves},outcomes=out)
 assert selection.loc[selection.fam=='G48A','K_orig_k'].isna().all()
 path=tmp_path/'selection48.csv';selection.to_csv(path,index=False);monkeypatch.setattr(DOC,'SELECTION48',path)
 for key,value in dict(krug=48,ret=20.,expo=.3,tpy_k=10.,dd_port=-3.,ret_next=20.).items():df[key]=value
 monkeypatch.setattr(DOC.KAL,'dev_factor',lambda:1.)
 text=DOC.build(df,stats={},control={'wr_orig':51.882352941176474,'sha256':'0'*64,'comparison_wr_orig':52.57,'comparison_sha256':'1'*64},outcomes=out)
 assert isinstance(text,str) and 'UNKNOWN' in text

@pytest.mark.parametrize('which',['missing_census','corrupt_empty_nonzero'])
def test_saved_missing_census_or_empty_nonzero_refused(tmp_path,monkeypatch,which):
 from test_trend_cel48_grid_select import rows
 blocked=[n for n,*_ in O.descriptors()] if which=='missing_census' else []
 RUN,G,ledger,out,saves=runtime_census(tmp_path,monkeypatch,blocked);P=module('cel_select48');df=rows(G);df=df[df.name.isin(saves)]
 selection=P.selection48(df,51.882352941176474,{n:53. for n in saves},outcomes=out);path=tmp_path/'corrupt.csv';selection.iloc[:0].to_csv(path,index=False)
 if which=='missing_census':RUN.CENSUS48.unlink()
 with pytest.raises((ValueError,FileNotFoundError)):P.load_selection48(path,outcomes=out)
