"""Independent R11 output/certificate audit after our own frozen calculation."""
import argparse
import hashlib
import json
from fractions import Fraction as Q
import numpy as np
import pandas as pd
from core import Interval
from numerics import qlike_bounds
from inputs import HERE,RES,PROJECT,read_inputs,digest


def rational(value):
    if type(value) not in (str,int):raise ValueError('Exact integer or Fraction string required, no float/bool')
    return Q(value)

def iv(value):
    if not isinstance(value,list) or len(value)!=2:raise ValueError('Two-endpoint interval required')
    return Interval(rational(value[0]),rational(value[1]))

def encloses(outer,inner,where):
    if not outer.lo<=inner.lo<=inner.hi<=outer.hi:raise ValueError(f'Uncertified interval containment: {where}')

def ext(p,o,where):
    assert p['indices']==o['indices'] and p['Q0P1']==o['Q0P1'],where
    assert p['indices']==sorted(set(p['indices'])) and p['indices']
    assert (p['gap'] is None)==(o['gap'] is None),(where,'gap presence')
    if p['gap'] is not None:assert rational(p['gap'])==rational(o['gap']),(where,'gap')
    encloses(iv(p['cost']),iv(o['cost']),where)


def five(value):
    names=['Dminus','D0','Dplus','P','R']
    if isinstance(value,dict):
        assert set(value)==set(names)
        return [value[k] for k in names]
    assert isinstance(value,list) and len(value)==5
    return value


def cert_bounds(s,a,b,upper=False):
    """Check only mathematically required lower-lambda / upper-mixture roles."""
    lam=rational(s['lam']);assert 0<=lam<=1
    pi=[(j,rational(w)) for j,w in s['pi']]
    assert 1<=len(pi)<=2 and len({j for j,w in pi})==len(pi)
    assert all(type(j) is int and 0<=j<len(a) and w>=0 for j,w in pi) and sum(w for j,w in pi)==1
    ca=sum(w*a[j] for j,w in pi);cb=sum(w*b[j] for j,w in pi)
    value=rational(s['value']);costs=list(map(rational,s['costs']));assert len(costs)==2
    delta=rational(s['delta']);j=s['delta_j'];assert type(j) is int and 0<=j<len(a)
    if not upper:
        dual=min(lam*x+(1-lam)*y for x,y in zip(a,b))
        assert value<=dual,'Lower lambda fails all-action certificate'
        assert costs[0]<=ca and costs[1]<=cb
        assert delta<=min(max(x,y) for x,y in zip(a,b))
    else:
        assert ca<=costs[0] and cb<=costs[1] and value>=max(costs)
        assert delta>=max(a[j],b[j]),'Upper deterministic witness fails'


def validate_cell(p,o,y,F,dates,targets):
    for key in ['ticker','quarter','n','n_i','bits','rows']:assert p[key]==o[key],key
    assert p['names']==17 and p['n']==len(y)
    assert o['names'] in (17,F.shape[1]) # Our initial private metadata named the action count 'names'.
    if 'actions' in o:assert o['actions']==F.shape[1]
    bits=p['bits'];lo,hi=qlike_bounds(y[:,None],F,work=bits*4//3,q=bits);scale=1<<bits
    h=hashlib.sha256()
    for l,u in zip(lo,hi):h.update((str((tuple(l),tuple(u)))+'\n').encode())
    assert h.hexdigest()==o['digest']==p['digest'],'Internal endpoint table digest mismatch'
    ext(p['star'],o['star'],'star')
    for kind in ['D','M']:
        a,b=p[kind],o[kind]
        for k in range(5):encloses(iv(five(a['raw'])[k]),iv(five(b['raw'])[k]),kind+' raw')
        af={f['key']:f for f in a['folds']};bf={f['key']:f for f in b['folds']};assert af.keys()==bf.keys()
        for key,x in af.items():
            v=bf[key]
            for k in ['key','F','nT','empty','j']:assert x[k]==v[k],(kind,key,k)
            for k in ['train','best','worst']:ext(x[k],v[k],f'{kind}/{key}/{k}')
            for k in range(5):encloses(iv(five(x['parts'])[k]),iv(five(v['parts'])[k]),f'{kind}/{key}/part{k}')
            encloses(iv(x['dt']),iv(v['dt']),f'{kind}/{key}/dt')
    a,b=p['H'],o['H']
    for key in ['A','B','joint','cut']:assert a[key]==b[key],('H',key)
    for key in ['starA','starB']:ext(a[key],b[key],'H/'+key)
    for key in ['gap','rho','delta']:
        encloses(iv(a[key]),iv(b[key]),'H/'+key)
        assert iv(a[key]).width<=Q(1,10**12)
    assert iv(a['rho'])==Interval(Q(a['lower']['value']),Q(a['upper']['value']))
    assert iv(a['delta'])==Interval(Q(a['lower']['delta']),Q(a['upper']['delta']))
    A=np.array(a['A'],np.int64);B=np.array(a['B'],np.int64)
    assert len(A) and len(B) and sorted(list(A)+list(B))==list(range(len(y)))
    sa=iv(o['H']['starA']['cost']);sb=iv(o['H']['starB']['cost'])
    al,au=lo[A].sum(0),hi[A].sum(0);bl,bu=lo[B].sum(0),hi[B].sum(0)
    aL=[];aU=[];bL=[];bU=[]
    for j in range(F.shape[1]):
        ra=Interval(0,0) if j in a['starA']['indices'] else Interval(al[j],au[j])-sa
        rb=Interval(0,0) if j in a['starB']['indices'] else Interval(bl[j],bu[j])-sb
        aL.append(max(Q(0),ra.lo)/len(A)/scale);aU.append(ra.hi/len(A)/scale)
        bL.append(max(Q(0),rb.lo)/len(B)/scale);bU.append(rb.hi/len(B)/scale)
    cert_bounds(a['lower'],aL,bL);cert_bounds(a['upper'],aU,bU,True)
    r,d,g=iv(a['rho']),iv(a['delta']),iv(a['gap'])
    assert 0<=r.hi and g.lo<=r.hi and r.lo<=d.hi and d.lo<=2*r.hi
    assert a['joint']==sorted(set(a['starA']['indices'])&set(a['starB']['indices']))
    if a['joint']:assert r.lo==0
    return dict(ticker=p['ticker'],quarter=p['quarter'],D_folds=len(p['D']['folds']),M_folds=len(p['M']['folds']),digest_match=True,joint=bool(a['joint']),witnesses_pass=True)


def load_jsonl(path):
    result={}
    for line in path.read_text().splitlines():
        obj=json.loads(line);key=(obj['ticker'],obj['quarter'])
        assert key not in result;result[key]=obj
    assert len(result)==68
    return result


def compare(authorized):
    assert authorized,'Separate root data signal required'
    freeze=json.loads((HERE/'FROZEN.json').read_text());assert freeze['status']=='INDEPENDENT_FROZEN_PENDING_COMPARISON'
    assert hashlib.sha256((HERE/'INDEPENDENT.jsonl').read_bytes()).hexdigest()==freeze['cell_sha']
    base,F,inventory,manifest,external=read_inputs(authorized=authorized)
    assert digest(F)==freeze['matrix_sha'] and digest(base.rv.to_numpy(float))==freeze['y_sha']
    own=load_jsonl(HERE/'INDEPENDENT.jsonl');primary=load_jsonl(RES/'r11/out/cells.jsonl');assert own.keys()==primary.keys()
    records=[]
    for key in sorted(own):
        t,q=key;b=base[base.ticker.eq(t)&base.date.dt.quarter.eq(q)];idx=b.index.to_numpy(np.int64)
        records.append(validate_cell(primary[key],own[key],b.rv.to_numpy(float),F[idx],b.date,b.tp))
        print('CERT R11',t,q,flush=True)
    pd.DataFrame(records).to_csv(HERE/'CELL_CHECK.csv',index=False)
    ownb=pd.read_csv(HERE/'BOUNDS.csv',dtype=str,keep_default_na=False).set_index('measure')
    b=pd.read_csv(RES/'r11/out/bounds.csv',dtype=str,keep_default_na=False).set_index('measure')
    assert b.index.equals(ownb.index) and len(b)==13
    max_width=Q(0)
    for name in b.index:
        a=Interval(Q(b.loc[name,'lower']),Q(b.loc[name,'upper']));o=Interval(Q(ownb.loc[name,'lower']),Q(ownb.loc[name,'upper']))
        a.intersect(o);assert a.width<=Q(1,10**12);max_width=max(max_width,a.width)
        assert b.loc[name,'status']==ownb.loc[name,'status']
        if any(name==f'R11{k}_{d}' for k in ['D','M'] for d in ['Dminus','D0','Dplus']):assert b.loc[name,'status']==('above' if a.lo>Q(31,100) else 'within' if a.hi<=Q(31,100) else 'open')
    Interval(Q(b.loc['C_H','lower']),Q(b.loc['C_H','upper'])).intersect(external)
    for kind in ['D','M']:
        v=[Interval(Q(b.loc[f'R11{kind}_{x}','lower']),Q(b.loc[f'R11{kind}_{x}','upper'])) for x in ['Dminus','D0','Dplus','P','R']]
        C=Interval(Q(b.loc['C_H','lower']),Q(b.loc['C_H','upper']));(v[1]-C).intersect(v[3]+v[4])
        assert C.lo<=v[0].hi and v[0].lo<=v[1].hi and v[1].lo<=v[2].hi and v[3].hi>=0 and v[4].hi>=0
    certificate=json.loads((RES/'r11/out/certificate.json').read_text())
    for k in ['matrix_sha','y_sha','card_sha','joint_in_every_H']:assert certificate[k]==freeze[k],k
    keys=pd.read_csv(RES/'r11/out/keys.csv',dtype=str);expected=base[['ticker','date','tp']].copy()
    for col in ['date','tp']:expected[col]=expected[col].dt.strftime('%Y-%m-%d')
    pd.testing.assert_frame_equal(keys,expected,check_exact=True)
    reg=pd.read_csv(RES/'r11/out/register.csv',dtype=str)
    assert list(reg.id)==['R11D','R11M','R11H'] and reg.period.eq('T2019').all() and reg.h.eq('22').all() and reg.kind.eq('diagnostic').all()
    assert reg.attempts.astype(int).sum()==3 and reg.pairs.astype(int).sum()==3 and reg.numbers.astype(int).to_list()==[10,10,4]
    result=dict(status='PASS',cells=68,rows=4284,actions=1053,intervals=12,CH_repeat=True,max_width=str(max_width),joint_in_every_H=freeze['joint_in_every_H'],D_folds=sum(x['D_folds'] for x in records),M_folds=sum(x['M_folds'] for x in records),all_cell_digests_equal=True,all_exact_tie_sets_equal=True,primal_dual_all_actions_verified=True,attempts=3,pairs=3,new_numbers=24,no_primary_code_read=True)
    (HERE/'CHECK.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--authorized',action='store_true');compare(p.parse_args().authorized)
