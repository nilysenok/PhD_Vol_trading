"""Reconcile the latest paired comparison, feasibility and the 650 historical decisions."""
import json
import sys
import pandas as pd
import numpy as np
from .audit import audit,HERE
from .joint import read
from .report import data


def cap():
    u=pd.read_csv(HERE/'capacity.csv',float_precision='round_trip')
    k=['signal','extra','branch','h']
    assert len(u)==2700 and not u.duplicated(k+['block']).any()
    assert ((u.low<=u.high+1e-12)&(u.error<1e-11)).all()
    assert u.tie.sum()==20 and (u[u.tie==1].high.abs()<1e-10).all()
    assert not ((u.low<=1e-10)&(u.high>=-1e-10)&(u.tie==0)).any()
    assert (u.possible==((u.low<=1e-10)&(u.tie==0))).all()
    q=u.block.str.contains('Q')
    v=u[q].groupby(k).possible.sum().to_frame('n')
    v['year']=u[~q].set_index(k).possible
    v['meets']=v.n>=np.where(v.index.get_level_values('branch')=='full',3,9)
    v['ok']=v.meets & (v.year==1)
    assert v.loc[:,:, 'T2019',:].meets.sum()==0
    assert len(v)==300
    print(v.groupby(['signal','branch','h']).agg({'n':'max','meets':'sum','ok':'sum'}))


def save(file,table):
    path=HERE/file
    body=table.to_csv(index=False)
    if sys.argv[1:]==['--write']:
        with path.open('x') as out:
            out.write(body)
    assert path.read_text()==body


def main():
    cap()
    audit(8)
    def get(w,name):
        return json.loads((HERE/f'results{w}/{name}.json').read_text())
    issued=[]
    for w in range(1,9):
        locks=get(w,'LOCK')
        rc=get(w,'RECEIPT')
        assert rc['counter_after']==245801+2700*w
        assert rc['max_pred']<1e-10 and rc['max_metric']<1e-11
        for n in range(1084+w*50,1134+w*50):
            issued.append(tuple(locks[k]['forecasts'][str(n)] for k in sorted(locks)))
    assert len(set(issued))==400
    train=get(8,'TRAIN')
    parent=get(3,'LOCK')
    details=[]
    for key,line in train.items():
        branch,block,h=key.split('_')
        assert line['parent']==parent[key]['forecasts']['1281']
        assert line['error']<1e-9 and locks[key]['history']==parent[key]['history']
        c=np.array(line['coef'])
        assert c.shape==(50,2) and (abs(c)<=1).all() and (c[:,0]>=0).all()
        assert '2015Q1' not in key or not c.any()
        assert np.all(np.add(line['above'],line['below'])<=line['issued'])
        for j in range(50):
            details.append(dict(branch=branch,block=block,h=int(h),round=1484+j,control=line['controls'][j%25],
                            side='upper' if j<25 else 'lower',nested=1434+j%25,weight=c[j,0],coef=c[j,1],
                            issued=line['issued'],**{s:line[s][j] for s in ('above','below','u','shift')}))
    def pool(name):
        return pd.concat([read(name,True),read(name)]+[
            pd.read_csv(HERE/f'results{w}/{name}.csv',float_precision='round_trip') for w in (7,8)],ignore_index=True)
    l=pool('ledger')
    keys=['branch','block','h']
    assert len(l)==35100 and (l.groupby(keys)['round'].nunique()==650).all()
    assert ((l.loss-l.gap).groupby([l[c] for c in keys]).std()<1e-12).all()
    q=l[l.block.str.contains('Q')]
    available=q.groupby(keys).agg(n_win=('win','sum'),n_q=('q_ok','sum'),gap=('gap','min'),
                                  control=('best_control','first')).reset_index()
    assert len(available)==48
    save('available.csv',available)
    other=l[keys+['round','loss']].rename(columns={'round':'nested','loss':'previous'})
    m=pd.DataFrame(details).merge(l,on=keys+['round','issued'],validate='one_to_one')
    m=m.merge(other,on=keys+['nested'],validate='many_to_one')
    assert len(m)==2700
    m['diff']=m.loss-m.previous
    save('dispersion.csv',m[keys+['round','control','side','nested','loss','previous','diff','weight','coef',
                                  'u','shift','above','below','issued','gap','win']])
    d=pool('decision')
    assert len(d)==3900
    passes=d[d.passed==1]
    print('Passes in 3900',passes.to_string(index=False))
    assert passes[['round','branch','h']].values.tolist()==[[n,'full',22] for n in (1445,1495,1520)]
    family={}
    ref=json.loads((HERE/'REFERENCE1445.json').read_text())
    for n in [1445,1495,1520]:
        w=7 if n==1445 else 8
        rec=get(w,'LOCK')
        fit=get(w,'TRAIN')
        idx=n-(1434 if w==7 else 1484)
        one={}
        for key,row in rec.items():
            if not key.endswith('_22'):
                continue
            assert fit[key]['controls'][idx%25]=='V838'
            post=row['forecasts'][str(n)]
            coef=fit[key]['coef'][idx]
            if n==1445:
                assert post==ref['locks'][key]['prediction'] and coef[0]==ref['locks'][key]['coefficient']
            one[key]=dict(prediction=post,coefficient=coef)
        assert len(one)==18
        picked=q[(q['round']==n)&(q.h==22)&(q.branch=='T2019')&(q.win==1)]
        assert sorted(picked.block)==['2015Q1','2015Q2','2015Q4','2016Q3','2017Q2']
        family[str(n)]=dict(receipt=get(w,'RECEIPT')['outputs']['LOCK.json'],locks=one)
    path=HERE/'FAMILY.json'
    body=json.dumps(dict(status='DEV_ONLY',accepted=False,source='V838',h=22,procedures=family),
                    indent=2,sort_keys=True)+'\n'
    if sys.argv[1:]==['--write-family']:
        with path.open('x') as out:
            out.write(body)
    assert path.read_text()==body
    print('Across 650',available.assign(available=available.n_win>0,possible=available.n_q>0)
          .groupby(['branch','h'])[['available','possible']].sum())
    a,_,_=data(range(1,9))
    v=a.assign(gate=(a.outer==1)&(a.breadth>=9)).groupby(['round','h'])
    result=v[['delta','vs_xp','rest5','rest3_names','rest5_xp','rest3_names_xp']].max()<-1e-12
    both=result.iloc[:,:2].all(axis=1)
    stress=result.all(axis=1)
    gate=v.gate.min()
    flags=pd.DataFrame(dict(both=both,stress=stress,gate=gate,joint=stress&gate,both_pass=v.passed.min()))
    print(flags.groupby(level=1).sum())
    print('PASS 400 new distinct histories and 35100 DEV comparisons')


if __name__=='__main__':
    if not __debug__ or sys.argv[1:] not in ([],['--write'],['--write-family']):
        raise SystemExit('Use --write then --write-family once, or no arguments to verify')
    main()
