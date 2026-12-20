"""Trading income separated from interest and compared on shared dates."""
import json
import sys
import numpy as np
from k12dev import TEMP,HERE,attempt,panel,sha,write
from book import matrices,Scenario


def totals(p,net,exp):
    assert exp.max()<=1
    free=(1-exp)*p.rf
    trade=net/1e7
    total=trade+free
    years=((p.days[-1]-p.days[0]).days+1)/365.25
    scale=100/years
    extra=total-p.rf
    return dict(trading=trade.sum()*scale,interest=free.sum()*scale,
                total=total.sum()*scale,excess=extra.sum()*scale,passive=p.rf.sum()*scale,
                sharpe=extra.mean()/total.std(ddof=1)*np.sqrt(len(net)/years))


def main(out):
    import control_dev as c
    p=panel()
    proof={r['id']:r['output'] for r in map(json.loads,(HERE/'journal.jsonl').read_text().splitlines())
           if r['state']=='COMPLETE'}
    assert sha(HERE/'ATTRIBUTION.json')==proof['bridge01']['attribution.json']
    prior=json.loads((HERE/'ATTRIBUTION.json').read_text())
    for name in ('10m','1d'):
        for index in (False,True):
            file=c.bars._put(name,'razrabotka',None,index)
            assert sha(file)==prior['inputs'][file.name]
    results,check=c.baseline()
    bi=results[0]
    assert p.days.equals(bi.port.index)
    base=bi.port.trading_ret.to_numpy()*1e7
    exposed=bi.port.ekspoziciya.to_numpy()
    assert np.allclose(bi.port.total_ret,base/1e7+(1-exposed)*p.rf,rtol=0,atol=1.e-12)
    live=(base!=0)|(exposed>0)
    data={'BI03':totals(p,base,exposed)}
    for name in ['84C','90A','97A']:
        run=prior[name]['source']
        for filename in ['base.npz','late.npz','summary.json']:
            assert sha(TEMP/run/filename)==proof[run][filename]
        with np.load(TEMP/run/'base.npz') as row:
            b=row[name[-1]]
            a=matrices(p,b,Scenario())
        net=a['net'].sum(1)/100
        exp=a['exp'].mean(1)
        active=a['active'].any(1)
        d=totals(p,net,exp)
        ref=json.loads((TEMP/run/'summary.json').read_text())['scenarios']['base']['arms'][name[-1]]
        for k,r in [('interest','free_annual_pct'),('trading','annual_pct'),('sharpe','sharpe')]:
            assert abs(d[k]-ref[r])<1e-8
        for period,mask in [('all',np.ones_like(live)),('after2016',p.days.year>=2017)]:
            parts={}
            for tag,z in [('both',active&live),('only_model',active&~live),
                          ('only_BI03',live&~active),('neither',~live&~active)]:
                keep=mask&z
                parts[tag]=[keep.sum(),net[keep].sum(),base[keep].sum(),(net[keep]-base[keep]).sum()]
            assert sum(v[0] for v in parts.values())==mask.sum()
            assert abs(sum(v[3] for v in parts.values())-(net-base)[mask].sum())<1.e-6
            d[period]=parts
        with np.load(TEMP/run/'late.npz') as later:
            z=later[name[-1]]
        assert np.array_equal(b['day'],z['day']) and np.array_equal(b['j'],z['j'])
        both=(b['q']>0)&(z['q']>0)
        stable=(b['sell']==z['sell'])&both
        assert np.array_equal(b['x'][stable],z['x'][stable])
        q=np.minimum(b['q'],z['q'])
        d['late']=dict(common=both.sum(),stable=stable.sum(),
                       delay_cost=(q[stable]*(z['o'][stable]-b['o'][stable])).sum(),
                       changed_total=(b['net'].sum()-z['net'].sum())/100)
        data[name]=d
    write(out/'common.json',data)
    for k,v in data.items():
        print(k,[round(v[n],5) for n in ('trading','interest','total','excess','passive','sharpe')])
        print(v.get('all'),v.get('late'))


if __name__=='__main__':
    with attempt(sys.argv[1],['common_days.py','ATTRIBUTION.json','book.py','control_dev.py','RESULTS.csv']) as out:
        main(out)
