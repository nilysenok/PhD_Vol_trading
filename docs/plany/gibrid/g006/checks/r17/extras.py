"""Required diagnostics on the same registered masks; no new rules or cuts."""
from collections import defaultdict,Counter
from fractions import Fraction as Q
from source import HERE,read_before
from evaluate_run import load,restore_query
from timeline import blocks,evaluate_mask,structural,NAMES,quarter
from engine import label
from account_r17 import PAIRS,weights,fields
from numeric import Expression as E,binary,difference
from storage import write


def run():
    if not(HERE/'own_eval_balanced/SCORED.jsonl.gz').exists():raise PermissionError('own900 seal first')
    records=[];coverage=[]
    for branch,y in [('E2016',2016),('E2018',2018)]:
        for block,c,stop in blocks(y):
            tag=branch+'_'+block
            queries=[restore_query(r)for r in load(HERE/'own'/(tag+'_predictions.jsonl.gz'))]
            labelled=label(queries,stop);rows=weights([r for r in labelled if evaluate_mask(r,c,stop)])
            # Coverage uses current membership only after every forecast is frozen.
            raw=read_before(stop);actual={(str(n),d.strftime('%Y-%m-%d'))for n,d in raw[['ticker','date']].itertuples(index=False,name=None)}
            ok={(r['ticker'],r['s'])for r in rows}
            count=Counter('no_s'if(r['ticker'],r['s'])not in actual else'ok'if(r['ticker'],r['s'])in ok else'unknown'for r in queries)
            coverage.extend(dict(branch=branch,block=block,h=22,status=k,n=v)for k,v in sorted(count.items()))
            def add(kind,rule,values,ticker='ALL'):
                records.append(dict(branch=branch,block=block,h=22,kind=kind,rule=rule,ticker=ticker,values=values))
            for k,i in [('mu0',0),('mu1',1),('muE',2)]:
                add('mean_diag',k,dict(n=len(rows),mu_zero=sum(r['answer']['mu'][i]==0 for r in rows),
                    clip_low=sum(r['answer']['mu'][i]<min(r['B'],r['XP'])for r in rows),
                    clip_high=sum(r['answer']['mu'][i]>max(r['B'],r['XP'])for r in rows)))
            valid=[r for r in queries if r['ready_T']and r['answer']['ready_meta']]
            add('feature_diag','bhat/bbar',dict(n=len(valid),zero_residual=sum(r['answer']['eta']==0 for r in valid)))
            for rule in ('S0','S1','SE','C0','C1','CE','B','XP','T'):
                add('source_reference'if rule in ('B','XP','T')else'loss',rule,dict(n=len(rows)))
            for new,base in PAIRS:
                gross=defaultdict(list);named=defaultdict(lambda:defaultdict(list));changed=set()
                for r in rows:
                    f,m=fields(r,new);g,n=fields(r,base)
                    delta=difference(binary(r['Y']),binary(f),binary(g))*r['weight'];sign=delta.sign()
                    side='up'if f>g else'down'if f<g else None
                    if side and sign:gross[side+('_gain'if sign>0 else'_harm')].append(delta if sign>0 else-delta)
                    named[r['ticker'],'groups',quarter(r['s'])]['rows'].append(r)
                    eligible=structural(r,r['answer'])and m!=n
                    if eligible:named[r['ticker'],'eligible','']['parts'].append(delta)
                    if eligible and f!=g:changed.add(r['ticker'])
                add('contrast',new+'/'+base,{field:sum(gross[field],E())for field in ('up_gain','up_harm','down_gain','down_harm')})
                if block==str(y):
                    for name in NAMES:
                        j=[];p=E()
                        for(key,group)in named.items():
                            if key[0]!=name or key[1]!='groups':continue
                            rr=group['rows'];mean=sum((binary(r['Y'])for r in rr),Q(0))/len(rr)
                            for r in rr:
                                f,_=fields(r,new);g,_=fields(r,base);f,g=map(binary,(f,g))
                                p+=difference(mean,f,g)*r['weight']
                                j.append(r['weight']*(binary(r['Y'])-mean)*(1/g-1/f))
                        add('name',new+'/'+base,dict(P=p,J=E(parts=j),eligible_gain=sum(named[name,'eligible','']['parts'],E()),eligible_changed=int(name in changed)),name)
    write(HERE/'REGISTERED_EXTRAS.jsonl.gz',records);write(HERE/'COVERAGE_OWN.jsonl.gz',coverage)
    print('REGISTERED_EXTRAS_FROZEN',len(records),'coverage',len(coverage),flush=True)

if __name__=='__main__':run()
