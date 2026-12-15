"""Registered R18 evaluation of own18 immutable forecasts; no author import."""
from collections import defaultdict,Counter
from pathlib import Path
from fractions import Fraction as Q
from eval_guard18 import require
from source18 import HERE,read_before
from read_own18 import queries,models
from pipeline18 import label,eval_mask
from timeline import blocks
from composition import NAMES
from stats18 import weighted,MODELS
from ledger18 import block as score
from public18 import canonical
from numeric import Expression as E,binary,difference
from export18 import metric
from serialize18 import flatten
from storage18 import write,checksum
from decision18 import decision,verdict


def labelled(qq,stop):
    require();raw=read_before(stop);axes={}
    for n in NAMES:
        g=raw[raw.ticker==n];axes[n]=(g.date.dt.strftime('%Y-%m-%d').tolist(),g.rv.tolist())
    return label(qq,axes),{(str(n),d.strftime('%Y-%m-%d'))for n,d in raw[['ticker','date']].itertuples(index=False,name=None)}


def date_rows(rr,branch,bl):
    out=[]
    for menu in ('S','C'):
        for new,base in [('J','R'),('J','E'),('J','L'),('E','R'),('L','R'),('E','L')]:
            acc=defaultdict(list);i,j=MODELS.index(new),MODELS.index(base)
            for r in rr:
                a=r['answer'];acc[r['tp']].append(difference(binary(r['Y']),binary(a[menu][i]),binary(a[menu][j]))*r['weight'])
            for tp,parts in sorted(acc.items()):out.append(dict(branch=branch,block=bl,h=22,menu=menu,comparison=new+'/'+base,tp=tp,**flatten({'D':sum(parts,E())})))
    return out


def run():
    require();root=HERE/'own_eval';root.mkdir(exist_ok=False)
    all_records=[];decisions=[];dates=[];coverage=[]
    for branch,y in [('E2016',2016),('E2018',2018)]:
        for bl,cut,stop in blocks(y):
            tag=branch+'_'+bl;qq=queries(branch,bl);mm=models(branch,bl)
            ll,actual=labelled(qq,stop);rr=[r for r in ll if eval_mask(r,cut,stop)]
            records=score(rr,qq,mm,branch,bl,bl==str(y),admitted=True)
            # The entire registered block is written once and never replaced.
            exported=canonical(records);write(root/(tag+'_ledger.jsonl.gz'),exported);all_records.extend(exported)
            wr=weighted(rr)
            if wr is None:
                dec=dict(status='unavailable',reason='empty_eval_name',novel_names=None,common_winners=None)
            else:
                cc={};means={}
                for r in records:
                    kind,rule=r['key'][3:5]
                    if kind=='contrast':
                        menu,pair=rule.split(':');new,base=pair.split('/');cc[menu,new,base]=r['values']
                    if kind=='mean_diag':means[rule[3:]]=r['values']
                dec=decision(wr,mm,cc,means,bl==str(y))
                if bl==str(y):dates.extend(date_rows(wr,branch,bl))
            decisions.append(dict(branch=branch,block=bl,h=22,**dec))
            good={(r['ticker'],r['s'])for r in rr};counts=Counter('no_s'if(r['ticker'],r['s'])not in actual else'eval'if(r['ticker'],r['s'])in good else'not_eval'for r in qq)
            coverage.append(dict(stage='evaluate',branch=branch,block=bl,h=22,queries=len(qq),n_eval=len(rr),**counts))
            print('OWN_R18_BLOCK_SCORED',tag,'records',len(exported),flush=True)
    if len(all_records)!=1728 or sum(r['attempts']for r in all_records)!=144 or sum(r['repeat']for r in all_records)!=36:raise AssertionError('R18 registered size')
    write(root/'R18_EARLY_LEDGER.jsonl.gz',all_records);write(root/'decision.jsonl.gz',decisions)
    write(root/'verdict.jsonl.gz',verdict(decisions));write(root/'dates.jsonl.gz',dates);write(root/'coverage.jsonl.gz',coverage)
    write(root/'SCORED.jsonl.gz',[dict(stage='all1728_scored_own_frozen',attempts=144,new_procedures=108,repeats=36,full_openings=0,test2019_openings=0,forecast_seal_sha256=checksum(HERE/'own/FORECAST_SEAL.jsonl.gz'),ledger_sha256=checksum(root/'R18_EARLY_LEDGER.jsonl.gz'))])
    print('OWN_R18_EVALUATION_COMPLETE',len(all_records),flush=True)

if __name__=='__main__':run()
