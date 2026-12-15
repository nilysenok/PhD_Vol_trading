from compare import compare,read,HERE,KEY,guard,pd
from early import EXP,inputs,history,blocks,L,BAD
from hashlib import sha256
out=HERE.parents[1]/'reserve/r12/out'
guard()
for r in read(out/'frozen.csv').itertuples():
    assert r.file in ('params.csv','support.csv','forecasts.csv','codes.csv','proofs.csv','overlap.csv','history.csv')
    assert sha256((out/r.file).read_bytes()).hexdigest()==r.sha
assert read(out/'proofs.csv').empty
assert read(HERE/'ordinals.csv').unclear.sum()==0
raw=inputs()
hist=[];sup=[];ol=[];inp=[]
early=read(HERE/'calc0/quarter_support.csv')
for year,d in raw.items():
    branch='E'+str(year)
    inp.append(dict(branch=branch,end=str(year)+'-12-31',rows=EXP[year][0],sha=EXP[year][2]))
    for (t,date),(e,fb) in history(d).items():
        hist.append(dict(branch=branch,ticker=t,date=date.strftime('%Y-%m-%d'),training_outcome_excluded=int(t=='IRAO' and date==BAD),
            **{f'E{m}':e[m] for m in L},**{f'fb{m}':['window','expanding','prior'][fb[m]] for m in L}))
    for block,cut,end in blocks(year):
        q=early[(early.branch==branch)&(early.quarter<str(cut.to_period("Q")))].assign(h=22,block=block)
        sup.append(q[q.other.isna()][KEY+['quarter','ticker','n','first_t','first_v','last_t','last_v','eligible']].rename(columns=dict(
            eligible='common',first_t='t_min',first_v='v_min',last_t='t_max',last_v='v_max')))
        ol.append(q[q.other.notna()][KEY+['quarter','ticker','other','n','shared','ratio']].rename(columns=dict(
            ticker='i',other='j',n='union',shared='intersection',ratio='jaccard')))
for name,mine,keys in [('inputs',pd.DataFrame(inp),['branch']),('history',pd.DataFrame(hist),['branch','ticker','date']),
                       ('support',pd.concat(sup),KEY+['quarter','ticker']),('overlap',pd.concat(ol),KEY+['quarter','i','j'])]:
    assert not compare(mine,read(out/(name+'.csv')),keys,name)
print('frozen supplemental and SHA PASS')
