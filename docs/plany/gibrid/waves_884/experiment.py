"""One DEV54 evaluation per registered wave. Never reads the final samples."""
import argparse
from collections import defaultdict
import csv
import json
import os
from pathlib import Path
import tempfile
import numpy as np
from ..series_844_883 import run as source, score, verify
from ..series_844_883.run import require, ref, io, schedule, NAMES

HERE = Path(__file__).resolve().parent
OLD_SHA = "5ce935564261da526dfe85eb9672bcd78d827caedf64c6107342bace47cf85d7"


def paths(wave):
    if wave == 1:
        from . import model1, verify1
        return model1, verify1, 884, 232109
    if wave == 2:
        from . import model2, verify2
        return model2, verify2, 934, 235001
    raise ValueError(wave)


def freeze(wave, before):
    files = ['experiment.py','PLAN.md','TIME.md','PANEL.md','test.py','audit.py']
    files += [f'model{wave}.py',f'verify{wave}.py',f'SPEC{wave}.md',f'CARDS{wave}.md']
    files += ['../series_844_883/'+k+'.py' for k in ('run','score','verify')]
    if wave == 2:
        files += ['bars.py','rawcheck.py','ANALYSIS1.md']
    hashes = {}
    for filename in files:
        p = (HERE/filename).resolve()
        ref.frozen(p)
        hashes[filename]=ref.digest(p)
    folder = source.OUT if wave==1 else HERE/'results1'
    path = folder/'RECEIPT.json'
    ref.frozen(path)
    if wave==1:
        require(ref.digest(path)==OLD_SHA,'PREVIOUS_VERSION')
    record = json.loads(path.read_text())
    require(record['completed'] and record['counter_after']==before,'CHAIN')
    for f,sha in record['outputs'].items():
        require(ref.digest(folder/f)==sha, f)
    return hashes,ref.digest(path)


def compare(a,b,tag):
    require(a.shape==b.shape and np.isfinite(a).all() and np.isfinite(b).all()
            and min(a.min(),b.min())>0,('DOMAIN',tag))
    d,e=float(abs(a-b).max()),float(abs(a/b-1).max())
    require(max(d,e)<1e-10,('MISMATCH',tag,d,e))
    return d,e


def foreign(x,hist):
    """16 cyclic allocations average exactly to the uniform foreign-assignment loss."""
    from . import model1
    _,wp,wo=model1.pooled(x,hist)
    f=model1.bank(x)
    return np.stack([np.sum(f*np.roll(w,j,axis=0),axis=2)
                     for w in (wp,wo) for j in range(1,17)])


def rotations(x, hist):
    names='L_J XP C_J D R F835 V837 N838 S839 S840 S841'.split()
    cost=[]
    for b,_,y in hist:
        v=y>0
        r=np.stack([np.where(v,y/b[k],1) for k in names])
        cost.append((r-np.log(r)-1).sum(axis=1))
    c=sum(cost)
    pool=(c.sum(1,keepdims=True)-c)/16
    f=np.stack([x[k] for k in names])
    out=[]
    for matrix in (c,pool):
        a=np.exp(matrix.min(0)-matrix)
        w=a/a.sum(0)
        for j in range(1,17):
            out.append(np.einsum('jti,ji->ti',f,w[:,(np.arange(17)-j)%17]))
    return np.stack(out)


def evaluate_block(x,y,v,p,q,old,personal,key,first,ledger,tasks,diagnostics):
    packet=x,y,v,p,q,np.full(len(p),np.nan)
    temporary=[[],[],[]]
    error=score.block(key,packet,old,personal,*temporary)
    for target,rows in zip((ledger,tasks,diagnostics),temporary):
        for row in rows:
            row['round']+=first-844
            target.append(row)
    for row in temporary[0]:
        row['vs_xp']=row['loss']-old['XP'][0]
        if 'Q' not in row['block']:
            i=row['round']-first
            weight=(y>0)/(17*(y>0).sum(axis=0))
            win=score.metrics(y,p[i])[0]-score.metrics(y,x['L_J'])[0]
            moved=(np.abs(np.log(p[i]/x['L_J']))>1e-12)&(y>0)
            row['false_mass']=weight[moved&(win>0)].sum()
            row['false_cost']=(weight*np.maximum(win,0))[moved].sum()
            row['change_mass']=weight[moved].sum()
        else:
            row.update(false_mass='',false_cost='',change_mass='')
    return error


def decide(ledger,diagnostics):
    decision=[]
    for d in diagnostics:
        group=[r for r in ledger if all(r[k]==d[k] for k in ('branch','round','h'))]
        train=[r for r in group if 'Q' in r['block']]
        final,=[r for r in group if 'Q' not in r['block']]
        wins=sum(int(t['win']) for t in train)
        require(len(train)==(4 if d['branch']=='full' else 12),'CALENDAR')
        passed=wins*4>=3*len(train) and d['breadth']>=9 and final['win']
        decision.append(dict(round=d['round'],branch=d['branch'],h=d['h'],quarters=wins,
                             total=len(train),outer=final['win'],breadth=d['breadth'],passed=int(passed)))
    return decision


def record(stream,line):
    stream.write(json.dumps(line,sort_keys=True)+'\n')
    stream.flush()
    os.fsync(stream.fileno())


def issue(wave,folder,domain,model,other,start):
    history=defaultdict(list)
    packets={}
    locks={}
    scenario={}
    for key,m in schedule().items():
        x,s,y,v=source.read(key,m,domain[0][key],*domain[1:])
        task=m['tag'],m['h']
        hist=history[task]
        if hist:
            require(hist[-1][1][-1]<m['cut'] and all(row[1][-1]<m['cut'] for row in hist),'PAST')
        baseline=x
        if wave==2:
            from . import bars
            x=bars.augment(m['tag'],x,s)
        a=model.issue(x,s,m['h'],hist)
        b=other.issue(x,s,m['h'],hist)
        require(a.shape==(50,len(s),17),'SHAPE')
        da,dr=compare(a,b,key)
        n=len(s)//2
        prefix={k:r[:n].copy() for k,r in x.items()}
        changed={k:r.copy() for k,r in x.items()}
        for z,r in enumerate(changed.values()):
            r[n:]*=1.1+z*.01
        for who,original in ((model,a),(other,b)):
            compare(original[:,:n],who.issue(prefix,s[:n],m['h'],hist),('CUT',key))
            compare(original[:,:n],who.issue(changed,s,m['h'],hist)[:,:n],('POISON',key))
        extra=[]
        if 'Q' in m['block']:
            require(m['end']<np.datetime64(f"{int(str(m['cut'])[:4])+1}-01-01"),'HISTORY_CALENDAR')
            hist.append((x,s,y))
        else:
            require(len(hist)==(4 if task[0]=='full' else 12),'HISTORY_SIZE')
            if wave==1:
                u,uu=foreign(x,hist),rotations(x,hist)
                compare(u,uu,key)
                compare(u.reshape(2,16,len(s),17).mean(1),a[:2],'MEAN_ALLOCATION')
                scenario[key]=(u,uu)
                extra=[io.values_hash(f) for f in u]
        hashes={str(start+i):io.values_hash(f) for i,f in enumerate(a)}
        a.setflags(write=False)
        b.setflags(write=False)
        packets[key]=(baseline,y,v,a,b)
        locks[key]=dict(labels=io.values_hash(y),forecasts=hashes,extra=extra,
                        abs=da,rel=dr,last=str(v[y>0].max()),n=len(s))
    require(len(locks)==54,'INPUTS')
    ref.store(folder/'LOCK.json',locks)
    print('LOCK',wave,len(locks),flush=True)
    return packets,scenario,locks


def run(wave,folder):
    model,other,start,before=paths(wave)
    codes,link=freeze(wave,before)
    domain=source.preflight()[1:]
    ctrls,names=score.controls(source.OLD)
    folder.mkdir(exist_ok=False)
    ref.store(folder/'INTENT.json',dict(before=before,prior=link,code=codes,planned=2700,
                                       paired=192 if wave==1 else 0,scope='DEV54'))
    ledger,tasks,diag,extra,err=[],[],[],[],[]
    try:
        if wave==2:
            from . import bars
            bars.prepare(folder)
        packets,swaps,locks=issue(wave,folder,domain,model,other,start)
        require(locks==json.loads((folder/'LOCK.json').read_text()),'LOCK_FILE')
        count=before
        with (folder/'EXPOSURE.jsonl').open('x') as stream:
            for key,packet in packets.items():
                x,y,v,a,b=packet
                lock=locks[key]
                require(io.values_hash(y)==lock['labels'] and
                        [io.values_hash(f) for f in a]==list(lock['forecasts'].values()),'CHANGED')
                count+=len(a)+len(lock['extra'])
                record(stream,dict(key=key,count=count,**lock))
                err.append(evaluate_block(*packet,ctrls[key],names.get(key),key,start,ledger,tasks,diag))
                if key in swaps:
                    u,uu=swaps[key]
                    require([io.values_hash(f) for f in u]==lock['extra'],'PERMUTATIONS')
                    second=verify.metrics(uu,y)
                    for i,f in enumerate(u):
                        z=score.metrics(y,f)[1]
                        score.differences(np.array([z[m] for m in score.METRICS]),second[i])
                        extra.append(dict(key=key,parent=(875 if i<16 else 882),shift=1+i%16,**z))
        decisions=decide(ledger,diag)
        require((len(ledger),len(tasks),len(diag),len(decisions),len(extra))==
                (2700,5100,300,300,192 if wave==1 else 0),'COVERAGE')
        for k,r in [('ledger',ledger),('tasks',tasks),('diagnostics',diag),
                    ('decision',decisions),('rotations',extra)]:
            if r:
                score.write(folder/(k+'.csv'),r)
        unique=len({tuple(item['forecasts'][str(i)] for item in locks.values())
                    for i in range(start,start+50)})
        winners=[i for i in range(start,start+50)
                 if sum(t['passed'] for t in decisions if t['round']==i)==6]
        report=dict(completed=True,counter_before=before,counter_after=count,
                    evaluated=len(ledger),diagnostic=len(extra),panels=0,distinct54=unique,
                    final_admission=False,eligible=winners,passed=sum(t['passed'] for t in decisions),
                    max_metric=max(map(max,err)),max_pred=max(max(t['abs'],t['rel']) for t in locks.values()))
        ref.store(folder/'RECEIPT.json',dict(**report,outputs={p.name:ref.digest(p) for p in folder.iterdir()}))
        print('DONE',report,flush=True)
    except BaseException as exc:
        ref.store(folder/'STOP.json',dict(exception=repr(exc),completed_scores=len(ledger)))
        raise


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('wave',type=int,choices=(1,2))
    cli.add_argument('--replay',action='store_true')
    cmd=cli.parse_args()
    saved=HERE/f'results{cmd.wave}'
    if cmd.replay:
        require((saved/'RECEIPT.json').exists(),'NO_RECEIPT')
        with tempfile.TemporaryDirectory() as tmp:
            duplicate=Path(tmp)/'replay'
            run(cmd.wave,duplicate)
            def digests(folder):
                return {p.name:ref.digest(p) for p in folder.iterdir()}
            require(digests(saved)==digests(duplicate),'BYTE_REPLAY')
            print('REPLAY OK')
    else:
        run(cmd.wave,saved)
