"""R18 SOURCE/PREPARE only. No imports of loss accounting or author code."""
from pathlib import Path
from collections import defaultdict
import json
from source18 import permit,read_before,scan_prefix,independent_teacher,HERE
from composition import snapshot,NAMES
from timeline import blocks,prepare_barrier,support_query
from pipeline18 import issue_block,label
from storage18 import write,freeze,checksum


def histories(raw):
    return {n:[dict(date=d.strftime('%Y-%m-%d'),rv=float(y),jump=float(j))
        for d,y,j in raw.loc[raw.ticker==n,['date','rv','jump']].itertuples(index=False,name=None)]for n in NAMES}


def labels(issued,stop):
    raw=read_before(stop);axes={}
    for n in NAMES:
        g=raw[raw.ticker==n];axes[n]=(g.date.dt.strftime('%Y-%m-%d').tolist(),g.rv.tolist())
    return label(issued,axes)


def refresh(history,cut):
    raw=read_before(cut)
    found={(str(n),d.strftime('%Y-%m-%d')):float(y)for n,d,y in raw[['ticker','date','rv']].itertuples(index=False,name=None)}
    out=[]
    for r in history:
        if r['s']>=cut or r['tp']>=cut:continue
        key=r['ticker'],r['tp']
        if key not in found or found[key]!=r['Y']:raise ValueError('STOP_INPUT changed mature target')
        out.append(r)
    return out


def run():
    permit();root=HERE/'own';root.mkdir(exist_ok=False)
    lock=json.loads((HERE/'R18_SOURCE_LOCK.json').read_text())
    anchors=lock['own_K621']
    anchors={(r['branch'],r['block'],r['rule']):r['sha256']for r in anchors}
    statuses=[];frozen=[];sources=[]
    for branch,y in [('E2016',2016),('E2018',2018)]:
        sources.extend(scan_prefix(y));calendar=sorted(set(read_before(f'{y+1}-01-01').date.dt.strftime('%Y-%m-%d')))
        history=[]
        for name,cut,stop in blocks(y):
            days=[s for s in calendar if cut<=s<stop]
            if not days:raise ValueError('empty hypothetical schedule')
            teacher=independent_teacher(cut);queries=[]
            for s in days:
                current=teacher.issue(s,days[0]);past=histories(read_before(s))
                state=snapshot(past,s,days[0],teacher.params_ready)
                for q in current:
                    if q['ready_T']!=state['ready_T']:raise ValueError('STOP_INPUT independent ready_T mismatch '+s)
                    q.update(z=state['z'][q['ticker']]if state['ready_T']else None,z_next=state['z_next'][q['ticker']]if state['ready_T']else None)
                queries.extend(current)
            models,issued=issue_block(refresh(history,cut),queries,cut,branch)
            entries=freeze(root,branch,name,issued,models);frozen.extend(entries)
            old='full'if y==2016 else'T2019'
            for r in entries:
                if r['rule']in ('B','XP','T'):
                    if r['sha256']!=anchors[old,name,r['rule']]:raise ValueError('STOP_INPUT own anchor SHA '+str((branch,name,r['rule'])))
            statuses.append(dict(branch=branch,block=name,h=22,**support_query(issued,models)))
            if name!=str(y):
                history.extend(dict(r,branch=branch,source_block=name,ready_T=r['answer']['ready_T'])for r in labels(issued,stop))
            print('OWN_R18_BLOCK_FROZEN',branch,name,'queries',len(issued),flush=True)
    preparation=prepare_barrier(statuses)
    write(root/'sources.jsonl.gz',sources);write(root/'supports.jsonl.gz',statuses)
    write(root/'FORECAST_SEAL.jsonl.gz',frozen)
    write(root/'PREPARATION.jsonl.gz',[preparation])
    write(root/'LOCK.jsonl.gz',[dict(stage='all18_predictions_frozen',new_losses=0,
        source_lock_sha256=checksum(HERE/'R18_SOURCE_LOCK.json'),seal_sha256=checksum(root/'FORECAST_SEAL.jsonl.gz'))])
    print('OWN_R18_PREPARATION_COMPLETE',preparation,flush=True)

if __name__=='__main__':run()
