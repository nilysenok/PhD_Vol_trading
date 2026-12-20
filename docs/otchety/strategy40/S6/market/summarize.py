"""One fixed §3 report on an already authenticated pair. Only saved summaries are read."""
import sys
import time
from pathlib import Path
from math import fsum

from runner import (HERE,ROLES,PLAN,KEYS,PATHS,TEMP,OUTPUT,pack,write,journal,table,read,sha,
                    parse_entry,checked_bytes,require,directory_sync,receipt,results,room,GIB,pd)
from slices import subgroups,signals

FOLDER = TEMP/'C131_report_01'


def sections(primary,analysis,scores):
    rows = []
    for name in ['CTRL',*PATHS]:
        for view,m in scores['C131:'+name+'-S6'].items():
            record = {k:m[k] for k in ('sharpe_ew','dohodnost_pct','prosadka_pct',
                        'dolya_pribylnyh_dnej_pct','mera','without_best5','vhodov','ekspoziciya_pct')}
            rows.append(dict(p=name,view=view,**record,**m['years']))
    output = dict(scores=pd.DataFrame(rows),**subgroups(primary,analysis),**signals(analysis))
    for k in ['S','V','C','P']:
        output[k] = primary[k]
    for k in ['gate','amount','loss','delta','risk','cell']:
        output[k] = analysis[k]
    output['window'] = analysis['hours'].loc[analysis['hours']['mask']==-1]
    matches = analysis['match'].copy()
    output['classes'] = matches.groupby(['p','kind']).agg(n=('i','size'),
        common=('dk_common',fsum),kt=('k_t_other',fsum),kp=('k_p_other',fsum)).reset_index()
    return output


def load(root,files,market,public):
    primary = {k:table(market,public,k+'.parquet') for k in KEYS}
    analysis = {Path(f).stem:table(root,files,f) for f in files if f.startswith('analysis/')}
    scores = parse_entry(read(root,files,'selected/result.json'))
    require(len(analysis)==15 and len(scores)==8,'summary coverage')
    return sections(primary,analysis,scores)


def synthetic():
    from saved import artificial
    from runner import select
    for kind in ['cash','positive']:
        rows = list(map(parse_entry,checked_bytes(HERE.parent/f'preflight/check02-{kind}.jsonl').splitlines()))
        require(rows[0]['scope']=='generated','scope')
        base = Path(rows[2]['root'])
        require(base.parent==TEMP and base.name.startswith('bridge-'),'generated only')
        files = select(next(e['files'] for e in rows if e['event']=='PUBLISHED'))
        root = base/'author'
        primary,second = artificial(kind)
        analysis = {Path(f).stem:table(root,files,f) for f in files if f.startswith('analysis/')}
        scores = parse_entry(read(root,files,'selected/result.json'))
        output = sections(primary,analysis,scores)
        require(len(output['gate'])==87 and len(output['scores'])==11 and len(output['P'])==567,'report')
        print(kind,len(output),sum(len(f) for f in output.values()),flush=True)


def report():
    pin = sha(checked_bytes(PLAN))
    pair = checked_bytes(HERE/'pair01.jsonl')
    begin,end = list(map(parse_entry,pair.splitlines()))
    require(begin['event']=='START' and begin['plan']==pin and end['event']=='PASS' and
            begin['receipts']=={r:list(results(r,pin)) for r in ROLES},'unmatched inputs')
    public = begin['receipts']['author'][1]
    plan = parse_entry(checked_bytes(PLAN))
    require(room(TEMP)>GIB+16*1024**2 and plan['receipts']==receipt(),'space or lineage')
    FOLDER.mkdir()
    directory_sync(TEMP)
    with (HERE/'summary01.jsonl').open('xb') as f:
        emit = journal(f)
        now = time.monotonic()
        emit('START',plan=pin,pair=sha(pair),calls=0,limit=16*1024**2,
             code={k:sha(checked_bytes(HERE/k)) for k in ('summarize.py','slices.py')})
        try:
            directory_sync(HERE)
            items = load(TEMP/'C131_author_02/author',plan['files']['author'],TEMP/OUTPUT['author'],public)
            sizes = 262144
            files = {}
            for key,frame in items.items():
                data = frame.to_csv(index=False).encode()
                sizes += len(data)+4096
                require(sizes<16*1024**2 and room(TEMP)>GIB+len(data),'size')
                files[key] = dict(rows=len(frame),sha=write(FOLDER/(key+'.csv'),data))
            emit('SUCCESS',files=files,calls=0,seconds=time.monotonic()-now)
        except BaseException as e:
            emit('ERROR',reason=str(e),calls=0)
            raise


if __name__=='__main__':
    mode, = sys.argv[1:]
    require(mode in ('synthetic','report'),'scope')
    (synthetic if mode=='synthetic' else report)()
