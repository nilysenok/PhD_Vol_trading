"""Form a prospective SHA manifest and compare already sealed F169 diagnostics."""
from engine import (json,os,sys,Path,require,sha,checked_bytes,parse_entry,bound,HERE,
                    COORD,TEMP,ROLES,ORDER,canonical,modules,previous,directory_sync,journal,walk)

PAIR = '6242a9d1bef286d9c920db24091efbea124fb467727c59712c4b01909d412c77'
RECEIPTS = dict(author='71a23c6dad502e0540eb5e73b44766d57cb290f001ef698b78b0238dbeec4478',
                independent='725b1e23391177559487c031c545da31f793ce167ac090809bc8229444e13478')


def evidence():
    rows = list(map(parse_entry,bound(HERE.parent/'preflight/pair02.jsonl',PAIR).splitlines()))
    require(rows[0]['receipts']==RECEIPTS and rows[-1]['event']=='PASS','pair incomplete')
    combined = {}
    for role in ROLES:
        log = bound(TEMP/f'C131_{role}_02/run.jsonl',RECEIPTS[role])
        entries = list(map(parse_entry,log.splitlines()))
        require(entries[-1]['event']=='SUCCESS' and entries[-2]['event']=='PUBLISHED','role')
        combined[role] = entries[-2]['files']
    return combined


def projections():
    result = {}
    for role,files in evidence().items():
        selected = {k:v for k,v in files.items() if k=='analysis/daily.parquet'
                    or k.endswith('/primary/source_calendar.parquet')}
        require(len(selected)==8,'calendar manifest')
        result[role] = selected
    return result


def seal(path,data):
    with path.open('xb') as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    directory_sync(path.parent)
    print(path.name,sha(checked_bytes(path)))


def prepare(n,act):
    plan = dict(method='C131:NET:R:F169',old=previous(),pair=PAIR,receipts=RECEIPTS,
                projections=projections(),calls=0,code=modules(),N0=20534,N=n,continuity=act,
                attempts={r:sha(checked_bytes(TEMP/f'C131_{r}_02'/r/'attempts.csv')) for r in ROLES})
    seal(HERE/'plan01.json',canonical(plan))
    for role in ORDER:
        print(canonical(dict(decision='GO',method=plan['method'],role=role,
                 plan_sha256=sha(canonical(plan)),calls=0,out='data/run/strategy40/S6/F169_'+role+'_01')).decode())


def compare():
    plan = checked_bytes(HERE/'plan01.json')
    pin = sha(plan)
    require(parse_entry(plan)['code']==modules(),'different code')
    with (HERE/'result01.jsonl').open('xb') as f:
        emit = journal(f)
        emit('START',plan_sha=pin,calls=0)
        directory_sync(HERE)
        try:
            values = []
            seals = {}
            for role in ORDER:
                log = TEMP/f'F169_{role}_01'/'journal.jsonl'
                start,end = list(map(parse_entry,checked_bytes(log).splitlines()))
                require(start['event']=='START' and start['plan']==pin and start['role']==role and
                        end['event']=='SUCCESS' and end['masks']==48672 and end['drops']==8112,'publication')
                bound(COORD/('F169_'+role+'_01.json'),start['approval'])
                value = parse_entry(bound(log.parent/'result.json',end['sha256']))
                require(value['m']==169 and value['inputs']==pin and value['calls']==0,'diagnostic identity')
                values.append(value)
                seals[role] = dict(journal=sha(checked_bytes(log)),result=end['sha256'])
            error = max(walk(*values))
            emit('MATCH',error=error,seals=seals)
            picked = {}
            for side in 'AB':
                d = values[0][side]
                report = {}
                for key in sorted(k for k in d['rows'] if k.startswith('C131:')):
                    r = d['rows'][key]
                    report[key] = dict(total=r['Y']['total'],parts=r['halves'],
                        drop={a:{k:r[a][k] for k in ['low','high','neff','share','flip']} for a in ('Y','P')},
                        grids={b:{k:x['rows'][key][k] for k in ('n','nmax','rank','holm','bonf_N')}
                               for b,x in d['grids'].items()})
                picked[side] = report
            emit('PASS',summary=picked,differences=values[0]['differences'],calls=0)
        except BaseException as e:
            emit('ERROR',kind=type(e).__name__,reason=str(e)[:150],calls=0)
            raise


if __name__=='__main__':
    require(sys.argv[1:]==['compare'],'mode')
    compare()
