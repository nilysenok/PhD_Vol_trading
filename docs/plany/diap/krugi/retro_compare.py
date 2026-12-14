"""Join the two independent descriptive reductions after both are closed."""
import json
from pathlib import Path
import sys
from retro_books import HERE, IDS, ROUND, check, sha, read, TOL

STATE = HERE.parent/'state'


def compare(root):
    log = list(map(json.loads,(root/'journal.jsonl').read_text().splitlines()))
    check(log[0]['script']==sha(HERE/'retro_books.py'),'reader changed')
    check(log[0]['contract']==sha(HERE.parent/'kartochki/RETRO_R_121.md'),'protocol changed')
    check(log[-1]['status']=='END' and not any(e['status']=='ERROR' for e in log),'not complete')
    files = {e['key']:e['sha'] for e in log if e['status']=='OK'}
    expect = [f'C{n}:'+s for n in ROUND for s in IDS]
    check([e['key'] for e in log if e['status']=='OK']==expect,'IDs')
    left,right = [read(STATE/f'retro_check{tag}.json') for tag in ('','_slices')]
    check(set(left)==set(expect)==set(right),'counterpart IDs')
    data,delta = {},{}
    for key in expect:
        path = root/(key.replace(':','_')+'.json')
        check(sha(path)==files[key],key)
        v = read(path)
        fields = {**v['daily'],**v['trades'],**v['bars']}
        check(set(left[key])==set('net fees turnover entries worst sync_days sync_loss top5 gap gapnight div body'.split()),key)
        for k,b in left[key].items():
            gap = abs(fields[k]-b)
            check(gap<=(0 if k in ('entries','sync_days') else TOL),(key,k,gap))
            delta[k] = max(delta.get(k,0),gap)
        check(set(v['slices'])==set(right[key])=={'tickers','years','clock','regime','duration'},'slices')
        for k,a in v['slices'].items():
            b = right[key][k]
            check(abs(sum(a.values())-fields['net'])<=TOL,(key,k,'net'))
            for part in set(a)|set(b):
                gap = abs(a.get(part,0)-b.get(part,0))
                check(gap<=TOL,(key,k,part,gap))
                delta[k] = max(delta.get(k,0),gap)
        data[key] = v
    return data,dict(count=len(data),max_delta=delta,hashes=files,
        sha256={p.name:sha(p) for p in (STATE/'retro_check.json',STATE/'retro_check_slices.json',
          HERE/'retro_books.py',HERE/'retro_check.py',root/'journal.jsonl',HERE/'retro_compare.py')})


if __name__=='__main__':
    data,proof = compare(Path(sys.argv[1]))
    print(proof['count'],proof['max_delta'])
    for filename,content in [('retro_detail.json',data),('retro_match.json',proof)]:
        path = STATE/filename
        text = '{\n'+',\n'.join(json.dumps(k)+': '+json.dumps(v,sort_keys=True,allow_nan=False)
            for k,v in content.items())+'\n}\n'
        if path.exists():
            check(path.read_text()==text,'immutable '+filename)
        else:
            with path.open('x') as out:
                out.write(text)
