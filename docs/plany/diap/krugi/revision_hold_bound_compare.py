"""Only after both D-216 publications. No archive or market reads."""
import json
import math
from revision_market_verify import STATE, read, require, sha


def same(x, y):
    require(type(x) is type(y), 'type')
    if type(x) is dict:
        require(x.keys() == y.keys(), 'keys')
        return max(same(v, y[k]) for k, v in x.items())
    if type(x) is list:
        require(len(x) == len(y), 'shape')
        return max(same(a,b) for a,b in zip(x,y))
    if type(x) is float:
        require(math.isfinite(x) and math.isfinite(y) and abs(x-y)<=2e-12, 'number')
        return abs(x-y)
    require(type(x) is int and x == y, 'integer')
    return 0


def load(role):
    base = STATE / f'revision_hold_bound_{role}_01'
    rows = [json.loads(b) for b in read(base/'journal.jsonl').splitlines()]
    require([(r['status'],r['i']) for r in rows] ==
            [(s,i) for s in ('START','SUCCESS') for i in (0,1)],'lifecycle')
    name = f'revision_hold_bound_{role}.py'
    code = sha(read(STATE.parent/'krugi'/name))
    card = sha(read(STATE.parent/'kartochki'/'REVISION_HOLD_BOUND.md'))
    for r in rows[2:]:
        require(r['sha256']==rows[-1]['sha256'],'terminal')
        if role=='author':
            require(r['card']==card and r['hashes'][name]==code,'author')
        else:
            require(r['inputs']['contract']==card and r['inputs']['code']==code,'check')
    print(role,rows[-1]['sha256'])
    return json.loads(read(base/'result.json',rows[-1]['sha256']))


def main():
    x,y = load('author'),load('check')
    print('max abs',same(x,y))
    require(set(x)=={'S5','S6'},'books')
    for s,record in sorted(x.items()):
        require(len(record['papers'])==17 and len(record['cells'])==12,'coverage')
        require(len(record['partitions'])==2 and all(0<=n<=31 for n in record['partitions']),'parts')
        for k in ('days','dd'):
            v = record[k]
            require(len(v)==3 and v==sorted(v),'monotonicity')
        print(s,{k:v for k,v in record.items() if k!='papers'})


if __name__ == '__main__':
    main()
