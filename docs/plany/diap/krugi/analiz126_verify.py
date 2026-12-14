"""Cross-check the two published attribution archives without strategy calls."""
from pathlib import Path
import math
from retro_books import HERE, read, sha, check, TOL

STATE = HERE.parent/'state'


def validate(a,b,extra):
    errors = []
    def walk(left,right,key):
        if isinstance(left,dict):
            keys = set(left)|set(right)
            if '.slices.' not in key:
                check(set(left)==set(right),key+' keys '+str(set(left)^set(right)))
            for k in keys:
                walk(left.get(k,0),right.get(k,0),key+'.'+k)
        elif isinstance(left,list):
            check(isinstance(right,list) and len(left)==len(right),key)
            for i,(l,r) in enumerate(zip(left,right)):
                walk(l,r,key+'.'+str(i))
        elif isinstance(left,(float,int)) and not isinstance(left,bool):
            delta = abs(left-right)
            check(math.isfinite(delta) and delta<=TOL,(key,left,right))
            errors.append(delta)
        else:
            check(left==right,(key,left,right))
    for k in ('books','effects'):
        walk(a[k],b[k],k)
    check(len(a['books'])==26 and len(a['effects'])==len(a['gate'])==6,'inventory')
    for key,item in a['gate'].items():
        other = extra['comparisons'][key]
        walk(item['primary'],other['primary'],key+'.primary')
        walk(item['status'],other['status'],key+'.status')
        walk(item['criteria'],other['economic'],key+'.economic')
        walk(item['supported'],other['supported'],key+'.support')
        walk(item['eligible'],other['eligible'],key+'.eligible')
        check(set(other['pairs'])=={k.split('/')[1] for k in a['pairs'] if k.startswith(key+'/')},key)
        for label,groups in other['pairs'].items():
            walk(a['pairs'][key+'/'+label],groups,key+'/'+label)
    check(len(a['pairs'])==28,'pair count')
    for key,detail in a['details'].items():
        source = extra['details'][key]
        for field in ('sync_parts','rights','raw_exits'):
            if field in detail:
                walk(detail[field],source[field],key+'.'+field)
        for ticker,d in detail['daily']['drawdowns'].items():
            record = source['drawdowns'][ticker]
            walk(d['dd'],record['dd'],key+' DD '+ticker)
            walk(d['sync'],record['sync_dd'],key+' sync '+ticker)
        if 'counts' in detail:
            flat = {k:{} for k in detail['counts']}
            for year,tables in source['reasons'].items():
                for tab,values in tables.items():
                    flat[tab].update({year+'/'+k:v for k,v in values.items()})
            walk(detail['counts'],flat,key+' counts')
    return dict(books=len(a['books']),pairs=len(a['pairs']),checks=len(errors),max_delta=max(errors))


def main():
    import json
    auth = STATE/'analiz126_author_01'
    path = auth/'analysis.json'
    checks = [json.loads(x) for x in (auth/'journal.jsonl').read_text().splitlines()]
    check([x['status'] for x in checks]==['START','SUCCESS'] and sha(path)==checks[-1]['sha256'],'author')
    own = [json.loads(x) for x in (STATE/'analiz126_check.jsonl').read_text().splitlines()]
    check([x['status'] for x in own]==['START','SUCCESS'],'independent')
    for name,value in own[-1]['hashes'].items():
        check(sha(STATE/name)==value,name)
    print(validate(read(path),read(STATE/'analiz126_check.json'),read(STATE/'analiz126_check_details.json')))


if __name__=='__main__':
    main()
