"""Cross-check all 50 net, exposure-cost and top-five-percent differences for S6-04."""
from audit_sale604 import D, STUDY, SUMMARY, equal, tables
from audit_c131 import demand, lines, read
from csv import DictReader
from io import StringIO

FIELDS='gn gi b dv fee net rf xs'.split()
GROUPS='only_a only_b common_rank common sale sale_rank carry'.split()
SCALE=D(100)/17


def exposure(left,right):
    for r in (left,right):
        equal(D(r['gn'])+D(r['gi'])+D(r['b'])+D(r['dv'])-D(r['fee']),D(r['net']))
        equal(D(r['net'])-D(r['rf']),D(r['xs']))
    return {f:(D(left[f])-D(right[f]))*SCALE for f in FIELDS}


def reductions(group,net,k):
    demand(len(group)==7 and {r['group'] for r in group}==set(GROUPS),'composition')
    effect={}
    for r in group:
        size=int(r['n'])
        demand(size>=0,'count')
        if not size:
            equal(D(r['net']),0)
            equal(D(r['K']),0)
        if r['group'].startswith('common'):
            equal(D(r['net']),0)
        if r['group']=='common':
            equal(D(r['K']),0)
        effect[r['group']]=D(r['K'])-D(r['net'])
    equal(sum(D(r['net']) for r in group),net)
    equal(sum(D(r['K']) for r in group),k)
    equal(sum(effect.values()),k-net)
    return effect


def inspect():
    data=tables()
    pin=lines(read(STUDY/'summary01.jsonl',SUMMARY))[-1]['files']['composition']['sha']
    composition=list(DictReader(StringIO(read(STUDY/'tables/composition.csv',pin).decode())))
    daily=[r for r in data['days'] if r['field']=='part']
    by_path={(r['p'],r['key']):r for r in daily}
    demand(len(daily)==len(by_path)==38 and len(composition)==350,'population')
    seen=set()
    for r in data['pairs']:
        a,b,part=r['a'],r['b'],r['part']
        demand((a,b,part) not in seen,'duplicate')
        seen.add((a,b,part))
        delta=exposure(by_path[a,part],by_path[b,part])
        for k in ('net','X','K'):
            equal(D(r['delta_'+k]),D(r[k+'_a'])-D(r[k+'_b']))
        net,x,k=[D(r['delta_'+f]) for f in ('net','X','K')]
        equal(delta['net'],net)
        equal(delta['xs'],x)
        group=[q for q in composition if (q['a'],q['b'],q['part'])==(a,b,part)]
        effect=reductions(group,net,k)
        if (net>0)!=(x>0) or (net>0)!=(k>0):
            print(a,b,part,net,x,k)
            print('by component', {key:round(v,8) for key,v in delta.items()})
            print('change by rank', {key:round(v,8) for key,v in effect.items()})
    demand(len(seen)==50 and len({(a,b) for a,b,_ in seen})==25,'pair coverage')
    print(len(seen),'pairs and parts checked')


if __name__=='__main__':
    inspect()
