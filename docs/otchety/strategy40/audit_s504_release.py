"""Audit S5-04 release, including absent effects, exclusions and the actual search count."""
from collections import Counter
import re
import sys

from audit_s504_run import decode
from audit_s504_study import DIR, FIELDS, MIB, WITNESS, fixtures, permission, verify
from audit_s504_totals import (BASE, EXTRA, HERE, PUBLISHED, contrast, demand, flows, graph,
                               lines, read, table)

HOME = HERE/'S5/report04'
LABELS = ('T A A_T A_B A_C A_mask A_all A_grid A_er A_atr B B_N B_acc B_T B_C B_down '
          'B_up B_er B_atr C C_L C_H C_T C_er C_atr').split()
NAMES = 'AFLT ALRS HYDR IRAO LKOH LSRG MGNT MOEX MTLR MTSS NVTK OGKB PHOR RTKM SBER TATN VTBR'.split()
PARTS = dict(R1=range(2015,2019), R2=range(2019,2022))
REQUIRED = dict(A=['A'], B=['B','B_N','B_acc'], C=['C','C_L','C_H'])


def index(rows, columns, expected):
    by_key = {tuple(r[k] for k in columns):r for r in rows}
    demand(len(rows)==len(by_key) and set(by_key)==expected,'missing or duplicate keys')
    return by_key


def contrasts(tables):
    full = {(p+k,part) for p in ('','E_') for k in LABELS for part in PARTS}
    omissions = {(k,p,z) for k,p in full for z in NAMES+list(map(str,PARTS[p]))}
    keep = index(tables['support'],['book','part'],full)
    omit = index(tables['exclusions'],['book','part','excluded'],omissions)
    counts = {}
    for key,rows in [('full',keep),('omit',omit)]:
        cnt = Counter()
        for r in rows.values():
            agrees = contrast(r)
            passes = True
            for side in ('yes_', 'no_'):
                n = r[side+'matched_n']
                demand(0<=r['common']<=r['cells'] and 0<=r['common']<=r['weight']<=n
                       and (n==0)==(r['common']==0)==(r['weight']==0),'matching mass')
                for attr,floor in [('tickers',5),('dates',20)]:
                    k = r[side+'matched_'+attr]
                    demand(0<=k<=min(r[side+'raw_'+attr],n),'matching units')
                    passes &= k>=floor
            demand(r['status']==('SUPPORTED' if passes else 'INSUFFICIENT'),'support threshold')
            cnt['supported']+=int(passes)
            cnt['missing']+=int(agrees is None)
            cnt['unstable']+=int(agrees is False)
            cnt['exact_zero']+=int(r['exact_sign']==0)
        counts[key] = dict(cnt)
    stages = index(tables['stage'],['book','part'],
                   {(p+k,t) for p in ('','E_') for k in REQUIRED for t in PARTS})
    for (book,part),row in stages.items():
        first = keep[book,part]
        prefix = book[:-1]
        required = [keep[prefix+k,part] for k in REQUIRED[book[-1]]]
        available = [r for r in required if r['status']=='SUPPORTED']
        if any(r['sign']<=0 for r in available):
            outcome = 'REJECT'
        elif len(available)<len(required):
            outcome = 'INSUFFICIENT'
        elif any(not r['agreement'] for r in available):
            outcome = 'UNSTABLE'
        else:
            outcome = 'POSITIVE'
        demand(row['required']==outcome and row['eligible']==len(required) and
               row['sufficient']==len(available) and row['coverage']==first['status'] and
               row['sign']==first['sign'] and row['fresh']==first['fresh_sign'] and
               row['exact']==first['exact_sign'] and row['agreement'] is first['agreement'],'stage')
    return counts


def adjustment(tables,total):
    keys = {(n,k) for k in REQUIRED for n in (16,128)}
    ref,search = (index(tables[k],['masks','book'],keys) for k in ('maxT','search'))
    for masks in (16,128):
        order = sorted((ref[masks,k]['n'],k) for k in REQUIRED)
        for i,(hits,k) in enumerate(order):
            src,r = ref[masks,k],search[masks,k]
            top = src['nmax']
            holm = min(1,max((3-j)*order[j][0] for j in range(i+1))/masks)
            corrected = min(1,total*hits/masks) if total else None
            demand(1<=hits<=top<=masks and r['n']==hits and r['nmax']==top
                   and r['observed']==src['observed'] and r['holm']==src['holm']==holm
                   and r['raw']==hits/masks and r['maxT']==top/masks,'probabilities')
            demand(r['N']==src['attempts']==total and r['search']==src['guard']==corrected
                   and r['binary']==((20*total-1).bit_length() if total else None),'search count')


def release_spec(count,act,study):
    return dict(mode='R',trial='01',calls=0,round='S504',decision='GO',grant=act,N=20796,
                count=count,audit=study)


def check(folder,receipt,scope,approval,cost,prior=0):
    start,end = lines(read(folder.with_suffix('.jsonl'),receipt))
    demand(start['event']=='START' and end['event']=='SUCCESS' and end['graph']=='AGREE'
           and start['scope']==scope and start['approval']==approval
           and start['calls']==end['calls']==0,'release')
    code = lines(read(BASE/'published504_matrix_01.jsonl',PUBLISHED['matrix']))[0]['code']
    demand(start['code']==code and set(code)=={p.name for p in HOME.glob('*.py')},'report code')
    for file,h in code.items():
        read(HOME/file,h)
    demand(folder==folder.resolve() and set(end['files'])==FIELDS|EXTRA and
           {p.name for p in folder.iterdir()}=={k+'.jsonl' for k in FIELDS|EXTRA},'inventory')
    tables = {}
    used = 65536
    for name,spec in end['files'].items():
        tables[name],size = table(folder,name,spec)
        used+=size
    demand(used==end['charged'] and used+prior==end['used']<=16*MIB and
           cost+end['used']==end['total']<=64*MIB,'storage')
    evidence = lines(read(DIR/('study504_'+scope['mode']+'_01.jsonl'),scope['audit']))
    for pub in (r for r in evidence if r['event']=='PUBLISHED'):
        demand(all(len(tables[k])==pub['files'][k]['rows'] for k in FIELDS),'source lengths')
    graph(tables['scores'],tables['dominance'],evidence[-1]['graph'])
    checks,err = flows(tables['slices'],tables['differences'])
    stats = contrasts(tables)
    adjustment(tables,scope['N'])
    print(scope['mode'],sum(map(len,tables.values())),checks,err,stats,end['total'])
    return end['used']


def artificial():
    fixtures()
    cost = lines(read(DIR/'study504_matrix_01.jsonl',WITNESS['matrix']))[-1]['total']
    used = 0
    for mode,pin in PUBLISHED.items():
        scope = dict(N=None,mode=mode,trial='01',audit=WITNESS[mode])
        used = check(BASE/f'published504_{mode}_01',pin,scope,None,cost,used)
    demand(used==6676480,'synthetic storage')


def historical(count,pair,act,study,grant,receipt):
    expected = permission(count,pair)
    demand(decode(read(DIR/'act01.json',act))==expected,'analysis grant')
    cost = verify('R',study,fixtures(),0,(expected,act))
    scope = release_spec(count,act,study)
    demand(decode(read(HOME/'release01.json',grant))==scope,'release grant')
    check(HOME/'published504_R_01',receipt,scope,grant,cost)


if __name__=='__main__':
    args = sys.argv[1:]
    if args==['fixtures']:
        artificial()
    else:
        demand(len(args)==6 and all(re.fullmatch('[a-f0-9]{64}',s) for s in args),
               'fixtures | COUNT PAIR ACT STUDY GRANT RECEIPT')
        historical(*args)
