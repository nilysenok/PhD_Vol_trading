"""Audit the S5-05 artificial coordinate mismatch from its signed public diagnostic."""
from fractions import Fraction as Q
from itertools import permutations

from audit_s505_run import BOOKS,HERE,ROLES,demand,lines,read

DIR = HERE/'S5/study05'
FAIL = '562de7b532ccb72e2d17aab8e33af150561aa15e97ace264fadd977d312bd49d'
FRONT = 'cc885b71bf767bc39422514a65400361a86765394283609728642f22e0d8d40a'
AXES = ('sh','annual','dd','days')
PAIRS = set(permutations(BOOKS[2:14],2)) | set(permutations([BOOKS[1],*BOOKS[14:]],2))
EXPECTED = {('A','B'):(Q(1,2**46),Q(0)),('E_A','E_B'):(Q(1,2**46),-Q(1,2**47))}
EXPECTED.update({(b,a):(-x,-y) for (a,b),(x,y) in EXPECTED.copy().items()})


def sign(x):
    return int(x>0)-int(x<0)


def relations(rows,known=None,shifts=None):
    """Both graphs must close under subtraction, even where an ordering differs."""
    known={} if known is None else known
    pairs={(r['a'],r['b']):r for r in rows}
    demand(set(pairs)==PAIRS and len(pairs)==len(rows)==288,'ordered pair inventory')
    ordered={}
    disagreements={}
    for (a,b),r in pairs.items():
        signs=[]
        for role in ROLES:
            values=tuple(map(Q,r[role]))
            demand(len(values)==4 and list(map(str,values))==r[role],'canonical representation')
            demand(r['edge'] is (min(values)>=0 and max(values)>0),'edge')
            signs.append(list(map(sign,values)))
            ordered[a,b,role]=values
        demand(signs[0]==r['signs'] and signs[1]==r.get('other_signs',r['signs']),'signed axes')
        if signs[0]!=signs[1]:
            demand([k for k,x,y in zip(AXES,*signs) if x!=y]==['annual'],'unexpected axis')
            disagreements[a,b]=tuple(ordered[a,b,k][1] for k in ROLES)
        if shifts is not None:
            for i,k in enumerate(AXES):
                demand(ordered[a,b,ROLES[1]][i]-ordered[a,b,ROLES[0]][i]==
                       shifts.get((b,k),0)-shifts.get((a,k),0),'book shift')
    demand(disagreements==known,'unapproved coordinate difference')
    for (a,b,role),v in ordered.items():
        demand(all(x==-y for x,y in zip(v,ordered[b,a,role])),'reciprocity')
        anchor='E_REF' if a.startswith('E_') else 'N'
        if anchor not in (a,b):
            demand(all(x==y-z for x,y,z in zip(v,ordered[anchor,b,role],
                                                ordered[anchor,a,role])),'inconsistent triangle')
    return pairs


def records():
    before=lines(read(DIR/'study505_matrix_01.jsonl',FAIL))
    demand(before[-1]['event']=='ERROR' and before[-1]['reason']==
           """ValueError("coordinate order ('A', 'B')")""" and before[-2]['charged']==6979584,
           'preserve first failure')
    log=lines(read(HERE/'S5/audit05/front01.jsonl',FRONT))
    first,end=log[0],log[-1]
    demand(first['event']=='START' and first['sha']==FAIL and first['scores']==
           {r['role']:r['files']['scores']['sha256'] for r in before if r['event']=='PUBLISHED'},
           'scores')
    read(HERE/'S5/audit05/matrix_front.py',first['source'])
    demand(end['event']=='SUCCESS' and end['pairs']==288 and end['fields']==175 and
           not any(r['calls'] for r in log+before),'diagnostic')
    shifts={}
    for r in (v for block in log for v in block.get('changes',[])):
        key=(r['book'],r['field'])
        demand(key not in shifts and key[0] in BOOKS and key[1] in
               {*AXES,'exposure','w5',*(f'sh_{y}' for y in range(2015,2022))},'changed field')
        delta=Q(r['after'])-Q(r['before'])
        demand(str(delta)==r['delta'] and sign(delta)==r['sign'] and
               0<abs(delta)<=Q(2,10**12),'field delta')
        shifts[key]=delta
    demand(len(shifts)==175,'field count')
    result=[]
    for r in (v for block in log for v in block.get('items',[])):
        x,y=r['author'],r['independent']
        axes=[k for k,u,v in zip(AXES,x['signs'],y['signs']) if u!=v]
        demand(r['axes']==axes and not r['changed'] and x['edge']==y['edge'],'synthetic edge')
        result.append(dict(a=r['a'],b=r['b'],edge=x['edge'],author=x['diff'],independent=y['diff'],
                           signs=x['signs'],other_signs=y['signs']))
    demand(end['affected']==[[r['a'],r['b'],['annual'],False] for r in result
                            if r['signs']!=r['other_signs']],'terminal list')
    return list(relations(result,EXPECTED,shifts).values())


if __name__=='__main__':
    rows=records()
    print(len(rows),sum(r['edge'] for r in rows),sum(r['signs']!=r['other_signs'] for r in rows))
