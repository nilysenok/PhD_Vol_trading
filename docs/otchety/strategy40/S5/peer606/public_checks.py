"""No file access. Extra checks for 21030, 84 periods and nonoverlapping cohort sums."""
from itertools import product
from math import fsum

from . import matrix04
from .invariants import Compare, natural, require, same_keys
from .labels import translate,preserved
from .matrix02 import sides
from .periods import number,flag
from .record import packed
from .universe import BOOKS, PART, YEARS, STAT_KEYS, JOINT, arrange
from .matrix import digest

COUNT=21030
COUNT_HASH='51a2193543e01a2a39e7126892995b17299f7c72adf3b9989a66fcf511b3c1df'
PREVIOUS='539d77f1667ad8106d43af9d34198725fb844ffce8153231df0b9b30b8b01bd3'
SYNTH='e547c5adaf45abce830a67c4ca765d2d2c9318f905fa39e60b9c6165f9148019'


def verify_count(data):
    require(data['event']=='PASS' and data['previous']==PREVIOUS,'counter link')
    require(data['current']==dict(S5=9743,S6=11287)
            and sum(data['current'].values())==data['N']==COUNT,'search history')
    ids=[]
    require(len(data['publications'])==2,'publication count')
    for p,r,n in zip(data['publications'],('author','independent'),(508600320,575717376)):
        require((p['role'],p['strategy'],p['files'],p['charged'])==(r,'S6',613,n),'role',r)
        require(len(p['ids'])==26,'IDs',r)
        ids.extend(p['ids'])
    require(len(set(ids))==52,'duplicate ID')


def check_calendar(d):
    months={f'{y}-{m:02}' for y,m in product(range(2015,2022),range(1,13))}
    quarters={f'{y}Q{j}' for y,j in product(range(2015,2022),range(1,5))}
    for p in BOOKS:
        for field,items in (('period',months),('quarter',quarters)):
            labels={v for path,k,v in d['days'] if path==p and k==field}
            same_keys(labels,items,('R coverage',p,field))


def families(d):
    counts={}
    for s in STAT_KEYS:
        key='~'.join(s)
        entry={}
        for g,n in [('B4',16),('B7',128)]:
            row=d['masks'][(*s,g,0)]
            scaled=min(n,COUNT*natural(row['n']))
            require(natural(row['corrected'])==scaled==n and natural(row['holm'])==n,
                    s,'resolution',g)
            entry[g]=[natural(row[k]) for k in ('n','nmax','holm','corrected')]
        counts[key]=entry
    require(len(counts)==124,'124 unique keys')
    return counts


def shifts(d):
    """Keep annual and symbol omissions separate, including losses at an exact tie."""
    out={}
    for k in STAT_KEYS:
        counters={'P':0,'Y':0}
        for axis in ('P','Y'):
            groups=[r for key,r in d['omissions'].items()
                    if key[:4]==k and key[-2]==axis and flag(r['active'])]
            require(len(groups)==(len(YEARS[k[2]]) if axis=='Y' else 17),k,axis)
            counters[axis]=sum(flag(v['change']) for v in groups)
        out['~'.join(k)]=counters
    return out


def money(d):
    rows={}
    for key,r in d['pairs'].items():
        fields=('delta_X','delta_K','delta_net','X_a','X_b','K_a','K_b','net_a','net_b')
        row={k:number(r[k]) for k in fields}
        row['pass_X'], row['pass_K'] = r['pass_X'], r['pass_K']
        rows['/'.join(key)]=row
    return rows


def cost_and_hours(d,check):
    """Separate periods and cumulative totals. Never sum R and its two components."""
    terms={}
    for p,part in product(BOOKS,(*PART,'R')):
        key=p+'/'+part
        row=d['amounts'][p,part,'all']
        terms[key] = {k:number(row[k]) for k in
                      ('buys','sides','closed','daily_net','daily_fee','daily_xs','daily_rf')}
        if p in JOINT:
            for field in ('net','fee','gn','gi','b','dv'):
                movement = number(d['evening'][p,part][field+'_day'])
                day = number(d['amounts'][p,part,'DAY']['daily_'+field])
                check.close(movement,day,(key,field,'day by calendar'))
    for p in BOOKS:
        for k in terms[p+'/R']:
            by_part=fsum(terms[p+'/'+part][k] for part in PART)
            check.close(by_part,terms[p+'/R'][k], (p,'parts',k))
    return terms


def validate(tables,source_count):
    verify_count(source_count)
    backup=digest(packed(tables))
    converted,counts=translate(tables)
    result=matrix04.audit(converted,COUNT)
    d=arrange(tables)
    check_calendar(d)
    check=Compare()
    values=dict(costs=cost_and_hours(d,check),pairs=money(d),sign_changes=sides(tables),
                losses=shifts(d),tests=families(d))
    preserved(tables,converted)
    require(backup==digest(packed(tables)),'original table drift')
    return dict(**result,**values,original=backup,statuses=counts,extra_checks=check.count,
                extra_error=check.largest,extra_where=check.where)
