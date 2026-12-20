"""Cross-check only released S5-05 summaries, preserving every ordered sign and both cash ledgers."""
from collections import Counter
from fractions import Fraction
from itertools import combinations, product
from math import fsum
import re
import sys

from audit_s504_release import adjustment, index
from audit_s504_totals import EXTRA, PARTS, table
from audit_s505_contrasts import contrasts
from audit_s505_order import AXES, records, relations
from audit_s505_run import BASE, BOOKS, HERE, ROLES, decode, demand, lines, read
from audit_s505_study import DIR, FIELDS, MIB, ORIGINAL, WITNESS, fixtures, permission, verify

HOME = HERE/'S5/report05'
PUBLISHED = dict(cash='3ae066b7c848d393add277592ec8b677ab33fe27138d846da64fd668a74f01c2',
                 positive='25d4a122f864804e0a03f81cd6751cefb1fcfba49cc13b8f93a107ade1603b2f',
                 matrix='c873e9879a9d9b3ebde257faf245c56dd0e7e18041bcef41ecec979f31efa5ef')


def graph(scores,pairs,expected):
    by_name={r['book']:r for r in scores}
    demand(len(scores)==len(by_name)==26 and set(by_name)==set(BOOKS),'scores')
    observed=index(pairs,['a','b'],{(r['a'],r['b']) for r in expected})
    for saved in expected:
        a,b=saved['a'],saved['b']
        row=observed[a,b]
        changed=[]
        demand(row['edge']==saved['edge'] and not row['changed'],'published decision')
        for role in ROLES:
            demand(row[role+'_edge']==saved['edge'],'published edge')
        for i,k in enumerate(AXES):
            amount=Fraction(by_name[b][k])-Fraction(by_name[a][k])
            demand(str(amount)==saved['author'][i],'score subtraction')
            for role in ROLES:
                v=Fraction(saved[role][i])
                demand(row[role+'_'+k]==str(v) and row[role+'_sign_'+k]==(v>0)-(v<0),'ordered axis')
            if row['author_sign_'+k]!=row['independent_sign_'+k]:
                changed.append(k)
        demand(row['axes']==','.join(changed),'displayed discrepancy')


def expected_pairs():
    day=BOOKS[2:14]
    against={'A':'N MA OA M','B':'N MB OB M','C':'N M L CP CH'}
    controls={(a,b) for a,v in against.items() for b in v.split()}
    controls.update((k,'N') for k in day if k not in ('A','B','C','N'))
    controls.update(combinations('ABC',2))
    return ({(p+a,p+b) for a,b in controls for p in ('','E_')} |
            {('E_'+a,b) for a in day for b in (a,'E_REF')})


def flows(slices,differences):
    # differences.b names the second book. The numeric bar body is only in slices.b.
    keys=[r for r in slices if r['group'] in ('total','part')]
    totals={(r['book'],r['label']):r for r in keys}
    demand(len(keys)==78 and set(totals)==set(product(BOOKS,PARTS)),'totals')
    arms={(r['a'],r['b']) for r in differences}
    demand(arms==expected_pairs() and len(differences)==216 and
           {((r['a'],r['b']),r['part']) for r in differences}==set(product(arms,PARTS)),'pairs')
    errors=[]
    for r in differences:
        x,y=(totals[r[k],r['part']] for k in ('a','b'))
        delta={k:x[k]-y[k] for k in ('gn','gi','b','dv','net','exp','rf','xs','fee','forced','open_day')}
        gross=fsum(delta[k] for k in ('gn','gi','b','dv'))
        for k,v in delta.items():
            if k!='b':
                errors.append(abs(r[k]-v))
        errors.extend([abs(r['gross']-gross),abs(r['net']-(gross-delta['fee'])),
                       abs(r['xs']-(delta['net']-delta['rf'])),
                       abs(r['clean']-(delta['net']-delta['forced']-delta['open_day'])),
                       abs(r['net']-(r['entry_net']-r['transfer']))])
    demand(all(x<=2e-12 for x in errors),'gross or net')
    return len(errors),max(errors)


def rights(rows):
    """Rebuild the two repeat rights from FIRST alone, before the repeat filter."""
    inventory=Counter()
    accounts=Counter()
    fills={'CLOSED','LATE_EXIT','FORCED_OVERNIGHT','CENSORED'}
    for r in rows:
        arm=(r['book'],r['part'])
        state=r['state']
        kind=r['kind']
        reason=r['outcome']
        n=r['n']
        filled=reason in fills
        denied=r['reserve_denied']
        accepted=r['accepted']
        demand(0<=denied<=accepted<=n and 0<=r['different']<=accepted and
               0<=r['need_full']<=accepted and r['wanted']==(n if filled else 0),'reserves')
        demand((denied>0)==(r['reserve_deficit']>0) and
               (r['need_full']>0)==(r['full_deficit']>0),'shortfalls')
        demand(r['strict']==(n-denied if filled else 0) and r['own_denial']>=0,'funded')
        bucket='purchase' if filled else 'cancel' if reason=='CANCEL' else 'other'
        for field in ('accepted','need_full','different','reserve_denied','strict'):
            accounts[arm,bucket,field]+=r[field]
        if kind!='AGAIN' or state=='-':
            demand(state=='-' and r['eligible']==r['first_lost']==0,'no repeat')
        if kind=='FIRST' and reason in ('CANCEL','CLOSED'):
            demand(accepted==n,'initial order')
            label='X' if reason=='CANCEL' else 'Y'
            inventory[arm,label,'can']+=n-denied
            inventory[arm,label,'cannot']+=denied
        if kind=='AGAIN' and state!='-':
            demand(state in ('X','Y') and 0<=r['eligible']==n-r['first_lost'],'eligibility')
            inventory[arm,state,'can']-=r['eligible']
            inventory[arm,state,'cannot']-=r['first_lost']
            if state=='X':
                demand(not r['own_denial'],'spending between cancellation and retry')
    demand(not any(inventory.values()),'prior rights')
    return accounts


def balances(tables):
    # Reconcile the actual FIRST, AGAIN and NIGHT requests separately, by year group and state.
    ledger=Counter()
    for r in tables['reserve']:
        demand(r['wanted']==r['strict']+r['own_denial']+r['wanted_lost']
               and 0<=r['wanted_lost']<=r['first_lost']<=r['n']
               and 0<=r['strict']<=r['wanted']<=r['accepted']<=r['n'],'strict cash')
        key=tuple(r[k] for k in ('book','part','kind','state','outcome'))
        demand(key[2] in ('FIRST','AGAIN','NIGHT'),'request type')
        for k in ('n','accepted','wanted'):
            ledger[key,k]+=r[k]
    for r in tables['delay']:
        key=tuple(r[k] for k in ('book','part','kind','state','reason'))
        for k in ('n','accepted'):
            ledger[key,k]-=r[k]
        if key[2]=='NIGHT':
            demand(r['daylight']==0,'night counted as day')
        else:
            ledger[key,'wanted']-=r['daylight']
    counts=Counter()
    for r in tables['components']:
        key=tuple(r[k] for k in ('book','part','kind','state'))
        counts[key]+=r['n']
    day=Counter()
    for r in tables['reserve']:
        key=tuple(r[k] for k in ('book','part','kind','state'))
        day[key]+=r['wanted']
    demand(all(not v for (key,k),v in ledger.items() if k!='wanted' or key[2]!='NIGHT')
           and all(counts[k]==day[k] for k in set(counts)|set(day)),'per-state ledger')
    return rights(tables['reserve'])


def advances(tables):
    """Rebuild the 58 mandatory comparisons from the money rows and the entry cohorts."""
    controls={'A':'N MA OA M','B':'N MB OB M','C':'N M L CP CH'}
    agenda={'A':'X','B':'Y','C':'XY'}
    primary={'A':'MA','B':'MB','C':'M'}
    def good(row):
        return min(row['net'],row['xs'],row['clean'])>0 and row['k']>=0
    amounts={(r['a'],r['b'],r['part']):r for r in tables['differences']}
    states={(r['book'],r['state'],r['part']):r for r in tables['states']}
    demand(len(states)==len(tables['states'])==96,'entry arms')
    day={(r['book'],r['label']):r for r in tables['slices'] if r['group']=='part'}
    trials=Counter()
    for r in tables['stage']:
        tag,part=r['book'],r['part']
        letter=tag[-1]
        prefix=tag[:-1]
        arms=[prefix+k for k in controls[letter].split()]
        if prefix:
            arms.append('E_REF')
        rejected=[]
        for k in arms:
            passed=good(amounts[tag,k,part])
            trials[passed]+=1
            if not passed:
                rejected.append(k)
        demand(r['failed']==','.join(rejected) and r['money']==(not rejected),'money rules')
        demand(r['primary']==(prefix+primary[letter] not in rejected) and
               r['evening']==(('E_REF' not in rejected) if prefix else None),'benchmarks')
        alone=day[letter,part]
        demand(r['day']==(alone['net']>0 and alone['xs']>0),'day return')
        deficit=False
        negative=False
        for key in agenda[letter]:
            s=states[tag,key,part]
            enough=s['dates']>=20 and s['stocks']>=5
            demand(enough==s['supported'],'support')
            deficit|=not enough
            negative|=enough and s['net']<=0
        demand(r['retry']==('REJECT' if negative else 'INSUFFICIENT' if deficit else 'POSITIVE'),
               'retry income')
    demand(sum(trials.values())==58,'money roster')
    return trials[True]


def release_spec(count,act,study):
    return dict(mode='R',trial='01',calls=0,round='S505',decision='GO',grant=act,N=20888,
                count=count,audit=study)


def check(folder,receipt,scope,approval,cost,prior=0):
    start,end = lines(read(folder.with_suffix('.jsonl'),receipt))
    demand(start['event']=='START' and end['event']=='SUCCESS' and end['edge_changes']==0
           and (end['graph'],end['coordinates'])==(('COORDINATE_DISAGREEMENT',4)
                  if scope['mode']=='matrix' else ('AGREE',0))
           and start['scope']==scope and start['approval']==approval
           and start['calls']==end['calls']==0,'release')
    code = lines(read(BASE/'published505_matrix_01.jsonl',PUBLISHED['matrix']))[0]['code']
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
    evidence = lines(read(DIR/('study505_'+scope['mode']+'_01.jsonl'),scope['audit']))
    for pub in (r for r in evidence if r['event']=='PUBLISHED'):
        demand(all(len(tables[k])==pub['files'][k]['rows'] for k in FIELDS),'source lengths')
    proof=records() if scope['mode']=='matrix' else list(relations(evidence[-1]['graph']).values())
    graph(tables['scores'],tables['dominance'],proof)
    balances(tables)
    checks,err = flows(tables['slices'],tables['differences'])
    stats = contrasts(tables)
    stats['money_passed']=advances(tables)
    adjustment(tables,scope['N'])
    print(scope['mode'],sum(map(len,tables.values())),checks,err,stats,end['total'])
    return end['used']


def artificial():
    fixtures()
    cost = lines(read(HERE/'S5/strict05/matrix02.jsonl',WITNESS['matrix']))[-1]['spent']
    used = 0
    for mode,pin in PUBLISHED.items():
        scope = dict(N=None,mode=mode,trial='01',audit=ORIGINAL[mode],
                     supplement=WITNESS[mode] if mode=='matrix' else None)
        used = check(BASE/f'published505_{mode}_01',pin,scope,None,cost,used)
    demand(used==8843264,'synthetic storage')


def historical(count,pair,act,study,grant,receipt):
    expected = permission(count,pair)
    demand(decode(read(DIR/'act01.json',act))==expected,'analysis grant')
    cost = verify('R',study,fixtures(),0,(expected,act))
    scope = release_spec(count,act,study)
    demand(decode(read(HOME/'release01.json',grant))==scope,'release grant')
    check(HOME/'published505_R_01',receipt,scope,grant,cost)


if __name__=='__main__':
    args = sys.argv[1:]
    if args==['fixtures']:
        artificial()
    else:
        demand(len(args)==6 and all(re.fullmatch('[a-f0-9]{64}',s) for s in args),
               'fixtures | COUNT PAIR ACT STUDY GRANT RECEIPT')
        historical(*args)
