"""Read-only aggregation check. Run from docs/plany/gibrid, with python3 -B."""
import csv, hashlib, io, json, math, re, sys
from pathlib import Path
from itertools import product
from collections import Counter

R = (576,577,578)
H = ('1','5','22')
K = ('5','22','63')
P = ('full','T2019')
G = dict(zip(product(P,H), (.292,.469,.678,.207,.293,.310)))
SHAS = {}
def load(path):
    b = Path(path).read_bytes()
    SHAS[path] = hashlib.sha256(b).hexdigest()
    return b.decode('utf-8-sig')
def csvs(path):
    return list(csv.DictReader(io.StringIO(load(path))))
def keyed(rows,*cols):
    d = {tuple(r[c] for c in cols):r for r in rows}
    assert len(d)==len(rows),cols
    return d
def near(x,y):
    assert math.isclose(float(x),float(y),rel_tol=1e-12,abs_tol=1e-14),(x,y)
def checksums():
    for path in sorted(SHAS):
        print(SHAS[path],path)

def early():
    cols=('branch','block','h','k')
    U=csvs('g006/knowledge/EARLY_576_578.csv')
    actual=keyed(U,'round',*cols,'field')
    expected=set()
    deviations=[]
    for n in R:
        a=keyed(csvs(f'proverka/ADMISSION_{n}.csv'),'h','k')
        assert set(a)==set(product(H,K))
        assert all(r['passed']=='False' for r in a.values())
        print(n,'admission 0/9, max quarters per branch',
              [max(int(v[p+'_quarters']) for v in a.values()) for p in P])
        for file in ['unbounded']:
            path=f'early_{n}/{file}.csv'
            src=keyed(csvs(path),*cols)
            chk=keyed(csvs('proverka/'+path),*cols)
            assert src.keys()==chk.keys() and len(src)==162
            for key,source in src.items():
                for field in ('loss',):
                    key0=(str(n),*key,field)
                    expected.add(key0)
                    x=actual[key0]
                    assert x['attempts']=='1' and x['openings']=='0'
                    assert x['source']==path and x['sha256']==SHAS[path]
                    assert float(x['value'])==float(source[field])
                    near(x['value'],chk[key][field])
                    deviations.append(abs(float(x['value'])-float(chk[key][field])))
        V=keyed(csvs(f'proverka/early_{n}/validation.csv'),*cols)
        assert set(V)==set(src)
        for key,r in V.items():
            near(r['unbounded'],actual[(str(n),*key,'loss')]['value'])
            if key[1].isdigit() and key[2]=='22':
                print(n,*key,'changes vs base C F T V',*(round(float(r['model'])-float(r[f]),9)
                       for f in ('base','control','v0','diagonal','unbounded')))
    assert set(actual)==expected and len(actual)==486
    print('Early PASS',Counter(x['field'] for x in U),'max error',max(deviations))

def holm(rows):
    order=sorted(rows,key=lambda key:float(rows[key]['p2']))
    cur=0.; result={}
    for i,k in enumerate(order):
        cur=max(cur,min(1.,(len(order)-i)*float(rows[k]['p2'])))
        result[k]=cur
    return result

M={}; D={}
def round_check(n,independent=True):
    path=f'krug_{n}/'
    keys=('pravilo','period','h')
    rez=keyed(csvs(path+'REZ.csv'),*keys)
    z=keyed(csvs(path+'ZNACH.csv'),*keys)
    dm=keyed(csvs(path+'DM_BENCHMARKS.csv'),*keys,'benchmark')
    assert set(rez)==set(z) and len(z)==36 and len(dm)==54
    if independent:
        summ=keyed(csvs(f'proverka/SUMMARY_{n}.csv'),'rule','period','h')
        assert len(summ)==18
    for key,v in z.items():
        name,p,h=key
        M[key]=float(rez[key]['m17'])
        near(M[key],v['m17_pravilo'])
        D[key]=v
        if p in ('full','full_bez2022'):
            for col in ('p2','dm','lag','T','mean_d','lrv','dm_hln','p2_hln'):
                near(dm[key+('harj',)][col],v[col])
                if independent:
                    near(summ[key][col],v[col])
    for name,p in product([f'H{n}_P{k}' for k in K],('full','full_bez2022')):
        group={k:r for k,r in dm.items() if k[:2]==(name,p)}
        assert set(k[2:] for k in group)==set(product(H,('lgbm','xgb','harj')))
        for key,value in holm(group).items():
            near(value,group[key]['p2_holm9'])
        for key,value in holm({k:r for k,r in group.items() if k[-1]=='harj'}).items():
            near(value,group[key]['p2_holm3_harj'])
            if p=='full':
                near(value,z[key[:3]]['p2_holm3'])
                D[key[:3]]['bench9']=group[key]['p2_holm9']
    # Separate diagnostic family in ZNACH, never used for the reported Holm-9.
    for name in {k[0] for k in z}:
        family={k:r for k,r in z.items() if k[0]==name and k[1]!='extended'}
        assert len(family)==9
        for key,v in holm(family).items():
            near(v,z[key]['p2_holm9'])
    if n==152:return
    attempts=keyed(csvs(path+f'POPYTKI_k{n}.csv'),'pravilo','period','gorizont')
    assert attempts.keys()==rez.keys()
    for key,r in attempts.items():
        assert float(r['m17'])==M[key] and r['kartochka']==f'K{n+3}'
    openings=keyed(csvs(path+f'OTKRYTIYA_k{n}.csv'),'pravilo','period','gorizont')
    assert set(openings)=={k for k in rez if k[1] in P} and len(openings)==18
    print('Round tables checked',n,'36/18','independent D0',independent)

def registry():
    for tag in ('POPYTKI','OTKRYTIYA'):
        rows=[r for r in csvs(tag+'.csv') if int(r['krug'])<=578]
        assert [int(r['nomer']) for r in rows]==list(range(1,len(rows)+1))
        for n in R:
            x=[r for r in rows if int(r['krug'])==n]
            y=csvs(f'krug_{n}/{tag}_k{n}.csv')
            assert len(x)==len(y)
            for i,(a,b) in enumerate(zip(x,y),1):
                assert int(b['nomer'])==i
                for field in a:
                    if field=='m17':near(a[field],b[field])
                    elif field!='nomer' and not field.startswith('nakop_'):
                        assert a[field]==b[field],(a,b)
        if tag=='POPYTKI':
            attempts=len(rows)
            assert attempts==23607+108
        else:
            assert len(rows)==6182+6000+54
            for p,b0,b1 in zip(P,(2054,1993),(6182,6000)):
                def counts(rr):
                    v=[r['pravilo'] for r in rr if r['period']==p]
                    return len(set(v)),len(v)
                old=[r for r in rows if int(r['krug'])<=575]
                assert counts(old)==(b0,b1),(p,counts(old))
                for i in range(len(old)+1,len(rows)+1):
                    last=rows[i-1]
                    assert counts(rows[:i])==tuple(int(last[f'nakop_{k}_{p}']) for k in ('pary','chisla'))
                assert counts(rows)==(b0+9,b1+27)
    prev=load('SVODKA_573_575.md')
    assert all(str(t) in prev for t in (23607,5526,163,432,702,30614,2054,2003,6182,6063))
    assert attempts+5526+486+163+432+1+3+702+180==30614+108+486==31208
    assert (2054+9,2003+9,6182+27,6063+27)==(2063,2012,6209,6090)
    print('Central registers 23715, 2063/2002, 6209/6027; all 31208 2063/2012 6209/6090')

def values(name,h):
    z=D[name,'full',h]
    return [float(p) for p in (z['p2'],z['p2_holm3'],z['bench9'],D[name,'full_bez2022',h]['p2'],D[name,'extended',h]['p2'])]

def report():
    s=load('SVODKA_576_578.md').strip()
    f=load('OTCHET_krugi_576_578.md')
    assert s in f
    normalized=' '.join(s.split())
    assert 'В этих срезах менялась и средняя Y. Причинность не проверялась.' in normalized
    assert 'При распознавании роста на 10% на десятой части' in normalized
    assert 'Момент фактической доставки не установлен' in load('g006/sources/s16/PASPORT.md')
    assert s.endswith('Следующий абзац относится только к основному реестру.')
    for numeric in ('0,231964','0,336858','0,406200','0,014002','0,007354','0,9441','0,9966',
                    '0,368356','0,368836','0,369292','0,000469','0,081451'):
        assert numeric in s,numeric
    assert '0 из 27 пар' in s and 'Ни один не прошёл планки 0, 2 или 3' in s
    assert all(len(line)<=50 for block in f.split('```')[1::2] for line in block.splitlines())
    assert all(str(t) in s for t in (23715,'2063/2002','6209/6027',486,6012,163,432,702,31208,'2063/2012','6209/6090','0 из 27'))
    assert 'К концу круга 578 учтено 23715 попыток' in f
    assert '2063 и 2002 пар, 6209 и 6027 чисел' in f
    name='H152_P22'
    def ru(t):
        return t.replace('.',',').replace('-','−')
    lines=[' '.join(l.split()) for l in s.splitlines()]
    names=[f'H{n}_P{k}' for n,k in product(R,K)]
    for p,label in zip(P,('full','2019')):
        winners=[min(names,key=lambda r:M[r,p,h]) for h in H]
        for h in H:
            x=M[name,p,h]; y=G[p,h]
            assert ru(f'{label} {h} {y:.3f} {x:.6f} {x-y:+.6f} '+('да' if x<=y else 'выше')) in lines
        sample=label+' '+' '.join(ru(f'{M[r,p,h]:.6f}') for r,h in zip(winners,H))
        i=lines.index(sample)
        assert lines[i+1]==' '.join(winners)
    for p,label in [('full_bez2022','Без 2022'),('extended','По 03.02.2026')]:
        assert label+' '+' '.join(ru(f'{M[name,p,h]:.6f}') for h in H) in lines
    for h in H:
        vals=values(name,h)
        assert h+' '+' '.join(ru(f'{v:.5f}' if v>=1e-5 else f'{v:.2e}') for v in vals[:4]) in lines
    best={(r['period'],r['h']):float(r['m17_luchshej']) for r in csvs('krug_7/REZ.csv')}
    for key in G:
        near_loss=min(float(v['m17_po_loss']) for v in csvs('sverka/SVERKA_QLIKE.csv') if (v['period'],v['h'])==key)
        assert abs(near_loss-best[key])<5.1e-10
    parts=re.split(r'^### (H57[678]_P\d+)\s*$',f,flags=re.M)
    assert sorted(parts[1::2])==sorted(names)
    counts=Counter()
    for r,section in zip(parts[1::2],parts[2::2]):
        matches=[l.split() for l in section.splitlines() if re.match(r'^\s*\d',l)]
        assert len(matches)==12,(r,matches)
        for row,(p,h) in zip(matches,product(P+('extended',),H)):
            x=M[r,p,h]; y=G['full' if p=='extended' else p,h]
            label={'full':'2017–25','T2019':'2019','extended':'03.02'}[p]
            want=[label,h,f'{y:.3f}',f'{x:.6f}',f'{x-y:+.6f}','да' if x<=y else 'нет']
            assert row==want,(r,row,want)
        for row,h in zip(matches[9:],H):
            want=[h]+[f'{v:.4g}' for v in values(r,h)]
            assert row==want,(r,row,want)
        target={(p,h) for p,h in G if M[r,p,h]<=G[p,h]}
        assert target=={('full','5'),('full','22')}
        wins=sum(M[r,p,h]<best[p,h] for p,h in G)
        levels=[wins==6,all(M[r,'full',h]<=a for h,a in zip(H,(.3,.6,.7))),
                all(float(D[r,'full',h]['mean_d'])>0 and values(r,h)[0]<.01 for h in H),len(target)==6]
        q=[l.split() for l in parts[0].splitlines() if l.startswith(r+' ') and '/6' in l]
        assert q==[[r,f'{wins}/6',f'{len(target)}/6']+['+' if z else '−' for z in levels]],(r,q)
        counts.update(i for i,v in enumerate(levels) if v)
        assert wins==5 and M[r,'T2019','22']>best['T2019','22']
        assert levels[1]==(r=='H576_P5')
    assert counts=={1:1}
    print('Aggregate tables PASS: reference 6 goals + 12 loss + 12 significance, 6 minima/names, 81 target rows, 135 p-values, levels 0/1/0/0')

def detail():
    ref=M['H152_P22','T2019','22']
    assert [round(M['H576_P5','T2019',h],6) for h in H]==[.231964,.336858,.406200]
    # The independent early coefficient exports carry the individual contrasts.
    params={n:csvs(f'proverka/early_{n}/coef.csv') for n in (576,577)}
    vals={n:keyed(csvs(f'proverka/early_{n}/validation.csv'),'branch','block','h','k') for n in (577,578)}
    parts=keyed(csvs('proverka/early_578/decomposition.csv'),'branch','h','rule')
    for p,y in zip(P,('2016','2018')):
        def system(n,k):
            rows=[r for r in params[n] if (r['cut'],r['k'],r['h'],r['model'])==(y+'-01-01',k,'22','P')]
            assert len(rows)==len({r['ticker'] for r in rows})==17
            return rows
        a=system(576,'5')
        assert all(float(r['b3'])>0 and float(r['b5'])<0 for r in a)
        for r in a:
            assert abs(float(r['b8'])-math.fsum(float(r[f'b{i}']) for i in [5,6,7]))<1e-11
        print('576',y,'negative delta Y',len(a), 'mean A,D,I,R',*[math.fsum(float(r[f'b{i}']) for r in a)/17 for i in [5,6,7,8]])
        b=system(577,'22')
        slopes={float(r['b11']) for r in b}
        assert len(slopes)==1 and (min(slopes)<0 if y=='2016' else min(slopes)>0)
        for col in ['b8','b12','b16']:
            assert abs(math.fsum(float(r[col]) for r in b))<1e-11
        for col in ['b14','b15']:
            assert abs(math.fsum(float(r[col])-1 for r in b))<1e-11
        r=vals[577][p,y,'22','22']
        diffT=float(r['model'])-float(r['diagonal'])
        diffV=float(r['model'])-float(r['unbounded'])
        assert diffT<0 and (diffV>0 if y=='2016' else diffV<0)
        near(r['unbounded'],r['v0'])
        print('577',y,'slope',slopes,'P22-T, P22-V',diffT,diffV)
        r=vals[578][p,y,'22','5']
        diffF=float(r['model'])-float(r['v0'])
        diffT=float(r['model'])-float(r['diagonal'])
        personal=float(parts[p,'22','P5']['personal'])-float(parts[p,'22','I']['personal'])
        assert diffF<0 and personal>0 and (diffT<0 if y=='2016' else diffT>0)
        print('578',y,'P5-F, personal, P5-T',diffF,personal,diffT)
    diffs=[M['H578_P63',p,'22']-M['H152_P22',p,'22'] for p in P]
    assert [round(v,6) for v in diffs]==[-.007354,.014002]
    j=keyed(csvs('deep_578/JOINT.csv'),'period','h','k')
    q=j['T2019','22','22']
    corr=[float(q[c]) for c in ('c12','c13','c23')]
    assert round(min(corr),4)==.9441 and round(max(corr),4)==.9966
    minima=[ref-float(j['T2019','22',k]['oracle']) for k in K]
    assert [round(v,6) for v in minima]==[.368356,.368836,.369292] and min(minima)>.310
    print('578 P63 delta',diffs,'diagnostic JOINT',minima,'correlations',corr)
    assert round(.1*(.1-math.log1p(.1)),6)==.000469
    assert 'без допуска' in load('g006/sources/S19_PRE.md')
    print('Early claims, S19 status, scenario positive 10% PASS')

if __name__=='__main__':
    assert __debug__ and sys.argv[1:] in (['--tables'],['--final'])
    early()
    registry()
    round_check(152,False)
    for n in R:
        assert 'PASS' in load(f'proverka/VERDIKT_EARLY_{n}.md')
        done=Path(f'proverka/VERDIKT_{n}.md').is_file()
        if sys.argv[1]=='--final' or n==576 or done:
            assert 'PASS' in load(f'proverka/VERDIKT_{n}.md')
            aggregate=json.loads(load(f'proverka/CHECK_AGGREGATE_{n}_INITIAL.txt').splitlines()[0])
            assert aggregate['status']=='PASS' and aggregate['groups']==1713
            assert aggregate['summaries']==18 and aggregate['joint']==18*(n==578)
            assert aggregate['diagnostic_openings']==aggregate['new_forecasts']==0
            logfiles=sorted(Path('proverka').glob(f'CHECK_OTCHET_{n}_TABLES*.txt'))
            assert any('PASS' in load(str(path)) for path in logfiles)
        else:
            print('Still provisional',n)
        d0=Path(f'proverka/CHECK_D0_{n}_INITIAL.txt')
        known=d0.is_file() and f'PASS {n} 18 summary' in load(str(d0))
        round_check(n,done or known)
    report()
    detail()
    assert 'ни одной полной общей даты' in load('g006/checks/s16/VERDIKT.md')
    checksums()
    print('PASS summary tables and counts',sys.argv[1], 'Forecast verdicts by round are separate.')
