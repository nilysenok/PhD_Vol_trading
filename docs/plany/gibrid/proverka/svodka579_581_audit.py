"""Independent audit of published aggregates only; no forecast panels or author code."""
import importlib.util, math,re
from pathlib import Path
from itertools import product
from collections import Counter
spec=importlib.util.spec_from_file_location('previous','proverka/svodka576_578_audit.py')
a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)
a.R=(579,580,581)
csvs,keyed,load,near=a.csvs,a.keyed,a.load,a.near
H,K,P=a.H,a.K,a.P
U=csvs('g006/knowledge/EARLY_579_581.csv');actual=keyed(U,'round','branch','block','h','k','field');expected=set()
for n in a.R:
    adm=keyed(csvs(f'proverka/ADMISSION_{n}.csv'),'h','k')
    assert set(adm)==set(product(H,K)) and all(r['passed']=='False' for r in adm.values())
    path=f'early_{n}/unbounded.csv';src=keyed(csvs(path),'branch','block','h','k')
    chk=keyed(csvs('proverka/'+path),'branch','block','h','k')
    val=keyed(csvs(f'proverka/early_{n}/validation.csv'),'branch','block','h','k')
    assert src.keys()==chk.keys()==val.keys() and len(src)==162
    for key,row in src.items():
        k=(str(n),*key,'loss');expected.add(k);r=actual[k]
        assert r['source']==path and r['sha256']==a.SHAS[path]
        assert r['attempts']=='1' and r['openings']=='0'
        assert float(r['value'])==float(row['loss'])
        near(r['value'],chk[key]['loss']);near(r['value'],val[key]['unbounded'])
path='early_580/interaction.csv';cross=keyed(csvs(path),'year')
for branch,year in zip(P,('2016','2018')):
    k=('580',branch,year,'22','','cross');expected.add(k);r=actual[k]
    assert r['source']==path and r['sha256']==a.SHAS[path]
    assert r['attempts']=='1' and r['openings']=='0'
    assert float(r['value'])==float(cross[year,]['cross'])
assert actual.keys()==expected and len(U)==488
assert Counter(r['field'] for r in U)=={'loss':486,'cross':2}
print('EARLY PASS: 486 V + 2 cross, SHA and independent values, admission0/27')
for tag in ('POPYTKI','OTKRYTIYA'):
    rows=[r for r in csvs(tag+'.csv') if int(r['krug'])<=581]
    assert [int(r['nomer']) for r in rows]==list(range(1,len(rows)+1))
    for n in a.R:
        x=[r for r in rows if int(r['krug'])==n];y=csvs(f'krug_{n}/{tag}_k{n}.csv');assert len(x)==len(y)
        for i,(v,w) in enumerate(zip(x,y),1):
            assert int(w['nomer'])==i
            for field in v:
                if field=='m17':near(v[field],w[field])
                elif field!='nomer' and not field.startswith('nakop_'): assert v[field]==w[field],(field,v,w)
    if tag=='POPYTKI':assert len(rows)==23823==23715+108
    else:
        assert len(rows)==6236+6054
        old=[r for r in rows if int(r['krug'])<=578]
        for p,b0,b1 in zip(P,(2063,2002),(6209,6027)):
            def counts(rr):
                v=[r['pravilo'] for r in rr if r['period']==p];return len(set(v)),len(v)
            assert counts(old)==(b0,b1)
            for i in range(len(old)+1,len(rows)+1):assert counts(rows[:i])==tuple(int(rows[i-1][f'nakop_{k}_{p}']) for k in ('pary','chisla'))
            assert counts(rows)==(b0+9,b1+27)
assert 23823+6012+488+163+432+1+3+702+180==31804
print('Counters PASS main23823 2072/2011 6236/6054; early6500; all31804 2072/2021 6236/6117')
a.round_check(152,False)
for n in a.R:
    a.round_check(n,Path(f'proverka/SUMMARY_{n}.csv').is_file())
    if Path(f'proverka/VERDIKT_{n}.md').is_file():assert 'PASS' in load(f'proverka/VERDIKT_{n}.md')
    else:print('PROVISIONAL independent full forecast verdict pending',n)
s=load('SVODKA_579_581.md').strip();f=load('OTCHET_krugi_579_581.md');assert s in f
norm=' '.join(s.split())
for text in ['580. Только диагностика.','Для утра s он неизвестен.','Номинальные p не учитывают всю историю отбора.','соответствующие итоги предварительны.']:assert text in norm,text
assert '580' in load('g006/knowledge/BOUNDARY580.md')
assert all(len(line)<=60 for block in f.split('```')[1::2] for line in block.splitlines())
for t in (23823,'2072/2011','6236/6054',486,6500,163,432,702,31804,'2072/2021','6236/6117','0 из 27'):assert str(t) in s,t
assert 'К концу круга 581 учтено 23823 попыток' in f
assert '2072 и 2011 пар, 6236 и 6054 чисел' in f
M,D,G=a.M,a.D,a.G
ru=lambda x:x.replace('.',',').replace('-','−')
lines=[' '.join(l.split()) for l in s.splitlines()];names=[f'H{n}_P{k}' for n,k in product(a.R,K)]
for p,label in zip(P,('full','2019')):
    winners=[min(names,key=lambda r:M[r,p,h]) for h in H]
    for h in H:
        x=M['H152_P22',p,h];y=G[p,h]
        assert ru(f'{label} {h} {y:.3f} {x:.6f} {x-y:+.6f} '+('да' if x<=y else 'выше')) in lines
    i=lines.index(label+' '+' '.join(ru(f'{M[r,p,h]:.6f}') for r,h in zip(winners,H)));assert lines[i+1]==' '.join(winners)
for p,label in [('full_bez2022','Без 2022'),('extended','По 03.02.2026')]:assert label+' '+' '.join(ru(f'{M["H152_P22",p,h]:.6f}') for h in H) in lines
for h in H:assert h+' '+' '.join(ru(f'{v:.5f}' if v>=1e-5 else f'{v:.2e}') for v in a.values('H152_P22',h)[:4]) in lines
best={(r['period'],r['h']):float(r['m17_luchshej']) for r in csvs('krug_7/REZ.csv')}
parts=re.split(r'^### (H(?:579|580|581)_P\d+)\s*$',f,flags=re.M);assert sorted(parts[1::2])==sorted(names)
for name,section in zip(parts[1::2],parts[2::2]):
    matches=[l.split() for l in section.splitlines() if re.match(r'^\s*\d',l)];assert len(matches)==12
    for row,(p,h) in zip(matches,product(P+('extended',),H)):
        x=M[name,p,h];y=G['full' if p=='extended' else p,h];label={'full':'2017–25','T2019':'2019','extended':'03.02'}[p]
        assert row==[label,h,f'{y:.3f}',f'{x:.6f}',f'{x-y:+.6f}','да' if x<=y else 'нет'],(name,row)
    for row,h in zip(matches[9:],H):assert row==[h]+[f'{v:.4g}' for v in a.values(name,h)]
    targets={(p,h) for p,h in G if M[name,p,h]<=G[p,h]};assert targets=={('full','5'),('full','22')}
    wins=sum(M[name,p,h]<best[p,h] for p,h in G);assert wins==5
    levels=[wins==6,all(M[name,'full',h]<=v for h,v in zip(H,(.3,.6,.7))),all(float(D[name,'full',h]['mean_d'])>0 and a.values(name,h)[0]<.01 for h in H),len(targets)==6];assert not any(levels)
    q=[l.split() for l in parts[0].splitlines() if l.startswith(name+' ') and '/6' in l];assert q==[[name,'5/6','2/6','−','−','−','−']]
print('All report tables PASS: baseline, minima,81 loss rows,135 p values,9 stages')
val=csvs('proverka/early_579/validation.csv');v=[r for r in val if r['branch']=='full' and r['block']=='2016'];assert len(v)==9 and all(float(r['model'])>float(r['diagonal']) for r in v)
for r in v:
    if r['h']=='22':assert (float(r['v0'])-float(r['unbounded']))/(float(r['v0'])-float(r['model']))>.5
q=[r for r in csvs('proverka/early_581/coef.csv') if (r['cut'],r['h'],r['k'],r['model'])==('2016-01-01','22','5','P')];assert len(q)==17
mass=[float(r['b3'])+float(r['b4']) for r in q];assert (round(min(mass),3),round(max(mass),3))==(5.147,6.535)
assert [round(M['H581_P63',p,'22']-M['H152_P22',p,'22'],6) for p in P]==[-.008922,.014058]
assert round(M['H581_P22','full_bez2022','22']-M['H152_P22','full_bez2022','22'],6)==.001728
assert [round(a.values('H581_P22',h)[0],6) for h in H]==[.013055,.138351,.223700]
assert float(D['H581_P22','full','22']['lrv'])>float(D['H152_P22','full','22']['lrv'])
j=keyed(csvs('deep_581/JOINT.csv'),'period','h','k');corr=[float(j['T2019','22','22'][c]) for c in ('c12','c13','c23')];assert (round(min(corr),4),round(max(corr),4))==(.9619,.9964)
assert [round(M['H152_P22','T2019','22']-float(j['T2019','22',k]['oracle']),6) for k in K]==[.368900,.368843,.368589]
assert round(.01*(.1-math.log1p(.1)),6)==.000047
print('Narrative arithmetic PASS; JOINT includes diagnostic580, no causal admission asserted')
a.checksums();print('PASS summary579–581; independent complete forecast audit581 remains separate')
