"""Independent audit of published aggregates only; no forecast panels or author code."""
import importlib.util, math,re
from pathlib import Path
from itertools import product
from collections import Counter
spec=importlib.util.spec_from_file_location('previous','proverka/svodka576_578_audit.py')
a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)
a.R=(582,583,584)
csvs,keyed,load,near=a.csvs,a.keyed,a.load,a.near
H,K,P=a.H,a.K,a.P
U=csvs('g006/knowledge/EARLY_582_584.csv');actual=keyed(U,'round','branch','block','h','k','field');expected=set()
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
path='early_582/interaction.csv';cross=keyed(csvs(path),'year')
for branch,year in zip(P,('2016','2018')):
    k=('582',branch,year,'22','','cross');expected.add(k);r=actual[k]
    assert r['source']==path and r['sha256']==a.SHAS[path]
    assert r['attempts']=='1' and r['openings']=='0'
    assert float(r['value'])==float(cross[year,]['cross'])
    near(r['value'],keyed(csvs('proverka/'+path),'year')[year,]['cross'])
assert actual.keys()==expected and len(U)==488
assert Counter(r['field'] for r in U)=={'loss':486,'cross':2}
print('EARLY PASS: 486 V + 2 cross, SHA and independent values, admission0/27')
for tag in ('POPYTKI','OTKRYTIYA'):
    rows=[r for r in csvs(tag+'.csv') if int(r['krug'])<=584]
    assert [int(r['nomer']) for r in rows]==list(range(1,len(rows)+1))
    for n in a.R:
        x=[r for r in rows if int(r['krug'])==n];y=csvs(f'krug_{n}/{tag}_k{n}.csv');assert len(x)==len(y)
        for i,(v,w) in enumerate(zip(x,y),1):
            assert int(w['nomer'])==i
            for field in v:
                if field=='m17':near(v[field],w[field])
                elif field!='nomer' and not field.startswith('nakop_'): assert v[field]==w[field],(field,v,w)
    if tag=='POPYTKI':assert len(rows)==23931==23823+108
    else:
        assert len(rows)==6263+6081
        old=[r for r in rows if int(r['krug'])<=581]
        for p,b0,b1 in zip(P,(2072,2011),(6236,6054)):
            def counts(rr):
                v=[r['pravilo'] for r in rr if r['period']==p];return len(set(v)),len(v)
            assert counts(old)==(b0,b1)
            for i in range(len(old)+1,len(rows)+1):assert counts(rows[:i])==tuple(int(rows[i-1][f'nakop_{k}_{p}']) for k in ('pary','chisla'))
            assert counts(rows)==(b0+9,b1+27)
assert '31804' in load('SVODKA_579_581.md') and 31804+108+488==32400
assert 23931+6500+488+163+432+1+3+702+180==32400
prev=load('SVODKA_579_581.md')
assert all(v in prev for v in ['2072/2021','6236/6117','6500','31804','23823'])
assert (2072+9,2021+9,6236+27,6117+27,6500+488)==(2081,2030,6263,6144,6988)
print('Counters PASS main23931 2081/2020 6263/6081; early6988; all32400 2081/2030 6263/6144')
a.round_check(152,False)
for n in a.R:
    a.round_check(n,Path(f'proverka/SUMMARY_{n}.csv').is_file())
    if Path(f'proverka/VERDIKT_{n}.md').is_file():assert 'PASS' in load(f'proverka/VERDIKT_{n}.md')
    else:print('PROVISIONAL independent full forecast verdict pending',n)
s=load('SVODKA_582_584.md').strip();f=load('OTCHET_krugi_582_584.md');assert s in f
norm=' '.join(s.split())
for text in ['580 остался диагностикой','Номинальные p не устраняют последствий отбора.','R14 учитывается отдельным реестром','соответствующие итоги предварительны.']:assert text in norm,text
assert 'один из восьми' in load('g006/sources/S21_CHECK.md')
assert all(len(line)<=60 for block in f.split('```')[1::2] for line in block.splitlines())
for t in (23931,'2081/2020','6263/6081',486,6988,163,432,702,32400,'2081/2030','6263/6144','0 из 27'):assert str(t) in s,t
assert 'К концу круга 584 учтено 23931 попыток' in f
assert '2081 и 2020 пар, 6263 и 6081 чисел' in f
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
parts=re.split(r'^### (H(?:582|583|584)_P\d+)\s*$',f,flags=re.M);assert sorted(parts[1::2])==sorted(names)
for name,section in zip(parts[1::2],parts[2::2]):
    matches=[l.split() for l in section.splitlines() if re.match(r'^\s*\d',l)];assert len(matches)==12
    for row,(p,h) in zip(matches,product(P+('extended',),H)):
        x=M[name,p,h];y=G['full' if p=='extended' else p,h];label={'full':'2017–25','T2019':'2019','extended':'03.02'}[p]
        assert row==[label,h,f'{y:.3f}',f'{x:.6f}',f'{x-y:+.6f}','да' if x<=y else 'нет'],(name,row)
    for row,h in zip(matches[9:],H):assert row==[h]+[f'{v:.4g}' for v in a.values(name,h)]
    targets={(p,h) for p,h in G if M[name,p,h]<=G[p,h]};assert targets=={('full','5'),('full','22')}
    wins=sum(M[name,p,h]<best[p,h] for p,h in G);assert wins==5 and {(p,h) for p,h in G if not M[name,p,h]<best[p,h]}=={('T2019','22')}
    levels=[wins==6,all(M[name,'full',h]<=v for h,v in zip(H,(.3,.6,.7))),all(float(D[name,'full',h]['mean_d'])>0 and a.values(name,h)[0]<.01 for h in H),len(targets)==6];assert levels==[False,name[1:4] in ['583','584'],False,False]
    q=[l.split() for l in parts[0].splitlines() if l.startswith(name+' ') and '/6' in l];assert q==[[name,'5/6','2/6','−','+' if levels[1] else '−','−','−']]
print('All report tables PASS: baseline, minima,81 loss rows,135 p values,9 stages')
for file in ['unbounded','validation','decomposition','interaction','diagnostics','COEF']:
    assert load('early_580/'+file+'.csv')==load('early_582/'+file+'.csv'),file
d=csvs('deep_582/DIFF580.csv')
assert len(keyed(d,'period','h','k','ticker'))==3*3*3*17
for p,expected in [('full',[363,369,369]),('T2019',[0,0,0])]:
    assert [sum(int(r['changed']) for r in d if r['period']==p and r['h']==h) for h in H]==expected
assert sum([363,369,369])==1101
print('582 six exact early tables, 1101 full, zero T2019')
for n,h,target in [(583,'1',[-.000751,-.002212]),(583,'22',[.000947,.001043]),(584,'22',[.018825,-.005327])]:
    v=keyed(csvs(f'proverka/early_{n}/validation.csv'),'branch','block','h','k')
    rec=[v[br,yr,h,'5'] for br,yr in [('full','2016'),('T2019','2018')]]
    delta=[round(float(row['model'])-float(row['diagonal']),6) for row in rec]
    assert delta==target,(n,h,delta)
ad=csvs('proverka/ADMISSION_583.csv')
assert all(int(r['full_quarters'])<3 and int(r['T2019_quarters'])<9 for r in ad)
assert [round(M['H583_P5',p,'1']-M['H582_P22',p,'1'],6) for p in P]==[-.004504,-.001913]
g=[r for r in csvs('deep_583/DELTA_GROUPS.csv') if r['h']=='1' and r['rule']=='H583_P5']
assert all(r['ref']=='H582_P22' for r in g)
for axis,count in [('year',9),('ticker',17)]:
    dx=[r for r in g if r['period']=='full' and r['axis']==axis]
    assert len(keyed(dx,'key'))==count and all(float(r['dq'])<0 for r in dx)
sample=[r for r in g if r['period']=='T2019' and r['axis']=='shock' and r['key']=='single']
assert len(sample)==1 and float(sample[0]['dq'])>0
assert [round(M['H584_P63',p,'22']-M['H152_P22',p,'22'],6) for p in P]==[-.010397,.014636]
assert [round(a.values('H584_P22',h)[0],6) for h in H]==[.011431,.137315,.224125]
j=keyed(csvs('deep_584/JOINT.csv'),'period','h','k')
corr=[float(j['T2019','22','22'][c]) for c in ('c12','c13','c23')]
assert (round(min(corr),4),round(max(corr),4))==(.8897,.9584)
assert [round(M['H152_P22','T2019','22']-float(j['T2019','22',k]['oracle']),6) for k in K]==[.366770,.366879,.366240]
for phrase in ['1101','0,004504','0,001913','0,010397','0,014636','0,011431 / 0,137315 / 0,224125','0,8897 до 0,9584','0,366770, 0,366879 и 0,366240','0,00177','0,00157','один из восьми','0 из 27 пар']:
    assert phrase in norm,phrase
assert len(set(float(r['dq']) for r in g if r['period']=='full' and r['axis']=='year'))>1
assert round(.1*(.2-math.log1p(.2)),5)==.00177
assert round(.1*(math.log1p(.2)-.2/1.2),5)==.00157
print('Narrative arithmetic PASS: 583 per-axis signs, 584, JOINT, QLIKE example')
a.checksums()
print('PASS report and summary 582–584; no R14; 584 forecast verdict independent')
