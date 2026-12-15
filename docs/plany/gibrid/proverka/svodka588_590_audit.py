"""Audit the published 588-590 aggregates only, with JOINT from published summaries."""
import csv,sys,gzip,hashlib,subprocess
from scipy.stats import norm as gaussian,t as student
import importlib.util, math,re
from pathlib import Path
from itertools import product
from collections import Counter
spec=importlib.util.spec_from_file_location('previous','proverka/svodka576_578_audit.py')
a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)
a.R=(588,589,590)
csvs,keyed,load,near=a.csvs,a.keyed,a.load,a.near
H,K,P=a.H,a.K,a.P

assert Path.cwd().parents[2].name=='PhD_Vol_trading_gl3v_gibrid'
assert subprocess.check_output(['git','branch','--show-current']).strip()==b'gl3-v-gibrid'
U=csvs('g006/knowledge/EARLY_588_590.csv');actual=keyed(U,'round','branch','block','h','k','field');expected=set()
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
assert actual.keys()==expected and len(U)==486
print('PASS 486 V and 0/27')

import json
folder='g006/knowledge/'
transfer={}
cross={}
def verify(row,n,path,x,z):
    assert row['source']==path and row['round']==str(n)
    assert row['attempts']=='1' and row['openings']=='0'
    assert row['sha256']==a.SHAS[path]
    assert float(row['value'])==float(x)
    near(x,z)
for n in a.R:
    keys=['branch','block','h','k']
    root=f'early_{n}/'
    independent='proverka/'+root.replace('590/','590_checked/')
    path=root+'transfer.csv'
    transfer[n]=t=keyed(csvs(path),*keys)
    w=keyed(csvs(independent+'transfer.csv'),*keys)
    assert len(t)==162 and t.keys()==w.keys()
    reg=keyed(csvs(folder+f'TRANSFER_{n}.csv'),*keys,'field')
    assert len(reg)==1296
    for key in t:
        for field in ('a5','new5','t5','p5','a22','new22','t22','p22'):
            verify(reg[key+(field,)],n,path,t[key][field],w[key][field])
    if n==588:continue
    path=root+('CROSS.csv' if n==589 else 'CONTROLS.csv')
    keys+=['method','anchor']
    cross[n]=x=keyed(csvs(path),*keys)
    z=keyed(csvs(independent+('CROSS.csv' if n==589 else 'controls.csv')),*keys)
    reg=keyed(csvs(folder+f'CROSS_{n}.csv'),*keys)
    assert len(reg)==(648 if n==589 else 1944)
    assert len(x)==len(z)==len(reg)+324
    for key,v in x.items():
        own=z[key[:-1]+('A'+key[-1],)]['loss']
        if key[-2]==dict(zip(K,['I','G','D']))[key[3]]:
            near(v['loss'],own)
            near(own,t[key[:4]]['new'+key[-1]])
            assert key not in reg
        else:verify(reg[key],n,path,v['loss'],own)
print('TRANSFER and CROSS PASS 3888+2592 including sources SHA')
r15='g006/reserve/r15a/out/R15A_EARLY_LEDGER.csv.gz'
a.SHAS[r15]=hashlib.sha256(Path(r15).read_bytes()).hexdigest()
with gzip.open(r15,'rt') as infile: res=list(csv.DictReader(infile))
assert len(keyed(res,'branch','block','h','kind','rule','ticker'))==len(res)
assert sum(int(r['attempts']) for r in res)==234
assert all(r['full_openings']==r['test2019_openings']=='0' for r in res)
assert set(Counter((r['branch'],r['block']) for r in res if r['attempts']=='1').values())=={13}
print('R15A ledger only PASS 18x13 0 openings')
for tag in ('POPYTKI','OTKRYTIYA'):
    rows=[r for r in csvs(tag+'.csv') if int(r['krug'])<=590]
    assert [int(r['nomer']) for r in rows]==list(range(1,len(rows)+1))
    for n in a.R:
        x=[r for r in rows if int(r['krug'])==n];y=csvs(f'krug_{n}/{tag}_k{n}.csv');assert len(x)==len(y)
        for i,(v,w) in enumerate(zip(x,y),1):
            assert int(w['nomer'])==i
            for field in v:
                if field=='m17':near(v[field],w[field])
                elif field!='nomer' and not field.startswith('nakop_'): assert v[field]==w[field],(field,v,w)
    if tag=='POPYTKI':assert len(rows)==24147==24039+108
    else:
        assert len(rows)==6317+6135
        old=[r for r in rows if int(r['krug'])<=587]
        for p,b0,b1 in zip(P,(2090,2029),(6290,6108)):
            def counts(rr):
                v=[r['pravilo'] for r in rr if r['period']==p];return len(set(v)),len(v)
            assert counts(old)==(b0,b1)
            for i in range(len(old)+1,len(rows)+1):assert counts(rows[:i])==tuple(int(rows[i-1][f'nakop_{k}_{p}']) for k in ('pary','chisla'))
            assert counts(rows)==(b0+9,b1+27)


prev=load('SVODKA_585_587.md')
assert all(v in prev for v in ['2090/2039','6290/6171','33444','24039'])
assert 33444+108+486+3888+2592+234+18==40770
assert (2090+9+3,2039+9,6290+27+9,6171+27)==(2102,2048,6326,6198)
print('Counters PASS 24147 2099/2038 6317/6135; total40770 2102/2048 6326/6198')
a.round_check(152,False)
for n in a.R:
    a.round_check(n,Path(f'proverka/SUMMARY_{n}.csv').is_file())
    if Path(f'proverka/VERDIKT_{n}.md').is_file():assert 'PASS' in load(f'proverka/VERDIKT_{n}.md')
    else:print('PROVISIONAL independent full forecast verdict pending',n)
s=load('SVODKA_588_590.md').strip();f=load('OTCHET_krugi_588_590.md');assert s in f
norm=' '.join(s.split())


assert all(len(line)<=60 for block in f.split('```')[1::2] for line in block.splitlines())
for t in ('24147 попыток','2099/2038','6317/6135','486 дополнительных V','3888 оценок переноса','2592 дополнительных','33444','108 основных','234 ранних R15A','18 расчётов','40770','2102/2048','6326/6198','0,001186','0,002282','-0,000075','0,000009','0,00177','0,00157','0,362881, 0,368741 и 0,383797','−0,1356 до 0,4854'):assert t in norm,t
assert 'К концу круга 590 учтено 24147 попыток' in f
assert '2099 и 2038 пар, 6317 и 6135 чисел' in f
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
parts=re.split(r'^### (H(?:588|589|590)_P\d+)\s*$',f,flags=re.M);assert sorted(parts[1::2])==sorted(names)
for name,section in zip(parts[1::2],parts[2::2]):
    matches=[l.split() for l in section.splitlines() if re.match(r'^\s*\d',l)];assert len(matches)==12
    for row,(p,h) in zip(matches,product(P+('extended',),H)):
        x=M[name,p,h];y=G['full' if p=='extended' else p,h];label={'full':'2017–25','T2019':'2019','extended':'03.02'}[p]
        assert row==[label,h,f'{y:.3f}',f'{x:.6f}',f'{x-y:+.6f}','да' if x<=y else 'нет'],(name,row)
    for row,h in zip(matches[9:],H):assert row==[h]+[f'{v:.4g}' for v in a.values(name,h)]

    targets={(p,h) for p,h in G if M[name,p,h]<=G[p,h]}
    assert targets=={('full',h) for h in H if name!='H588_P63' or h!='1'}
    wins=sum(M[name,p,h]<best[p,h] for p,h in G)
    assert wins==(5 if name in ['H588_P22','H588_P5'] else 6)
    levels=[wins==6,all(M[name,'full',h]<=v for h,v in zip(H,(.3,.6,.7))),all(float(D[name,'full',h]['mean_d'])>0 and a.values(name,h)[0]<.01 for h in H),len(targets)==6]
    assert levels[1:]==[True,False,False]
    q=[l.split() for l in parts[0].splitlines() if l.startswith(name+' ') and '/6' in l]
    assert q==[[name,str(wins)+'/6',str(len(targets))+'/6']+['+' if z else '−' for z in levels]]
print('Report 81 loss 135 p-values 9 stages PASS')
for n in a.R:
    for row in csvs(f'krug_{n}/DM_BENCHMARKS.csv'):
        T,hh=int(row['T']),int(row['h'])
        lag=max(hh-1,int(4*(T/100)**(2/9)))
        assert lag==int(row['lag'])
        dm=float(row['mean_d'])*math.sqrt(T/float(row['lrv']))
        hln=dm*math.sqrt((T-hh)*(T-hh+1))/T
        for field,v in dict(dm=dm,dm_hln=hln,p2=2*gaussian.sf(abs(dm)),p1=gaussian.sf(dm),
                            p2_hln=2*student.sf(abs(hln),T-1),p1_hln=student.sf(hln,T-1)).items():
            near(row[field],v)
print('162 DM_BENCHMARKS lag, DM, p1/p2, HLN, Holm PASS from T/mean/LRV')
candidate='H589_P5'
for p,label in zip(P,('full','2019')):
    for h in H:
        x=M[candidate,p,h]; y=G[p,h]
        assert ru(f'{label} {h} {y:.3f} {x:.6f} {x-y:+.6f} '+('да' if x<=y else 'выше')) in lines
for p,label in [('full_bez2022','Без 2022'),('extended','По 03.02.2026')]:
    assert label+' '+' '.join(ru(f'{M[candidate,p,h]:.6f}') for h in H) in lines
for h in H:assert h+' '+' '.join(ru(f'{v:.5f}' if v>=1e-5 else f'{v:.2e}') for v in a.values(candidate,h)[:4]) in lines
bs=keyed(csvs('proverka/SUMMARY_589.csv'),'rule','period','h')
for title,col,fmt in [('HLN','p2_hln','.5f'),('Блоки','p_boot','.4f')]:
    assert title+' '+' '.join(ru(format(float(bs[candidate,'full',h][col]),fmt)) for h in H) in lines
def delta(name,p,h='22'):return M[name,p,h]-M['H152_P22',p,h]
assert round(delta(candidate,'T2019'),6)==-.001186
assert round(delta(candidate,'full_bez2022'),6)==.002282
assert round(delta('H590_P63','full'),6)==.000075
assert round(delta('H590_P63','T2019'),6)==.000009
paper=[r for r in csvs('deep_589/GROUPS.csv') if (r['rule'],r['period'],r['h'],r['axis'])==(candidate,'T2019','22','ticker')]
assert len(keyed(paper,'key'))==17 and sum(float(r['dq'])<0 for r in paper)==5
near(math.fsum(float(r['dq']) for r in paper),delta(candidate,'T2019'))
assert round(.1*(.2-math.log1p(.2)),5)==.00177
assert round(.1*(math.log1p(.2)-.2/1.2),5)==.00157
for p,y in zip(P,['2016','2018']):
    r=transfer[588][p,y,'22','63']
    for j in ('5','22'):
        assert float(r['moment'+j])>0
        near(float(r['new'+j])-float(r['a'+j]),float(r['K'+j])+float(r['H']))
    assert float(r['new22'])>float(r['a22'])
    both=set()
    for k in K:
        key=(p,y,'22',k)
        if all(float(cross[590][key+('WE',j)]['loss'])<float(cross[590][key+('W',j)]['loss']) for j in ('5','22')):
            both.add(k)
    assert both==({'22','63'} if y=='2018' else set())
ex=csvs('proverka/EXCEED_EARLY_590_proj.csv')
assert len(ex)==1 and 'LKOH' in ex[0]['key'] and ex[0]['column']=='g2' and float(ex[0]['delta'])>float(ex[0]['limit'])
assert 'неактивного' in load('proverka/VERDIKT_EARLY_590.md')
assert 'На h22 у P22 и P63 дополнение W остатком в контроле WE' in norm
print('Summary H589_P5, h22 decomposition, early direction and limitations PASS')
replay=keyed(csvs(folder+'REPLAY_590.csv'),'rule','period','h')
assert set(replay)==set(product([f'H590_P{k}' for k in K],['full','full_bez2022'],H))
for key,row in replay.items():
    assert float(row['value'])==M[key]
    assert row['round']=='590-initial' and row['attempts']=='1'
    assert int(row['number_full'])==int(key[1]=='full') and int(row['pair_full'])==int(key[1:] == ('full','1'))
sha={line.split()[1]:line.split()[0] for line in load(folder+'initial590.sha256').splitlines()}
metadata=json.loads(load('krug_590/STORAGE588.json'))['groups']
assert len(sha)==12
for h in H:
    assert sha[f'H590_group_full_h{h}.json']==metadata[f'full_h{h}']
    for k in K:assert re.fullmatch('[a-f0-9]{64}',sha[f'H590_P{k}_full_h{h}.parquet'])
print('REPLAY 18 losses, 3/9 repeated, 12 hashes present, three pinned JSON SHA match. No Parquet access.')
j=keyed(csvs('deep_590/JOINT.csv'),'period','h','k')
assert set(j)==set(product(P,H,K))
deeps={}
for n in a.R:
    deeps.update(keyed(csvs(f'deep_{n}/SUMMARY.csv'),'rule','period','h'))
for (p,h,k),u in j.items():
    names=[f'H{n}_P{k}' for n in a.R]
    group=[deeps[r,p,h] for r in names]
    assert 0<=int(u['all_win'])<=int(u['any_win'])<=int(float(group[0]['n']))
    assert 0<=float(u['oracle'])<=float(u['ceiling'])<=M['H152_P22',p,h]
    for r,v in zip(names,group):
        near(v['dq'],delta(r,p,h))
        near(float(v['harm'])-float(v['gain']),v['dq'])
        assert float(v['gain'])<=float(u['oracle'])+1e-14
    assert float(u['oracle'])<=sum(float(v['gain']) for v in group)+1e-14
    for i,b in [(0,1),(0,2),(1,2)]:
        c=u[f'c{i+1}{b+1}']
        zero=any(float(group[l]['gain'])==float(group[l]['harm'])==0 for l in [i,b])
        assert (not c)==zero and (not c or abs(float(c))<=1)
        if zero:assert int(u['all_win'])==0
    if all(u[c] for c in ('c12','c13','c23')):
        x,y,z=[float(u[c]) for c in ('c12','c13','c23')]
        assert 1+2*x*y*z-x*x-y*y-z*z>=-1e-14
    if p=='T2019' and h=='22':
        ideal=M['H152_P22',p,h]-float(u['oracle'])
        assert round(ideal,6)==dict(zip(K,[.362881,.368741,.383797]))[k] and ideal>.310
        if k=='22':
            corr=[float(u[c]) for c in ('c12','c13','c23')]
            assert (round(min(corr),4),round(max(corr),4))==(-.1356,.4854)
        if k=='63':assert not u['c12'] and not u['c23'] and u['c13']
print('JOINT 18 aggregate invariants and reported bounds/correlations PASS; rowwise checks belong to 590.')
a.checksums()
print('PASS 588-590 summary only')
