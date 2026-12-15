"""Audit the published 585-587 report and reproduce registered JOINT from stored levels."""
import csv,sys,gzip,hashlib,subprocess
from scipy.stats import norm as gaussian,t as student
import numpy as np
import pandas as pd
import importlib.util, math,re
from pathlib import Path
from itertools import product
from collections import Counter
spec=importlib.util.spec_from_file_location('previous','proverka/svodka576_578_audit.py')
a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)
a.R=(585,586,587)
csvs,keyed,load,near=a.csvs,a.keyed,a.load,a.near
H,K,P=a.H,a.K,a.P

assert Path.cwd().parents[2].name=='PhD_Vol_trading_gl3v_gibrid'
assert subprocess.check_output(['git','branch','--show-current']).strip()==b'gl3-v-gibrid'
U=csvs('g006/knowledge/EARLY_585_587.csv');actual=keyed(U,'round','branch','block','h','k','field');expected=set()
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
r14='g006/checks/r14/own0/R14_EARLY_LEDGER.csv.gz'
a.SHAS[r14]=hashlib.sha256(Path(r14).read_bytes()).hexdigest()
with gzip.open(r14,'rt') as infile: res=list(csv.DictReader(infile))
assert len(keyed(res,'branch','block','h','kind','rule','ticker'))==1386
assert sum(int(r['attempts']) for r in res)==450
assert all(r['full_openings']==r['test2019_openings']=='0' for r in res)
assert all(float(r['m17'])<0 for r in res if r['kind']=='contrast' and r['block'].isdigit() and r['rule']=='P1/T1')
assert len([r for r in res if r['kind']=='contrast' and r['block'].isdigit() and r['rule']=='P1/T1'])==2
assert 'PASS' in load('g006/checks/r14/VERDIKT.md')
print('R14 independent ledger PASS: 450 attempts, 0 openings, both annual contrasts P1/T1 negative')
for tag in ('POPYTKI','OTKRYTIYA'):
    rows=[r for r in csvs(tag+'.csv') if int(r['krug'])<=587]
    assert [int(r['nomer']) for r in rows]==list(range(1,len(rows)+1))
    for n in a.R:
        x=[r for r in rows if int(r['krug'])==n];y=csvs(f'krug_{n}/{tag}_k{n}.csv');assert len(x)==len(y)
        for i,(v,w) in enumerate(zip(x,y),1):
            assert int(w['nomer'])==i
            for field in v:
                if field=='m17':near(v[field],w[field])
                elif field!='nomer' and not field.startswith('nakop_'): assert v[field]==w[field],(field,v,w)
    if tag=='POPYTKI':assert len(rows)==24039==23931+108
    else:
        assert len(rows)==6290+6108
        old=[r for r in rows if int(r['krug'])<=584]
        for p,b0,b1 in zip(P,(2081,2020),(6263,6081)):
            def counts(rr):
                v=[r['pravilo'] for r in rr if r['period']==p];return len(set(v)),len(v)
            assert counts(old)==(b0,b1)
            for i in range(len(old)+1,len(rows)+1):assert counts(rows[:i])==tuple(int(rows[i-1][f'nakop_{k}_{p}']) for k in ('pary','chisla'))
            assert counts(rows)==(b0+9,b1+27)

prev=load('SVODKA_582_584.md')
assert all(v in prev for v in ['2081/2030','6263/6144','6988','32400','23931'])
assert 32400+108+486+450==33444==24039+7474+163+432+1+3+702+180+450
assert (2081+9,2030+9,6263+27,6144+27,6988+486)==(2090,2039,6290,6171,7474)
print('Counters PASS main24039 2090/2029 6290/6108; early7474; all33444 2090/2039 6290/6171')
a.round_check(152,False)
for n in a.R:
    a.round_check(n,Path(f'proverka/SUMMARY_{n}.csv').is_file())
    if Path(f'proverka/VERDIKT_{n}.md').is_file():assert 'PASS' in load(f'proverka/VERDIKT_{n}.md')
    else:print('PROVISIONAL independent full forecast verdict pending',n)
s=load('SVODKA_585_587.md').strip();f=load('OTCHET_krugi_585_587.md');assert s in f
norm=' '.join(s.split())

if '--final' in sys.argv:
    for n in a.R:assert 'PASS' in load(f'proverka/VERDIKT_{n}.md')
for phrase in ['Индикатор доли совпадений цен с прошлой сессией ниже половины','Положение закрытия у нижней границы','При требованиях к сетке и границам объёма у двух бумаг не хватило истории','Номинальные p не устраняют последствий отбора.','широты сдвига уступило медианному контролю','486 дополнительных V','450 R14','0 из 27 пар','Диагностика со знанием исхода','Согласованы семь примеров']:assert phrase in norm
assert 'Допущенных к прогнозу записей нет' in ' '.join(load('g006/sources/S22_CHECK.md').split())
assert all(len(line)<=60 for block in f.split('```')[1::2] for line in block.splitlines())
for t in (24039,'2090/2029','6290/6108',486,7474,163,432,702,180,450,33444,'2090/2039','6290/6171'):assert str(t) in s,t
assert 'К концу круга 587 учтено 24039 попыток' in f
assert '2090 и 2029 пар, 6290 и 6108 чисел' in f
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
parts=re.split(r'^### (H(?:585|586|587)_P\d+)\s*$',f,flags=re.M);assert sorted(parts[1::2])==sorted(names)
for name,section in zip(parts[1::2],parts[2::2]):
    matches=[l.split() for l in section.splitlines() if re.match(r'^\s*\d',l)];assert len(matches)==12
    for row,(p,h) in zip(matches,product(P+('extended',),H)):
        x=M[name,p,h];y=G['full' if p=='extended' else p,h];label={'full':'2017–25','T2019':'2019','extended':'03.02'}[p]
        assert row==[label,h,f'{y:.3f}',f'{x:.6f}',f'{x-y:+.6f}','да' if x<=y else 'нет'],(name,row)
    for row,h in zip(matches[9:],H):assert row==[h]+[f'{v:.4g}' for v in a.values(name,h)]
    targets={(p,h) for p,h in G if M[name,p,h]<=G[p,h]};assert targets=={('full','5'),('full','22')}
    wins=sum(M[name,p,h]<best[p,h] for p,h in G);assert wins==5 and {(p,h) for p,h in G if not M[name,p,h]<best[p,h]}=={('T2019','22')}
    levels=[wins==6,all(M[name,'full',h]<=v for h,v in zip(H,(.3,.6,.7))),all(float(D[name,'full',h]['mean_d'])>0 and a.values(name,h)[0]<.01 for h in H),len(targets)==6];assert levels==[False,name[1:4] in ['585'],False,False]
    q=[l.split() for l in parts[0].splitlines() if l.startswith(name+' ') and '/6' in l];assert q==[[name,'5/6','2/6','−','+' if levels[1] else '−','−','−']]
print('All report tables PASS: baseline, minima,81 loss rows,135 p values,9 stages')

def external(n):
    rows=csvs(f'proverka/early_{n}/validation.csv')
    return keyed([r for r in rows if r['h']=='22' and r['block'].isdigit()],'block','k')
yr=['2016','2018']
u=external(585)
assert all(float(u[y,'63']['model'])<float(u[y,'63']['diagonal']) for y in yr)
assert float(u['2016','63']['model'])>float(u['2016','63']['unbounded'])
assert all(float(u[y,'22']['model'])>float(u[y,'22']['diagonal']) for y in yr)
u=external(586)
for y in yr:
    r=u[y,'5'];assert float(r['v0'])<float(r['model'])<float(r['diagonal'])
    r=u[y,'22'];assert float(r['diagonal'])<float(r['model'])
assert round(M['H585_P22','T2019','22']-M['H586_P22','T2019','22'],6)==.002411
assert M['H585_P22','full','22']<M['H586_P22','full','22']
u=csvs('proverka/early_587/diagnostics.csv')
for k in K:
    low={r['ticker']:int(r['eligible']) for r in u if r['branch']=='full' and r['h']=='22' and r['k']==k and int(r['eligible'])<22}
    assert low=={'LSRG':6,'PHOR':10},low
dg=[r for r in csvs('deep_587/DELTA_GROUPS.csv') if r['period']=='T2019' and r['h']=='22' and r['rule']=='H587_P22' and r['axis']=='ticker']
assert len(keyed(dg,'key'))==17 and all(r['ref']=='H586_P22' for r in dg)
net=M['H587_P22','T2019','22']-M['H586_P22','T2019','22']
near(sum(float(r['dq']) for r in dg),net)
lsrg=float(next(r for r in dg if r['key']=='LSRG')['dq'])
assert lsrg<net<0
assert [round(M['H587_P63',p,'22']-M['H152_P22',p,'22'],6) for p in P]==[-.007864,.012992]
assert [round(a.values('H587_P22',h)[0],6) for h in H]==[.013847,.139246,.224895]
print('Early direction and attribution PASS; low counts',low,'LSRG',lsrg,'net',net)
for phrase in ['0,002411','0,007864','0,012992','0,013847, 0,139246 и 0,224895','0,7186 до 0,9348','0,363785, 0,363283 и 0,363622','0,00177','0,00157']:assert phrase in norm,phrase
assert round(.1*(.2-math.log1p(.2)),5)==.00177
assert round(.1*(math.log1p(.2)-.2/1.2),5)==.00157

def forecast(n,k,p,h):
    r=f'H{n}_P{k}'
    path=Path('../../../data/regen/gl3v_gibrid')/f'krug_{n}/{r}_{p}_h{h}.parquet'
    a.SHAS[str(path)]=hashlib.sha256(path.read_bytes()).hexdigest()
    years=dict(full=(2017,2025),T2019=(2019,2019),extended=(2017,2026))[p]
    stop=pd.Timestamp('2026-02-03') if p=='extended' else pd.Timestamp(years[1],12,31)
    filters=[('date','>=',pd.Timestamp(years[0],1,1)),('date','<=',stop),('tp','<=',pd.Timestamp('2026-02-03'))]
    d=pd.read_parquet(path,columns=['date','tp','ticker','rv','f_harj',r],filters=filters).set_index(['date','tp','ticker']).sort_index()
    assert d.index.is_unique and d.index.get_level_values('ticker').nunique()==17
    assert (d.rv>0).all() and (d[r]>0).all()
    z=d.rv/d[r];w=1/(17*d.groupby(level='ticker').rv.transform('size'))
    d['loss']=w*(z-np.log(z)-1);near(d.loss.sum(),M[r,p,h])
    for sub in ([p,'full_bez2022'] if p=='full' else [p]):
        b=d if sub==p else d.loc[d.index.get_level_values('date').year!=2022]
        assert (b.f_harj>0).all() and (b.index.get_level_values('date')<b.index.get_level_values('tp')).all()
        w=1/(17*b.groupby(level='ticker').rv.transform('size'))
        x=b.rv/b.f_harj;y=b.rv/b[r]
        near(M[r,sub,h],((y-1-np.log(y))*w).sum())
        daily=(w*(x-y+np.log(y)-np.log(x))).groupby(level='date').sum().to_numpy()
        nday=len(daily); hh=int(h);lag=max(hh-1,int(4*(nday/100)**(2/9)))
        avg=math.fsum(daily)/nday
        u=daily-avg; var=(math.fsum(u*u)+2*math.fsum((1-j/(lag+1))*math.fsum(u[:-j]*u[j:]) for j in range(1,lag+1)))/nday
        dm=avg*math.sqrt(nday/var);hln=dm*math.sqrt(((nday-hh)*(nday-hh+1))/nday**2)
        ref=D[r,sub,h]
        assert nday==int(ref['T']) and lag==int(ref['lag'])
        for col,val in dict(mean_d=avg,lrv=var,dm=dm,p2=2*gaussian.sf(abs(dm)),dm_hln=hln,p2_hln=2*student.sf(abs(hln),nday-1)).items(): near(val,ref[col])
    return d

j=keyed(csvs('deep_587/JOINT.csv'),'period','h','k')
assert set(j)==set(product(P,H,K))
for p,h in product(P,H):
    base=forecast(152,22,p,h)
    for k in K:
        q=j[p,h,k]
        costs=[]
        for n in a.R:
            f1=forecast(n,k,p,h)
            pd.testing.assert_series_equal(base.rv,f1.rv,check_exact=True)
            costs.append(f1.loss)
        changes=pd.concat(costs,axis=1).sub(base.loss,axis=0)
        changes.columns=[0,1,2]
        daily=changes.groupby(level='date').sum()
        corr=daily.corr()
        for col,x,y in [('c12',0,1),('c13',0,2),('c23',1,2)]:near(corr.iloc[x,y],q[col])
        win=(changes<0)
        assert win.any(axis=1).sum()==int(q['any_win'])
        assert win.all(axis=1).sum()==int(q['all_win'])
        near(base.loss[win.any(axis=1)].sum(),q['ceiling'])
        ideal=pd.concat([base.loss,*costs],axis=1).min(axis=1).sum()
        near(base.loss.sum()-ideal,q['oracle'])
        if p=='T2019' and h=='22':
            assert round(ideal,6)=={'5':.363785,'22':.363283,'63':.363622}[k] and ideal>.310
            print('JOINT: T2019 h22',k,ideal)
corr=[float(j['T2019','22','22'][c]) for c in ('c12','c13','c23')]
assert (round(min(corr),4),round(max(corr),4))==(.7186,.9348)
print('JOINT PASS: 18 groups, 126 fields from 60 archived panels; only predeclared sets')
for h in H:
    forecast(152,22,'extended',h)
    for n,k in product(a.R,K):forecast(n,k,'extended',h)
print('120 DM-NW/HLN including same full without 2022 and extended PASS')
a.checksums()
print('PASS report and summary 585–587; forecasts have distinct verdicts.')
