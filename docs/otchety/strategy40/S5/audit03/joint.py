"""Cross-check the nine aggregate rows from S6 with the registered S5 review."""
import csv
from decimal import Decimal as D
import io
import subprocess
from triple import digest, S5
from verify_triple import readback, verify

CROSS='5a48332904ec2422dc227ef0495c128f6cba130672578f7be701c0af59399456'
JOINT='5bee375a6004d4c47fc118d0964ad209f394af4ecc3ff87297a481bebdbb242a'


def pinned(commit,filename,pin):
    key=commit+':docs/otchety/strategy40/S6/study03/'+filename
    raw=subprocess.check_output(['git','show',key])
    assert digest(raw)==pin
    return raw.decode()


def joint(rows):
    assert 'С5‑03' in pinned('1b3b9a2b7','JOINT.md',JOINT)
    data=pinned('177beeed8','cross.csv',CROSS)
    controls={'S502':('AQ','BU','CW'),'S603':('EARLY','UPPER','BASE'),'S503':('AP','BP','CP')}
    keys=[(episode,name,ctrl) for episode,group in controls.items() for name,ctrl in zip('ABC',group)]
    grid=list(csv.DictReader(io.StringIO(data),strict=True))
    assert [(r['episode'],r['center'],r['control']) for r in grid]==keys
    results=[]
    comparisons=0
    worst=D(0)
    def close(a,b):
        nonlocal comparisons,worst
        error=abs(a-b)
        assert error<=D('2e-12'),(a,b)
        comparisons+=1
        worst=max(error,worst)
    lines=[x[2:-2].split(' | ') for x in (S5/'JOINT03.md').read_text().splitlines() if x.startswith('| ')]
    printed=[x for x in lines if x[0] in ('С5‑02','С6‑03','С5‑03')]
    assert len(printed)==9
    for x,shown in zip(grid,printed):
        r={k:D(v) for k,v in x.items() if k not in ('episode','center','control','R1_enough','R2_enough')}
        for prefix in ('','evening_'):
            close(r[prefix+'gross']+r[prefix+'saved'],r[prefix+'net'])
        enough,positive=True,True
        for p in ('R1','R2'):
            valid=r[p+'_dates']>=20 and r[p+'_tickers']>=5
            assert str(valid)==x[p+'_enough']
            enough &= valid
            positive &= r[p+'_bps']>0
        if x['episode']!='S603':
            root=x['episode'][2:]+'/'
            for prefix,a,b in [('',x['center'],x['control']),('evening_','E_'+x['center'],'E_REF')]:
                a,b=rows[root+a],rows[root+b]
                close(r[prefix+'net'],a['net']-b['net'])
                close(r[prefix+'saved'],b['fee']-a['fee'])
                close(r[prefix+'gross'],a['net']+a['fee']-b['net']-b['fee'])
                if prefix:
                    close(r['evening_x'],a['xs']-b['xs'])
                    close(r['evening_k'],a['k']-b['k'])
        assert shown[:2]==[x['episode'].replace('S','С').replace('0','‑0'),x['center']+' / '+x['control']]
        for col,val in zip(('R1_bps','R2_bps','gross','saved','net','evening_net','evening_x','evening_k'),shown[2:]):
            assert D(val.rstrip('*').replace('−','-').replace(',','.'))==round(r[col],4),(col,val,r[col])
            assert val.endswith('*')==(col.endswith('_bps') and x[col[:2]+'_enough']=='False')
        results.append([enough,enough and positive,*(r[k]>0 for k in (
            'gross','saved','net','evening_gross','evening_net','evening_x','evening_k'))])
    print('checks',comparisons,'max',worst,'counts',*[sum(col) for col in zip(*results)])
    ceilings={}
    for key,p in rows.items():
        if p['family']!='day' or not p['buys']:
            continue
        def fee(x):
            return x*D('1700.85')/p['buys']
        t=fee(p['net']+p['fee'])
        ceilings[key]=t
        if key in ['03/AR','03/B','03/C']:
            u,v=rows['03/E_'+p['name']],rows['03/E_REF']
            z=fee(u['xs']-v['xs']+u['fee']-v['fee'])
            checks=[t,t/2,fee(p['xs']+p['fee'])]+([] if key=='03/AR' else [z])
            rendered=next(r for r in lines if r[0]==key)
            assert all(D(q.replace(',','.'))==round(val,6) for val,q in zip(checks,rendered[1:]))
            print(key,'ceiling',*checks,'shortfall',10-t)
    assert max(ceilings,key=ceilings.get)=='03/AR'
    for name in ('E_REF','E_A','E_B','E_C'):
        p=rows['03/'+name]
        line=next(r for r in lines if r[0]==name)
        coord=('sh','annual','dd','days')
        assert [D(q.replace(',','.').replace('−','-')) for q in line[1:5]]==[p[k] for k in coord]
        assert [D(q.replace(',','.')) for q in line[5].split(' / ')]==[
            round(max(D(0),D(p['gaps'][k])),4) for k in coord]
        print(name,*(p[k] for k in ('sh','annual','dd','days')))
        print('deficit',*(max(D(0),D(p['gaps'][k])) for k in ('sh','annual','dd','days')))


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Assertions required')
    rows,records=readback()
    verify(rows,records)
    joint(rows)
