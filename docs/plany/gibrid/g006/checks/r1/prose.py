"""Сверка R1_FINDINGS на подтверждённых агрегатах."""
import re
import hashlib
from audit import csv,OUT,g,np,pd

def fmt(x,n=6):
    return f'{x:.{n}f}'.replace('.',',')

def check():
    msg=(OUT.parent/'R1_FINDINGS.md').read_text()
    assert '9 passed' in (OUT.parent/'TEST_R1_BOUNDARIES.txt').read_text()
    for path in re.findall(r'\]\((.*?)\)',msg):
        assert (OUT.parent/path).is_file()
    groups=csv('groups')
    shock=groups.query("axis=='shock'").set_index('key')
    big=shock.drop(index='rest')
    assert big.n.sum()==114 and np.allclose(big.above,1,rtol=0,atol=1.e-12)
    assert big.loc['many','dates']==1
    for row in shock.itertuples():
        assert f'{row.n} {fmt(row.B)} {fmt(row.H)}' in ' '.join(msg.split())
    parts=[shock.loc['rest','B'],*big.H]
    assert ' + '.join(fmt(x,9) for x in parts) in msg
    for x in [sum(parts),sum(parts)-.310]:
        assert fmt(x) in msg
    b,h,j=groups.query("axis=='half'")[['B','H','J']].sum()
    assert all(fmt(x,n) in msg for x,n in [(b,6),(h,8),(j,8),(j-h,8),(b-h,6)])
    assert len(csv('roster'))==1053 and csv('roster').digest.nunique()==983
    assert len(csv('close'))==1851
    r=csv('rank').query("period=='all'").set_index(['subset','matrix','kind'])
    for k in 'FEXD':
        v=r.loc['all',k,'R']
        assert f"{int(v.p)} {fmt(v.participation,2)} {int(v.k90)} {int(r.loc[('all',k,'C'),'k90'])}" in ' '.join(msg.split())
    t=r.loc['unique','X','R']
    assert fmt(t.participation,2) in msg and t.k90==133
    for v in csv('transfer').fraction:
        assert fmt(100*v,2)+'%' in msg
    reg=csv('registry').value.to_numpy()
    assert fmt(reg[0]) in msg and fmt(reg[1]) in msg and reg[2]==-1
    c=groups.query("axis=='cross'").set_index('key').dates
    assert [s for s in range(8) if min(c[f'H{i}_{s}'] for i in [1,2])>=22]==[0,1,2]
    assert c['H1_4']==19 and c['H2_4']==8
    print('PASS R1_FINDINGS',hashlib.sha256(msg.encode()).hexdigest())
    print('fixed-rest lower bound',sum(parts),'gap',sum(parts)-.310)
if __name__=='__main__':
    check()
