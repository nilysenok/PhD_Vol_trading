"""Invented-only reference checks; source, labels and ref artifacts unopened."""
import copy,math
from .reserve_reference import metric,contributions,decision,RULES,REFS,EPS

def check():
    y=[[1.+i/10 for i in range(17)] for _ in range(4)]
    y[0][0]=float('nan');y[1][1]=0.;y[2][2]=-1.
    forecasts={r:[[1.+j/40 for _ in range(17)] for _ in y] for j,r in enumerate(RULES)}
    stats,groups=contributions(y,forecasts)
    assert stats['B']['n']==65 and stats['B']['zeros']==1
    for r in RULES:assert abs(sum(groups[r])-(stats[r]['loss']-stats['B']['loss']))<1e-14
    pooled=sum(sum(row) for row in stats['B']['cells'])/65
    assert abs(pooled-stats['B']['loss'])>1e-6
    bad=copy.deepcopy(forecasts['B']);bad[0][0]=0
    try:metric(y,bad)
    except ValueError:pass
    else:raise AssertionError('masked invalid forecast silently dropped')
    def fixture(n):
        blocks=[f'2015Q{i}' for i in range(1,n+1)]+['outer']
        rows={b:{r:dict(loss=2.,rmse=2.,mae=2.) for r in RULES} for b in blocks}
        for b in blocks:rows[b]['S841']=dict(loss=1.,rmse=2.,mae=2.)
        group={r:[0.]*17 for r in RULES};group['S841']=[-1.]*9+[0.]*8
        support={b:True for b in blocks}
        return blocks,rows,group,support
    b,s,g,a=fixture(4);a[b[0]]=False
    assert decision(b,'outer',s,g,a)==dict(quarters=3,total_quarters=4,outer=1,names=9,passed=1)
    a[b[1]]=False;assert decision(b,'outer',s,g,a)['passed']==0
    b,s,g,a=fixture(12)
    for block in b[:3]:a[block]=False
    assert decision(b,'outer',s,g,a)['passed']==1
    a[b[3]]=False;assert decision(b,'outer',s,g,a)['passed']==0
    b,s,g,a=fixture(4);s['outer']['S841']['loss']=2.-EPS
    assert decision(b,'outer',s,g,a)['outer']==0
    b,s,g,a=fixture(4);g[REFS[0]][0]=-2.
    assert decision(b,'outer',s,g,a)['names']==8
    b,s,g,a=fixture(4);s['outer']['S841']['rmse']=2.+EPS
    assert decision(b,'outer',s,g,a)['passed']==0
    b,s,g,a=fixture(4);g['S841']=[-1.]*17;g[REFS[0]]=[-2.]*8+[0.]*9;g[REFS[1]]=[0.]*9+[-2.]*8
    assert decision(b,'outer',s,g,a)['names']==1 and decision(b,'outer',s,g,a)['passed']==0
    assert all(sum(g['S841'][i]+EPS<g[r][i] for i in range(17))>=9 for r in REFS)
    b,s,g,a=fixture(4);s['outer']['S840']['loss']=.5
    assert decision(b,'outer',s,g,a)['passed']==0 and 'S840' in REFS
    empty=[row[:] for row in y]
    for row in empty:row[16]=float('nan')
    try:metric(empty,forecasts['B'])
    except ValueError:pass
    else:raise AssertionError('uncovered original name silently dropped')
    assert len(RULES)==24 and len(REFS)==22
    return dict(passed=True,rules=len(RULES),competitors=len(REFS),fixed17_macro_metrics=True,unequal_denominators=True,contribution_identity=True,strict_threshold_and_common_nine=True,quarter_3of4_9of12=True,actual_source_label_ref_reads=0)
if __name__=='__main__':print(check())
