"""Literal independent M17 metrics/decision reference; no model/source imports."""
import math
RULES=('B','XP','T0','C_J','L_J','D','R','F835','V837','N838','A838','K838','V838','I839','K839','S839','C840','H840','S840','K840','A841','L841','S841','K841')
REFS=tuple(r for r in RULES if r not in ('B','S841'))
EPS=1e-12

def metric(y,f):
    if len(y)!=len(f) or not y or any(len(row)!=17 for row in (*y,*f)):
        raise ValueError('literal fixed17 shape')
    counts=[0]*17;qsum=[0.]*17;esum=[0.]*17;asum=[0.]*17;cells=[]
    zeros=0
    for a,b in zip(y,f):
        local=[]
        for i,(target,forecast) in enumerate(zip(a,b)):
            if not math.isfinite(forecast) or forecast<=0:raise ValueError('invalid issued forecast')
            zeros+=target==0
            if target>0 and not math.isfinite(target):raise ValueError('invalid positive target')
            if target>0:
                ratio=target/forecast;q=ratio-math.log(ratio)-1
                counts[i]+=1;qsum[i]+=q;esum[i]+=(target-forecast)**2;asum[i]+=abs(target-forecast);local.append(q)
            else:local.append(0.)
        cells.append(local)
    if min(counts)==0:raise ValueError('uncovered original name')
    return dict(loss=sum(q/n for q,n in zip(qsum,counts))/17,
        rmse=sum(math.sqrt(e/n) for e,n in zip(esum,counts))/17,
        mae=sum(a/n for a,n in zip(asum,counts))/17,n=sum(counts),zeros=zeros,
        counts=counts,cells=cells)

def contributions(y,forecasts):
    stats={r:metric(y,forecasts[r]) for r in RULES};base=stats['B']
    return stats,{r:[sum(row[i]-baseline[i] for row,baseline in zip(v['cells'],base['cells']))/(17*v['counts'][i]) for i in range(17)] for r,v in stats.items()}

def decision(blocks,outer,stats,groups,support):
    if set(stats)!=set(blocks) or set(support)!=set(blocks) or outer not in blocks:raise ValueError('exact block geometry')
    wins={}
    for block in blocks:
        row=stats[block]
        if set(row)!=set(RULES):raise ValueError('exact24 rules')
        wins[block]=bool(support[block] and all(row['S841']['loss']+EPS<row[r]['loss'] for r in REFS) and all(row['S841'][field]<=row[r][field] for field in ('rmse','mae') for r in ('XP','L_J')))
    if set(groups)!=set(RULES) or any(len(x)!=17 for x in groups.values()):raise ValueError('original17 breadth')
    names=sum(all(groups['S841'][i]+EPS<groups[r][i] for r in REFS) for i in range(17))
    quarters=[b for b in blocks if b!=outer]
    won=sum(wins[b] for b in quarters)
    return dict(quarters=won,total_quarters=len(quarters),outer=int(wins[outer]),names=names,passed=int(won*4>=len(quarters)*3 and wins[outer] and names>=9))
