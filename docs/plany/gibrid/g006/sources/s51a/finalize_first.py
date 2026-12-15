from source import available,digest,sources
from geometry import step,years,count
from pathlib import Path
import csv,json,sys
from datetime import date
import parser51

attempts = {}
for path in sys.argv[1:]:
    for day,status,info in map(json.loads,open(path)):
        attempts.setdefault(day,[]).append((status,info))
assert set(attempts)==set(r[0] for r in sources())
with open('first/levels.csv','x') as table, open('first/coverage.csv','x') as cov:
    w=csv.writer(table,lineterminator='\n')
    w.writerow(['release','capture','availability_utc','year','rate8','count'])
    z=csv.writer(cov,lineterminator='\n')
    z.writerow('release capture availability_utc sha256 status unit n0 n1 accepted unresolved residual_rate8 delay_days in_year attempts'.split())
    for day,c,u,sha in sources():
        status,info=attempts[day][-1]
        a=available(c)
        k0,k1=years(day)
        delay=(date.fromisoformat(a[:10])-date.fromisoformat(day)).days
        current=int(a[:4]==day[:4])
        ok=status=='resolved'
        assert sum(st=='resolved' for st,i in attempts[day])<=1
        if ok:
            n0,n1=info['totals']
            g=info['glyphs']
            assert len(g)==n0+n1 and len(g)==len({(x,y) for x,y,_ in g})
            assert max(w for x,y,w in g)-min(w for x,y,w in g)<.05
            rec,rem=count(day,info['centres'],info['gap'],g,
                        lambda y:(info['base']-y)*8/info['scale'])
            assert [[k,q,n] for (k,q),n in sorted(rec.items())]==info['rows']
            assert rem == info['residual']
            for k,q,num in info['rows']:
                assert q%step(day)==0 and num>0
                w.writerow([day,c,a,k,q,num])
        else:
            n0=n1=rem=''
        z.writerow([day,c,a,sha if ok else '',status,step(day),n0,n1,
            n0+n1 if ok else 0,int(not ok),rem,delay,current,len(attempts[day])])
