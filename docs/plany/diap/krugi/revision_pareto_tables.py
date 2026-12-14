"""Descriptive projections of two verified publications. No neighbors."""
from revision_joint_verify import check, FLAGS


def report():
    p, hypotheses = check()
    rows, sets = p['rows'], p['sets']
    for frame in ('r','p'):
        for s in ('S5','S6'):
            subset = [v for k,v in sets.items() if k.startswith(f'{frame}/{s}/')]
            print(frame,s,'groups, IDs, points, frontier IDs',len(subset),
                  sum(v[0] for v in subset),sum(v[1] for v in subset),sum(len(v[2]) for v in subset))
            print('mask16',*[sum(v[3][i] for v in subset) for i in range(16)])
            for j in range(4):
                maxima = [v[4][j][0] for v in subset if v[4][j] is not None]
                print('conditional',j,len(maxima),max(maxima,default=None))
            print('conflicts/non-ties',[(sum(v[5][i][1] for v in subset),
                  sum(sum(v[5][i][:2]) for v in subset)) for i in range(6)])
    for frame,number in [('unit',102),('c103',103),('full',128)]:
        for s in ('S5','S6'):
            for mode in ('all','primary','diagnostic'):
                group = f'{frame}/{s}/{mode}/'
                if group+str(number) not in sets:
                    continue
                prev = set()
                for key in sorted(k for k in sets if k.startswith(group)):
                    value = sets[key]
                    now = set(value[2])
                    print(key,*value[:2],len(now),'+',sorted(now-prev),'-',sorted(prev-now))
                    for a in sorted(now-prev):
                        for b in sorted(prev-now):
                            delta = [x-y for x,y in zip(rows[a][0],rows[b][0])]
                            if min(delta)>=0 and max(delta)>0:
                                print('dominance',a,b,delta)
                    prev = now
                print('last',value)
                for k in sorted(prev):
                    print(k,*rows[k][0],rows[k][2],rows[k][3][2],hypotheses['centres'][k])
            if frame=='full':
                ids = [k for k in hypotheses['centres'] if k[5:7]==s and int(k[1:4])>=104
                       and k[1:4]!='109' and rows[k][3][0]['ekspoziciya_pct']>0]
                print('failed',s,len(ids),{f:sum(not rows[k][3][3][f] for k in ids) for f in FLAGS})


if __name__=='__main__':
    report()
