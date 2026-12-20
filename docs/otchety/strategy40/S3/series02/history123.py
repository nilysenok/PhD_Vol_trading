"""Measure the effective sample for actual repeat encounters."""
import sys
import json
from unittest.mock import patch
import numpy as np
import s3power
from s3power import audit,a,BASE,HALVES,table


def assess(n,attempt):
    verdict,files = s3power.assess(n,attempt)
    folder = BASE/str(n)/attempt
    a.require(n==123,'round')
    dates = a.read_dates()
    pub = json.loads(files[f'out{n}.json'])
    with np.load(folder/'F.npz') as z:
        past = z['previous']
        trigger = z['applied']
        baseline = z['gross']-z['fee']
        p0 = z['main_P'][-len(dates):]
    rows = []
    for pos,key in enumerate('ABC'):
        with np.load(folder/(key+'.npz')) as z:
            events = z['cycles']
            t,i,j = (events[:,k].astype(int) for k in range(3))
            seen = past[t//9,i,j,pos]
            applied = trigger[t//9,i,j,pos]
            a.require((~applied|seen).all(),'application')
            closed = (events[:,4]>=0)&(events[:,7]==0)
            valid = seen & closed
            data = z['gross']-z['fee']
            p = z['main_P'][-len(dates):]
            ok = not pub['candidates'][key]['insufficient']
            cover,delta,equal = [],[],[]
            for half in HALVES:
                m = a.rubrics(dates)[half]
                active = valid & m[t//9-144]
                months = np.unique(dates[t[active]//9-144].astype('datetime64[M]'))
                count = len(np.unique(j[active]))
                cover.append(f'{len(months)}/{count}/{active.sum()}')
                ok &= len(months)>=12 and count>=3
                delta.append(100*(data[m]-baseline[m]).sum())
                cap,ref = p[m].sum(),p0[m].sum()
                equal.append(100*min(cap,ref)*(data[m].sum()/cap-baseline[m].sum()/ref))
            rows.append([key,'REJECT' if ok else 'INSUFFICIENT',int(seen.sum()),int(applied.sum()),
                         *cover,*[' / '.join(f'{v:+.3f}' for v in group) for group in (delta,equal)]])
    decision = 'REJECT' if any(r[1]=='REJECT' for r in rows) else 'INSUFFICIENT'
    for name in (f'VERIFY{n}.md',f'REPORT{n}.md'):
        files[name] = files[name].replace('· '+verdict,'· '+decision,1).replace('s3power.py','history123.py')
        files[name] = files[name].replace('Идея | Итог | Пар','Идея | Общие циклы | Пар')
        files[name] += '\n'+table(['Идея','Итог','Основание','Применимо','Ранние','Поздние','К F','К F поровну'],rows)+'\n'
        files[name] += ('\nДля A основание — назначенная пара без условия повтора. Для B и C учтены '
                        'предшествующие встречи и случаи применения дополнительного условия. В колонках частей '
                        'месяцы, новые бумаги и закрытые циклы с требуемой историей. Последняя таблица '
                        'уточняет итог по порогу повторных встреч.\n')
    return decision,files


if __name__=='__main__':
    with patch.object(audit,'assess',assess):
        audit.main(int(sys.argv[1]),sys.argv[2])
