"""On signed main and delayed executions identify discretionary pauses and actual returns."""
import sys
import numpy as np
from tables6 import load,table

TIMES = dict(main=1,entry=2,exit=1,both=2)


def cycles(x,h,tag):
    a = x[tag+'_reasons']
    fills = x[tag+'_fills']
    held = x[tag+'_held']
    rights = x[tag+'_rights']
    orders = x[tag+'_orders']
    k = x['state']
    baseline = h['rights']
    assert not (rights&~baseline).any() and np.isin(a,[0,1,2,3,4]).all()
    blocked = (baseline&~rights)[::9]
    mask = np.zeros_like(blocked)
    sale = restored = repaid = lost = pending = 0
    for j in range(17):
        codes = np.flatnonzero(a[:,j])
        stops = codes[a[codes,j]==1]
        sold = np.flatnonzero(fills[:,j]<0)
        bought = np.flatnonzero(fills[:,j]>0)
        for start in stops:
            t = start*9
            assert held[t-1,j] and k[t-1,j] and baseline[t,j] and not rights[t,j]
            endings = codes[(codes>start)&np.isin(a[codes,j],[3,4])]
            end = endings[0] if len(endings) else len(a)
            assert not mask[start:end,j].any()
            mask[start:end,j] = True
            times = sold[sold>=t]
            if len(times) and times[0]<end*9:
                sale += 1
            if end==len(a):
                pending += 1
                continue
            if a[end,j]==4:
                lost += 1
                continue
            restored += 1
            assert len(times) and times[0]<end*9 and rights[end*9,j]
            assert k[t:end*9,j].all() and baseline[t:end*9,j].all()
            nxt = bought[bought>=end*9]
            if len(nxt):
                fill = nxt[0]
                u = fill-TIMES[tag]
                origin = [q for q in (u-1,u) if q>=end*9 and orders[q,j]==1
                          and q+TIMES[tag]+int(q%9!=8)==fill]
                assert len(origin)==1
                if k[t:origin[0]+1,j].all() and baseline[t:fill+1,j].all():
                    repaid += 1
    np.testing.assert_array_equal(mask,blocked)
    count = int((a==1).sum())
    assert count==restored+lost+pending and restored==(a==3).sum() and lost==(a==4).sum()
    assert repaid<=restored<=sale<=count
    def pnl(z,field):
        return z[tag+'_'+field]*100/17
    extra = ['—']*5
    if tag=='main':
        d = pnl(x,'G')-pnl(x,'C')-pnl(h,'G')+pnl(h,'C')
        fee = pnl(x,'C')-pnl(h,'C')
        by = mask.any(1)[:,None]&~mask
        rest = ~mask.any(1)
        portions = [d[mask].sum(),d[by].sum(),d[rest].sum()]
        assert abs(sum(portions)-d.sum())<1.e-8
        extra = [round(v,4) for v in [*portions,fee.sum(),d.sum()]]
    return [count,sale,restored,repaid,lost,pending,int(mask.sum()),*extra]


def show(n):
    fields = ['state','rights']+[t+'_'+k for t in TIMES for k in
            ('reasons','fills','held','rights','orders','G','C')]
    z = load(n,fields=fields)
    rows = []
    for key in 'ABCDEFGIJ':
        for t in TIMES if key in 'ABC' else ('main',):
            rows.append([key,t,*cycles(z[key],z['H'],t)])
    print(table(['Имя','Срок','Пауз','Продаж в паузе','Прав вновь','Повторных покупок',
                 'Истекли','Край','Дней на имя','В паузе','Другие имена','Дни без пауз',
                 'Плата сверх H','Итого к H'],rows))
    print()
    print('Пауза от решения снять до дня перед восстановлением или окончанием основания. '
          'Повторная покупка требует реального исполнения в том же H с непрерывным k '
          'по час приказа. Вклад дня продажи включён, день повторной выдачи уже вне '
          'паузы по этому имени. Сравнение к H в п. п. после платы, иные имена на '
          'днях пауз включают последствия прежних решений. Плата отдельно справочно.')


if __name__=='__main__':
    show(int(sys.argv[1]))
