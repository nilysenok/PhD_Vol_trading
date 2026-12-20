"""Break down round-trip effects by the actual sequence of weight changes."""
import sys
from ybase import BASE,HERE,archive,np,json,series,digest
from yinspect import table


def read(n,k):
    log = list(map(json.loads,(HERE/f'log{n}.jsonl').read_text().splitlines()))
    path = BASE/str(n)/log[0]['attempt']
    assert log==series.log_entries(path) and log[-1]['event']=='COMPLETE'
    source = path/(k+'.npz')
    assert digest(source)==next(v['output'] for v in log if v.get('name')==k)
    return np.load(source)


def detail(n):
    rows = []
    with archive(134,'K1') as old,read(n,'K1') as z:
        control = old['trades']
        for field in ('main_G','main_P','main_C','main_fills'):
            np.testing.assert_array_equal(z[field],old[field])
    for key in ('ABCHGJF' if n==2 else 'AG'):
        with read(n,key) as z:
            t,w = z['trades'],z['main_weight']
            np.testing.assert_array_equal(t[:,[0,1,2,4]],control[:,[0,1,2,4]])
            cut = np.array([w[int(i):int(b),int(j)].min()<1 for j,i,b,*_ in t])
            partial = np.array([w[int(b)-1,int(j)]<1 for j,i,b,*_ in t])
            delta = t[:,3]-control[:,3]
            rows.append([key,len(t),cut.sum(),partial.sum(),(cut&~partial).sum(),
                         *[round(v,4) for v in (delta[partial].sum(),delta[cut&~partial].sum(),
                             delta[~cut].sum(),np.maximum(delta,0).sum(),np.minimum(delta,0).sum())]])
    print(table(['Книга','Входы','Сокращено','До конца','Возврат','К К1 до конца','К К1 возврат',
                 'К К1 прочие','Все улучшения','Все потери'],rows))


if __name__=='__main__':
    detail(int(sys.argv[1]))
