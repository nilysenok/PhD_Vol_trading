"""Price of the deferred half against selling all at the first reduction."""
import numpy as np
from s3audit import BASE,a,table
import json


def effects():
    folder = BASE/'114/01'
    journal = [json.loads(v) for v in (folder/'journal.jsonl').read_text().splitlines()]
    pins = {v['name']:v['output'] for v in journal if v['event']=='PAIR_AGREES'}
    def read(key):
        path = folder/(key+'.npz')
        a.require(a.digest(path)==pins[key],key)
        with np.load(path) as x:
            return {k:x[k] for k in x.files if k in ('trades','main_price','main_cash','main_weight')}
    def lookup(book):
        return {(j,t):value for j,t,_,value,_ in book['trades']}
    rows = []
    for key in 'ABC':
        book = read(key)
        ref = read('H' if key=='B' else 'K1')
        base,actual = lookup(ref),lookup(book)
        total = []
        open_count = 0
        w = book['main_weight']
        for j in range(w.shape[1]):
            sell = np.flatnonzero(np.diff(w[:,j],prepend=0)<0)
            for x,i in enumerate(sell):
                if w[i,j]!=.5:
                    continue
                if x+1==len(sell):
                    open_count += 1
                    continue
                end = sell[x+1]
                a.require(w[end,j]==0 and (w[i:end,j]==.5).all(),'partial')
                values = book['main_price'][i:end+1,j]
                payouts = book['main_cash'][i:end+1,j]
                keep = np.isfinite(values)
                gain = np.log(values[-1]/values[0])+np.log1p(payouts[keep][1:]/values[keep][1:]).sum()
                total.append(gain*100/6)
        skipped = base.keys()-actual.keys()
        added = actual.keys()-base.keys()
        rows.append([key,len(total),open_count,round(sum(total),4),len(skipped),
                     round(sum(base[k] for k in skipped),3),len(added),round(sum(actual[k] for k in added),3)])
    return table(['Идея','Переносы','Остатки','Вклад второй доли','Нет входа','Пропущено','Новые','Вклад новых'],rows)


if __name__=='__main__':
    print(effects())
