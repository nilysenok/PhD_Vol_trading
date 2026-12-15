"""Conform labels/counters to data dictionary; no new model fit or metric."""
from checks import *
def counters(folder):
    guard()
    factors=read(folder/'codes.csv')
    factors['candidate']=factors.A.ne(factors.U).astype(int)
    factors['kept']=factors.C.ne(factors.U).astype(int)
    factors.to_csv(HERE/'aligned_codes.csv',index=False)
    obs=read(folder/'forecasts.csv')
    labels=read(folder/'labels.csv')
    target=obs.merge(labels,on=KEY+['ticker','date'],validate='one_to_one')
    target=target[target.status=='ok'].merge(factors[KEY+['alpha','N','k']].drop_duplicates(),on=KEY,validate='many_to_one')
    keep=[]
    for rule in CONTRAST:
        model,control=rule.split("/")
        if control=='R':
            change=(target.alpha.gt(0)&target[model].ne(target.A))|(target.alpha.lt(1)&target[model].ne(target.U))
        elif control in ('Bbar','Ibar'):
            change=target[B if control=='Bbar' else I].ne(target[model],axis='index').any(axis=1)
        else:
            change=target[model].ne(target[control])
        sub=target[KEY+['ticker']].assign(changed=change.astype(int)).groupby(KEY+['ticker']).changed.agg(['max','sum']).reset_index()
        sub['rule']=rule
        keep.append(sub)
    changes=pd.concat(keep)
    individual=changes.set_index(KEY+['rule','ticker'])
    grouped=changes.groupby(KEY+['rule'])[['max','sum']].sum()
    ledger=read(folder/'ledger.csv')
    for idx,row in ledger[ledger.kind.isin(['name','contrast'])].iterrows():
        actual=individual.loc[tuple(row[k] for k in KEY+['rule','ticker'])] if row.kind=='name' else grouped.loc[tuple(row[k] for k in KEY+['rule'])]
        assert int(actual['sum'])==row.changed
        ledger.at[idx,'changed']=int(actual['max'])
    ledger.loc[ledger.kind!='contrast','concentration']=np.nan
    ledger.to_csv(HERE/'aligned_ledger.csv',index=False)
    print("Raw changed rows agree, output per-name counts",len(ledger))
if __name__=="__main__":counters(HERE/sys.argv[1])
