"""Registered D0 tables: exact counters, 1e-10 absolute and relative fixed numbers."""
import audit as a
import pandas as pd
import numpy as np
from scipy import stats


def close(x,y,label):
    np.testing.assert_allclose(np.asarray(x,float),np.asarray(y,float),rtol=1e-10,atol=1e-10,err_msg=label)


def main(rounds=None):
    suffix='' if rounds is None else '_'+str(rounds[0])
    own=pd.read_csv(a.OUT/f'SUMMARY{suffix}.csv').set_index(['rule','h','period'])
    lags=pd.read_csv(a.OUT/f'LAGS{suffix}.csv').set_index(['rule','h','period','j'])
    contributions=pd.read_csv(a.OUT/f'CONTRIBUTIONS{suffix}.csv').rename(columns={'kind':'axis','d':'delta'}).set_index(['rule','h','period','axis','key'])
    checks=0
    mapping={'T':'T','lag':'lag','mean_d':'mean_d','lrv':'lrv','dm':'dm','p2':'p2','dm_hln':'dm_hln','p2_hln':'p2_hln',
        'exceed':'bootstrap_count','p_boot':'p_boot','total':'sum_d','positive_days':'positive_fraction',
        'positive_years':'positive_years','positive_tickers':'positive_papers','max_share':'max_abs_share','net_of_best':'sum_without_largest_positive'}
    exact=('T','lag','exceed','positive_years','positive_tickers')
    for n in ((152,510) if rounds is None else rounds):
        root=a.DOC/f'g006/significance/r{n}'
        s=pd.read_csv(root/'summary.csv').set_index(['rule','h','period']).sort_index()
        q=own.loc[s.index]
        for col,independent in mapping.items():
            if col in exact:np.testing.assert_array_equal(s[col],q[independent],err_msg=col)
            else:close(s[col],q[independent],col)
            checks+=len(s)
        close(s.p1,stats.norm.sf(q.dm),'p1');close(s.p1_hln,stats.t.sf(q.dm_hln,q['T']-1),'p1_hln')
        close(s.lag_premium,q.lrv-q.gamma0,'lag_premium')
        bench=pd.read_csv(a.DOC/f'krug_{n}/DM_BENCHMARKS.csv')
        bench=bench.loc[bench.benchmark.eq('harj')].set_index(['pravilo','h','period'])
        for k,r in s.iterrows():
            assert k in bench.index,k
            close([r.holm3,r.holm9],bench.loc[k,['p2_holm3_harj','p2_holm9']],'confirmed Holm3/9')
        l=pd.read_csv(root/'lags.csv').set_index(['rule','h','period','j']).sort_index()
        assert l.index.equals(lags.loc[lags.index.get_level_values('rule').str.startswith(f'H{n}_')].sort_index().index)
        close(l.gamma,lags.loc[l.index].gamma,'gamma');close(l.term,lags.loc[l.index].contribution,'lag term')
        c=pd.read_csv(root/'contributions.csv',dtype={'key':str}).set_index(['rule','h','period','axis','key']).sort_index()
        assert c.index.is_unique and c.index.equals(contributions.loc[contributions.index.get_level_values('rule').str.startswith(f'H{n}_')].sort_index().index)
        close(c.delta,contributions.loc[c.index].delta,'date/year/paper contribution')
        reg=pd.read_csv(root/'registry.csv').set_index(['rule','h','period']).sort_index()
        assert reg.index.equals(s.index) and reg.card.eq('D0').all() and reg.new_qlike.eq(0).all()
        print('PASS',n,len(s),'summary',len(l),'lags',len(c),'contributions',len(reg),'registry',flush=True)
    print('PASS all D0 bootstrap counts exactly; fixed-number tolerances 1e-10; direct independent sampling')


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--round',type=int,choices=(511,512,513,516));args=parser.parse_args()
    main(None if args.round is None else (args.round,))
