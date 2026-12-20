"""Cross-check both residuals after removing three contributions using archived 842 groups."""
from pathlib import Path
import pandas as pd
import numpy as np
from .review import read

HERE=Path(__file__).resolve().parent
K=['round','block','h','base']


def check():
    u=pd.read_csv(HERE.parent/'deep_842/data_polish2/groups.csv')
    anchors=u[(u.axis=='ticker')&u.rule.isin(['L_J','XP'])]
    pivot=anchors.pivot(index=['branch','block','h','key'],columns='rule',
                        values='dq').reset_index().rename(columns={'key':'ticker'})
    t=read('tasks').merge(pivot,on=['block','branch','h','ticker'],validate='many_to_one')
    assert len(t)==25500
    t['XP']=t.delta+17*(t.L_J-t.XP)
    t['L_J']=t.delta
    stacked=t.melt(id_vars=['round','block','h','ticker'],value_vars=['L_J','XP'],
                   var_name='base',value_name='diff').sort_values(K+['diff','ticker'])
    table=stacked.groupby(K)
    assert (table.ticker.nunique()==17).all()
    stress=pd.read_csv(HERE/'stress.csv').set_index(K).sort_index()
    remaining=stacked[table.cumcount()>=3].groupby(K)['diff'].sum()/17
    assert len(stress)==3000 and stress.index.equals(remaining.index)
    np.testing.assert_allclose(remaining,stress.rest3_names,rtol=0,atol=2e-12)
    np.testing.assert_allclose(table['diff'].mean(),stress.delta,rtol=0,atol=2e-12)
    for year in (2016,2018):
        key=(1123,year,22,'XP')
        print(key,table.get_group(key).ticker.head(3).tolist(),f'{remaining.loc[key]:+.9f}')
    print('PASS 25500 personal entries, 3000 mean and residual checks')


if __name__=='__main__':
    check()
