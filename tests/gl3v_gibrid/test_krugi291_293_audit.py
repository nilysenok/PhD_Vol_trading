from pathlib import Path
import importlib.util
import numpy as np
import pandas as pd
s=importlib.util.spec_from_file_location('audit291',Path(__file__).resolve().parents[2]/'docs/plany/gibrid/proverka/krugi291_293.py')
a=importlib.util.module_from_spec(s);s.loader.exec_module(a)


def history():
    rows=[]
    for i,date in enumerate(pd.date_range('2020-01-01',periods=7)):
        for j in range(17):rows.append(dict(ticker=str(j),tp=date,rv=np.exp(i/10+j/100),F=1.,state=2 if i%2 else 0))
    return pd.DataFrame(rows)


def test_five_complete_dates_before_known_empty_and_partial():
    p=history();events=pd.DataFrame({'ticker':['0']*3,'known':pd.to_datetime(['2020-01-01','2020-01-03','2020-01-07'])})
    for n in (291,292,293):
        actual=a.amplitude_bank(p,events,n).amplitude.to_numpy();assert actual[0]==0
        for k,last in ((1,2),(2,6)):
            part=p.loc[p.tp.lt(events.known.iloc[k])].copy()
            part=part.loc[part.tp.ge(sorted(part.tp.unique())[-5])] if last>=5 else part
            U=np.log(part.rv).to_numpy().reshape(-1,17);m=U[:,1:].mean(axis=1)
            expected=(U[:,0]-m).mean() if n==291 else m.mean() if n==292 else part.loc[part.ticker.eq('0'),'state'].eq(2).mean()
            np.testing.assert_allclose(actual[k],expected,atol=1e-14)
        changed=p.copy();changed.loc[changed.tp.ge('2020-01-07'),'rv']*=1e6
        np.testing.assert_array_equal(actual,a.amplitude_bank(changed,events,n).amplitude)


def test_incomplete_date_removed_and_window_sums_not_log_counts():
    p=history();p=p.drop(p.loc[p.tp.eq('2020-01-06')&p.ticker.eq('16')].index)
    event=pd.DataFrame({'ticker':['0','0'],'known':pd.to_datetime(['2020-01-07','2020-01-08'])})
    amp=a.amplitude_bank(p,event,293)
    # Full dates before Jan7 are Jan1..5, high fractions 2/5.
    np.testing.assert_allclose(amp.amplitude.iloc[0],.4)
    events=pd.DataFrame({'ticker':['0']*4,'known':pd.to_datetime(['2020-01-10','2020-01-08','2020-01-07','2019-12-20']),'amplitude':[2.,-1.,3.,5.]})
    query=pd.DataFrame({'ticker':['0','0'],'date':pd.to_datetime(['2020-01-10','2020-01-09'])})
    np.testing.assert_array_equal(a.amplitude_features(query,events),[[1.,3.,5.],[-1.+3.,0.,5.]])
