from pathlib import Path
import importlib.util
import numpy as np
import pandas as pd
spec=importlib.util.spec_from_file_location('review',Path(__file__).resolve().parents[2]/'docs/plany/gibrid/proverka/review_audit.py')
a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)


def sample():
    data=[]
    for day,large in enumerate((1,3,7)):
        for ticker in range(17):
            data.append((str(ticker),pd.Timestamp('2019-01-01')+pd.Timedelta(days=day),5. if ticker<large else .7,1.,float(ticker==0)))
    return pd.DataFrame(data,columns=['ticker','tp','rv','f','D'])


def test_exact_decompositions_and_event_classes():
    summary,papers=a.calculations(sample(),'f')
    assert summary['single_n']==1 and summary['few_n']==3 and summary['many_n']==7
    assert summary['rest_n']==40
    np.testing.assert_allclose(summary['level']+summary['between_tp']+summary['within_tp'],summary['qlike'])
    np.testing.assert_allclose(summary['level']+summary['between_ticker']+summary['within_ticker'],summary['qlike'])
    for key in ('single','few','many','rest'):np.testing.assert_allclose(papers[key].sum(),summary[key])


def test_unequal_paper_counts_and_dividend_loss_share():
    frame=sample().drop(index=0).reset_index(drop=True)
    summary,_=a.calculations(frame,'f')
    ratio=frame.rv/frame.f;loss=ratio-1-np.log(ratio)
    weights=1/(17*frame.groupby('ticker').ticker.transform('size'))
    np.testing.assert_allclose(summary['qlike'],np.dot(weights,loss))
    np.testing.assert_allclose(summary['div_share'],np.dot(weights,loss*frame.D.gt(0))/summary['qlike'])
