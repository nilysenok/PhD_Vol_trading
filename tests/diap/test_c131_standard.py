from pathlib import Path
import sys
import pandas as pd
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'docs/plany/diap/krugi'))
from c131_stage import standard_facts, STANDARD_FACTS


def test_standard_alignment():
    x = pd.DataFrame(dict(ticker=['B','A','A'],bar=[0,0,1],vremya=[3,1,3],position=[0,1,0]))
    src = {t:f.assign(**{k:f.vremya for k in STANDARD_FACTS}) for t,f in x.groupby('ticker')}
    y = standard_facts(x,dict(bary=src))
    assert y.P.tolist()==[3,1,3] and y[x.columns].equals(x)
    assert standard_facts(y,dict(bary=src)).equals(y)
    for bad in (y.assign(P=0), y.iloc[[0,2,1]], y.assign(vremya=4), y.iloc[:1],y.drop(columns='atr')):
        with pytest.raises(ValueError):
            standard_facts(bad,dict(bary=src))
