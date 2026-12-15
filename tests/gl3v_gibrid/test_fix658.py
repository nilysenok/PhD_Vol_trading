import pandas as pd
import pytest
from models_v2.gl3v.gibrid.fix658 import compare


@pytest.mark.parametrize('channel','SVA')
def test_competitors(channel):
    titles='B XP T P OR G F'.split()+[s+m for s in 'SVA' for m in 'REKDL']
    df=pd.DataFrame(1.,columns=titles,index=range(3))
    df[channel+'R']=[.6,.6,1.-1.e-11]
    df.loc[1,'G']=.4
    other='S' if channel!='S' else 'V'
    df[other+'R']=.2
    assert compare(df,channel).tolist()==[True,False,False]
    for name in 'B XP T P OR G F'.split()+[channel+m for m in 'EKDL']:
        trial=df.copy()
        trial.loc[0,name]=.5
        assert not compare(trial,channel).any()
