import pandas as pd
from models_v2.gl3v.gibrid.krug294_296 import revisions


def test_window_and_future():
    df = pd.DataFrame(dict(known=pd.to_datetime(["2018-01-01","2018-01-02","2018-01-22",
                                                "2018-01-24","2018-01-25","2018-01-26"]),
                           plan=["A","A","A","A","B","B"],isin="X",ref="a",
                           kind=[279,280,280,280,280,280]))
    r = revisions(df)
    assert list(r.kind)==[296,295,296,294,295]
    pd.testing.assert_frame_equal(r.iloc[:3],revisions(df.iloc[:4]))
    df.loc[1,"ref"]="b"
    assert list(revisions(df).kind)==[296,296,294,295]
