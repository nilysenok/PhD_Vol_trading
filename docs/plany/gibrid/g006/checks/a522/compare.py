from audit import OUT,pd,np

REFERENCE=OUT.parents[1]/'parts/a522'


def frame(p):
    data=pd.read_csv(p).set_index(['end','ticker'],verify_integrity=True).sort_index()
    assert len(data)==85
    return data


def compare():
    mine=frame(OUT/'counts.csv')
    other=frame(REFERENCE/'summary.csv')
    assert set(mine.columns)==set(other.columns)
    c=other.drop(columns='max_abs')
    pd.testing.assert_frame_equal(c,mine[c.columns],check_exact=True)
    np.testing.assert_allclose(mine.max_abs,other.max_abs,rtol=1e-10,atol=1e-14)
    print('PASS 85 rows, 13 counters and max_abs; largest absolute delta',abs(mine.max_abs-other.max_abs).max())
    logs=frame(OUT/'inputs.csv').rename(columns={'bar_sha256':'sha256','panel_sha256':'rv_sha'})
    source=frame(REFERENCE/'sources.csv')
    pd.testing.assert_frame_equal(logs[source.columns],source,check_exact=True)
    assert pd.read_csv(OUT/'dates.csv').empty
    assert pd.read_csv(REFERENCE/'issues.csv').empty
    print('PASS 85 independent bar and panel SHA checks, lengths and empty issue registers')


if __name__=='__main__':compare()
