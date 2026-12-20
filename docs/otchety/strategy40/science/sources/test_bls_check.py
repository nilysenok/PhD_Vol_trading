"""No network or price data. Verify the two pinned, public extracts and corrupt copies."""
import pytest
import bls_check as b


def rows():
    return b.read('bls_calendar.csv',b.CAL), b.read('bls_facts.csv',b.FACTS)


def test_versions():
    c,f=rows()
    r=b.verify(c,f)
    assert r['previous']==83 and r['next_version']=={'different':83}
    assert [r['minimum'],r['maximum']]==[27,36]
    assert len(r['reissues'])==11 and r['affected']==['2020-05-08']
    assert r['moscow']=={'15:30':54,'16:30':30}
    assert r['weekdays']=={'4':82,'3':2}
    assert [(a['day'],a['summary_k'],d['prior_revised_k']) for a,d in zip(f,f[1:])
            if int(a['summary_k'])*int(d['prior_revised_k'])<=0]==[('2017-10-06','-33','18')]


@pytest.mark.parametrize('bad',['announcement_for_next','day','embargo_et','summary_k','prior_level_k',
                                'current_level_k','reissue','changed_payroll','release_id'])
def test_change(bad):
    c,f=rows()
    f[23][bad]='99'
    with pytest.raises(ValueError):
        b.verify(c,f)


def test_missing():
    c,f=rows()
    with pytest.raises(ValueError):
        b.verify(c,f[:-1])
