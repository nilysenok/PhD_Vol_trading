import hashlib
import pytest
from models_v2.gl3v.gibrid.meetings_read import extract
from models_v2.gl3v.gibrid.meetings_index import records


def msg(code='MEET',when='план.',status=''):
    body = f"""<html><head><meta charset="utf-8"></head>
    <div class="post-date">31 декабря 2019</div>
    <div class="detail-news">{status}<table>
    <tr><td>Код типа корпоративного действия</td><td>{code}</td></tr>
    <tr><td>Референс корпоративного действия</td><td>13</td></tr>
    <tr><td>Дата КД ({when})</td><td>12 января 2020 г.</td></tr>
    <tr><td>Связанные действия</td><td>MEET</td></tr>
    <tr><td>x</td><td>x</td><td>x</td><td>x</td><td>акции обыкновенные</td>
    <td>TECS/04</td><td>RU000A0JPNM1</td></tr>
    </table></div></html>""".encode()
    return extract(body,dict(sha256=hashlib.sha256(body).hexdigest(),dt='2019-12-31T12:00:00',id=1))


def test_distinguish():
    assert msg()['known']=='2020-01-01'
    assert msg()['plan']=='2020-01-12'
    assert msg('XMET','факт.')['status']=='fact'
    assert msg('DVCA')['status']=='other'
    assert msg(status='CS391 отмена')['status']=='cancel'


def test_year_guard():
    with pytest.raises(ValueError):
        records(2026)


def test_mts_reissue():
    import pandas as pd
    from models_v2.gl3v.gibrid.meetings_read import ROOT
    from models_v2.gl3v.gibrid.meetings_state import active
    e = pd.read_csv(ROOT/'READ_2019.csv')
    e = e[e.ticker=='MTSS']
    days = pd.date_range('2019-05-28','2019-05-30')
    a = active(e,days)
    assert a.ref.tolist()==[407865,417680]
    assert a.date.tolist()==[days[0],days[-1]]
    assert a.plan.eq('2019-06-27').all()
    b = active(e[e.known<'2019-05-30'],days[:2])
    pd.testing.assert_frame_equal(a.iloc[:1],b)


def test_mtss_combined_column():
    import json
    from models_v2.gl3v.gibrid.meetings_index import ROOT,file
    meta = next(r for r in json.loads((ROOT/'manifest_2015.json').read_text()) if int(r['id'])==100948)
    body = file(2015,meta['id']).read_bytes()
    r = extract(body,meta)
    assert (r['ticker'],r['status'],r['plan'])==('MTSS','plan','2015-08-25')
    body = body.replace(b'RU0007775219',b'RU0007775219 / CODE/DR')
    assert extract(body,dict(meta,sha256=hashlib.sha256(body).hexdigest()))['status']=='security'


def test_sber_and_vtbr_changes():
    import pandas as pd
    from models_v2.gl3v.gibrid.meetings_read import ROOT
    from models_v2.gl3v.gibrid.meetings_state import active
    e = pd.read_csv(ROOT/'READ_2020.csv',dtype={'ref':str})
    e = e[e.ref.isin(['482266','486005'])]
    days = pd.to_datetime(['2020-04-02','2020-04-03','2020-05-20','2020-05-21'])
    a = active(e,days).sort_values('date')
    assert a.plan.dt.strftime('%m-%d').tolist()==['04-24','06-26','06-26','09-25']
    for day in days:
        z = active(e[pd.to_datetime(e.known)<=day],[day])
        assert z.plan.tolist()==a.loc[a.date==day,'plan'].tolist()
    e = pd.read_csv(ROOT/'READ_2021.csv',dtype={'ref':str})
    a = active(e[e.ref=='588372'],pd.to_datetime(['2021-05-05','2021-05-06']))
    assert a.date.tolist()==[pd.Timestamp('2021-05-05')]


def test_late_quorum():
    import pandas as pd
    from models_v2.gl3v.gibrid.meetings_read import ROOT
    from models_v2.gl3v.gibrid.meetings_state import active
    e = pd.read_csv(ROOT/'READ_2022.csv',dtype={'ref':str})
    for ref in ('687306','696173','753962','701569','747770'):
        u = e[e.ref==ref]
        event = u[u.status=='cancel'].iloc[0]
        day = pd.Timestamp(event.plan)
        actual = active(u,[day])
        prior = active(u[pd.to_datetime(u.known)<=day],[day])
        pd.testing.assert_frame_equal(actual,prior)
        assert len(actual)==int(day<pd.Timestamp(event.known))
