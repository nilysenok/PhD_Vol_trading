import pytest
import datetime as dt
from fetch import SLOTS,names,retrieve,KNOWN,BASE
from inspect_pdf import cover,inspect_bytes,events,clean,pdf_time,dates


def test_slots():
    assert len(set(SLOTS))==len(SLOTS)==72
    for s in ('2013-12','2020-01','2014-13'):
        with pytest.raises(ValueError):
            names(s)
    assert names('2014-09')==['sep14.pdf','Sep14.pdf','sept14.pdf','Sept14.pdf']


def fake(seq):
    logs=[]
    answers=iter(seq)
    def send(name):
        x=next(answers)
        return x,b'%PDF-synthetic' if x=='200' else None
    d,_,stop=retrieve('2014-09',logs.append,send,lambda t:None)
    return d,stop,logs


def test_missing():
    a,b,c=fake(['404','410','404','410'])
    assert len(c)==4 and a['status']=='missing' and not b
    a,b,c=fake(['404','200'])
    assert len(c)==2 and a['name']=='Sep14.pdf'


def test_retry():
    a,b,c=fake(['network','500'])
    assert len(c)==2 and a['status']=='technical'
    a,b,c=fake(['500','200'])
    assert a['status']=='received'


@pytest.mark.parametrize('status',['401','403','429','certificate','tls_error'])
def test_stop(status):
    a,b,c=fake([status])
    assert len(c)==1 and b and a['status']=='denied'


def test_redirect():
    a,b,c=fake(['301'])
    assert len(c)==1 and a['status']=='technical'


def test_cover():
    text=clean('Short–Term Energy\nOutlook   January 2014')
    assert cover(text,'2014-01')=='confirmed'
    assert cover(text,'2014-02')=='wrong_month'
    assert cover(text+' march 2014','2014-01')=='conflict'
    assert cover('','2014-01')=='no_title'
    assert cover(clean('January 2014'),'2014-01')=='no_title'
    for b in (b'',b'no data',b'%PDF-asd'):
        assert inspect_bytes(b,'2014-01')[0]['status']=='unreadable'


def test_dates():
    w=pdf_time("D:20180109235217-05'00'")
    assert w.utcoffset()==dt.timedelta(hours=-5)
    assert pdf_time('D:20180109235217').tzinfo is None
    assert pdf_time('D:20180109235217Z').tzinfo==dt.timezone.utc
    assert not list(dates('january 32 or february 29, 2019','2019-01'))
    assert not list(dates('december 31','2019-01'))
    assert [d[2:] for d in dates('february 29','2016-02')]==[('2016-02-29','cover')]


def test_note():
    x=events([clean('This statement, originally pub-\nlished January 9, 2018,'),
              clean('was corrected on January 11, 2018.')],'2018-01')
    assert x[0]['event']=='edition_candidate' and len(x[0]['dates'].split('|'))==2
    assert x[-1]['page']==2 and x[-1]['kind']=='correct'


@pytest.mark.parametrize('txt,kind',[
    ('NOAA report released January 3, 2018','other_candidate'),
    ('Preparation completed January 3, 2018. Short-Term Energy Outlook','preparation_candidate'),
    ('The next release will be January 3, 2018.','plan_candidate')])
def test_exclude(txt,kind):
    assert events([clean(txt)],'2018-01')[0]['event']==kind


def test_option_date():
    for text,ok in [('WTI options',True),('natural gas options',False),
                    ('WTI options last year',False),('WTI',False)]:
        hit=events([clean(text+' over the five trading days ending January 2')],'2018-01')[0]
        assert (hit['event']=='window_candidate')==ok
