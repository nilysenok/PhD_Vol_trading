import importlib.util
from pathlib import Path
from datetime import date

spec=importlib.util.spec_from_file_location('s07_independent',Path(__file__).with_name('audit.py'))
a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)


def row(key,report,previous,updated,ruble='1'):
    d=dict.fromkeys(a.META,'')
    d.update(key=key,http='200',sha256='a'*64,report=report,previous=previous,updated=updated,ruble=ruble)
    if ruble=='1':d.update(code='089741',unit='1',open_interest='1',spreads='1')
    k=date.fromisoformat(key);d['source']=f'https://www.cftc.gov/sites/default/files/files/dea/cotarchives/{k.year}/futures/deacmesf{k:%m%d%y}.htm'
    return d


def test_iso_monday_year_crossing():
    assert a.week(date(2018,12,31))==date(2019,1,1)
    assert a.week(date(2018,12,24))==date(2018,12,25)


def test_duplicate_report_does_not_fill_next_week():
    rows=[row('2018-09-18','2018-09-18','2018-09-11','2018-09-21'),row('2018-09-25','2018-09-18','2018-09-11','2018-09-21')]
    derived={r['slot']:r for r in a.derive(rows)}
    assert derived['2018-09-18']['n_documents']==2
    assert derived['2018-09-25']['n_documents']==0


def test_missing_section_not_zero_positions_and_missing_previous_unknown():
    rows=[row('2014-01-07','2014-01-07','2013-12-31','2014-01-10',ruble='0'),row('2014-01-21','2014-01-21','2014-01-14','2014-01-24')]
    derived={r['slot']:r for r in a.derive(rows)}
    assert not derived['2014-01-07']['complete_section']
    assert not derived['2014-01-21']['previous_mismatch']
    assert derived['2014-01-21']['complete_section']


def test_metadata_inversion_and_wrong_previous():
    rows=[row('2017-03-28','2017-03-28','2017-03-21','2017-06-06'),row('2017-04-04','2017-04-04','2017-03-27','2017-04-07')]
    derived={r['slot']:r for r in a.derive(rows)}
    assert derived['2017-04-04']['updated_inversion'] and derived['2017-04-04']['previous_mismatch']


def test_catchup_is_conditional_plan_not_report_timestamp():
    x=a.catchup();assert len(x)==11
    assert x[date(2018,12,25)]==(date(2018,12,24),date(2019,2,1))
    assert x[date(2019,3,5)]==(date(2019,3,5),date(2019,3,8))


def test_metadata_code_leading_zero_and_url_date():
    d=row('2019-12-30','2019-12-24','2019-12-17','2019-12-30')
    a.validate_documents([d],'deacmesf')
    assert d['code']=='089741'


def test_status_is_not_publication_admission():
    r=a.derive([row('2017-03-28','2017-03-28','2017-03-21','2017-06-06')])
    x=next(x for x in r if x['slot']=='2017-03-28')
    assert a.status(x)=='metadata_only' and x['lag']=='70'
    assert a.status(next(x for x in r if x['slot']=='2017-04-04'))=='missing'


def test_timetable_preserves_expected_vs_scenario():
    assert a.timetable(date(2018,12,18))==('last_release',date(2018,12,21))
    assert a.timetable(date(2018,12,25))==('restart_expected',date(2019,2,1))
    assert a.timetable(date(2019,3,5))==('first_regular_scenario',date(2019,3,8))
    assert a.timetable(date(2019,3,12))==('',None)


def test_blank_control_field_is_unknown_not_false():
    short=row('2018-12-24','2018-12-24','2018-12-17','2019-02-01')
    control=short.copy();control.update(previous='2018-12-18',unit='',open_interest='',spreads='')
    x=a.compare_controls([short],[control],'full')[0]
    assert x['differences']=='previous'


def test_conservative_date_without_zone():
    from datetime import datetime,time,timedelta,timezone
    D=date(2018,12,21)
    latest=datetime.combine(D+timedelta(days=1),time.min,tzinfo=timezone(timedelta(hours=-12)))
    safe=datetime.combine(D+timedelta(days=2),time.min,tzinfo=timezone(timedelta(hours=3)))
    assert safe>latest
