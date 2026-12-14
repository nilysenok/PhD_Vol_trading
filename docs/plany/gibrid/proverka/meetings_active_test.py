from pathlib import Path
import importlib.util
from datetime import datetime,timedelta
import pytest
spec=importlib.util.spec_from_file_location('active_independent',Path(__file__).with_name('meetings_active.py'))
a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)


def row(ident,time,ref='R1',plan='2019-06-27',status='plan',ticker='MTSS'):
    return dict(id=str(ident),time=time,known=(datetime.fromisoformat(time).date()+timedelta(days=1)).isoformat(),ticker=ticker,isin='RU0007775219',ref=ref,plan=plan,fact='',status=status,cancel=str(int(status=='cancel')),code='MEET')


def test_mts_cancel_gap_then_new_reference_without_retroactive_union():
    rows=[row(65924,'2019-04-11T12:15:11','407865'),row(66282,'2019-05-28T17:00:21','407865',status='cancel'),row(66286,'2019-05-29T09:05:15','417680')]
    result=a.calendar(rows,'2019-05-28','2019-05-31')
    assert [(r['date'],r['ref']) for r in result]==[('2019-05-28','407865'),('2019-05-30','417680'),('2019-05-31','417680')]


def test_last_publication_of_day_and_no_plan_or_fact_close_old_version():
    old=row(1,'2019-05-01T10:00:00')
    for status in ('fact','other'):
        close=row(2,'2019-05-03T11:00:00',plan='',status=status)
        assert [r['date'] for r in a.calendar([old,close],'2019-05-02','2019-05-05')]==['2019-05-02','2019-05-03']
    p=row(2,'2019-05-03T10:00:00',plan='2019-06-28');q=row(3,'2019-05-03T11:00:00',plan='2019-06-29')
    r=a.calendar([old,p,q],'2019-05-04','2019-05-04');assert len(r)==1 and r[0]['plan']=='2019-06-29' and r[0]['id']=='3'


def test_same_date_different_references_one_latest_representative_and_cancel_one_only():
    rows=[row(1,'2019-05-01T10:00:00','R1'),row(2,'2019-05-02T10:00:00','R2'),row(3,'2019-05-03T10:00:00','R2',status='cancel')]
    r=a.calendar(rows,'2019-05-03','2019-05-04')
    assert [(v['date'],v['ref']) for v in r]==[('2019-05-03','R2'),('2019-05-04','R1')]


def test_meeting_day_included_but_no_future_or_expired_plan():
    rows=[row(1,'2019-06-24T10:00:00')]
    assert [r['date'] for r in a.calendar(rows,'2019-06-24','2019-06-28')]==['2019-06-25','2019-06-26','2019-06-27']


def test_future_version_mutation_cannot_change_past_and_other_codes_are_excluded():
    past=row(1,'2019-05-01T10:00:00');later=row(2,'2019-06-01T10:00:00',status='cancel')
    changed=dict(later,plan='2025-01-01',status='plan',cancel='0');div=dict(past,id='3',code='DVCA')
    assert a.calendar([past,later,div],'2019-05-01','2019-05-31')==a.calendar([past,changed],'2019-05-01','2019-05-31')


def test_conflicting_exact_timestamp_requires_review_not_silent_id_choice():
    rows=[row(1,'2019-05-01T10:00:00'),row(2,'2019-05-01T10:00:00',plan='2019-06-28')]
    with pytest.raises(ValueError):a.calendar(rows)
    identical=[rows[0],dict(rows[0],id='2')];r=a.calendar(identical,'2019-05-02','2019-05-02');assert r[0]['id']=='2'


def test_publication_time_precedes_numeric_id_in_version_order():
    older=row(119999,'2019-05-01T10:00:00')
    newer=row(65000,'2019-05-02T10:00:00',plan='2019-06-29')
    r=a.calendar([older,newer],'2019-05-03','2019-05-03')
    assert len(r)==1 and r[0]['id']=='65000' and r[0]['plan']=='2019-06-29'
