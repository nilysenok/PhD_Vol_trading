"""Independent fictitious annual-plan grammar and source-role tests."""
from datetime import date
from zoneinfo import ZoneInfo
from docs.plany.gibrid.source_s11_initial_plan import parser as P,guard as G
MONTHS=('January','February','March','April','May','June','July','August','September','October','November','December')
WEEK=('Monday','Tuesday','Wednesday','Thursday','Friday','Saturday','Sunday')

def invented(record,timed=False):
    year=record['plan_year'];pub=date.fromisoformat(record['stated_publication_date']);stamp=f'{MONTHS[pub.month-1]} {pub.day}, {pub.year}'
    starts=[date(year,m,d) for m,d in [(1,31),(3,12),(4,20),(6,15),(7,20),(9,18),(11,6),(12,15)]]+[date(year+1,1,25)]
    rows=[]
    for i,a in enumerate(starts):
        from datetime import timedelta
        b=a+timedelta(days=1);end=(MONTHS[b.month-1]+' ' if a.month!=b.month else '')+str(b.day);suffix=', '+str(a.year) if i==8 else ''
        rows.append(f'{MONTHS[a.month-1]} {a.day}-{end}{suffix} ({WEEK[a.weekday()]}-{WEEK[b.weekday()]})')
    instruction='For release at 2:00 p.m. EDT' if timed else 'For immediate release'
    body=('<html><script>January 1, 2099 hidden</script><h1>Press Release</h1><p>'+stamp+'</p><p>'+instruction+'</p><p>Its tentative meeting schedule for '+str(year)+':</p>'+''.join('<p>'+row+'</p>' for row in rows)+'<p>Quarterly conferences as announced, not later practice.</p><p>Last Update: '+stamp+'</p></html>').encode()
    return body,starts

def check():
    records=G.universe()['documents'];negative=0
    for number,r in enumerate(records):
        body,starts=invented(r,number%2==1);parsed=P.parse(body,r)
        assert len(parsed['intervals'])==9 and parsed['intervals'][0]['end']==f"{r['plan_year']}-02-01" and parsed['intervals'][-1]['start']==str(starts[-1])
        assert parsed['eligible_origin_year']==r['plan_year'] and parsed['eligible_from']==f"{r['plan_year']}-01-01T09:00:00 Europe/Moscow"
        assert parsed['actual_first_delivery'] is None and not parsed['historical_bytes_certified'] and not parsed['latest_actual_schedule'] and not parsed['no_event_claim']
        assert all(v['future_statement_time'] is None and v['precision']=='DATE_INTERVAL' for v in parsed['intervals'])
        assert '2099' not in parsed['source_text'] and 'Quarterly conferences as announced' in parsed['source_text']
        assert parsed['publication_precision']==('RELEASE_INSTRUCTION_EDT' if number%2 else 'DATE_ONLY')
        for broken in [body.replace(b'Last Update:',b'Last Changed:'),body.replace(b'January 31-February 1',b'January 31-February 2'),body.replace(b'tentative meeting schedule',b'final measured calendar'),body.replace(b'</html>',b'<p>October 6 another planned date</p></html>').replace(b'<p>Last Update:',b'<p>October 6 extra</p><p>Last Update:'),body+body]:
            try:P.parse(broken,r)
            except ValueError:negative+=1
            else:raise AssertionError('unsupported date/grammar admitted')
    from datetime import datetime
    assert datetime(2014,1,1,9,tzinfo=ZoneInfo('Europe/Moscow')).utcoffset()!=datetime(2015,1,1,9,tzinfo=ZoneInfo('Europe/Moscow')).utcoffset()
    return dict(passed=True,invented_documents=6,intervals=54,negative_grammars=negative,crossmonth_and_nextJanuary=True,unknown_hour_and_conditional_clock=True,no_firstprint_latest_or_noevent_claim=True,actual_HTTP=0)
if __name__=='__main__':print(check())
