"""Pure strict six-release grammar; future planned dates are not observations."""
from datetime import date
from hashlib import sha256
import re
from .text import visible

MONTHS=('January','February','March','April','May','June','July','August','September','October','November','December')
WEEK=('Monday','Tuesday','Wednesday','Thursday','Friday','Saturday','Sunday')
MONTH='(?:'+'|'.join(MONTHS)+')'
DATE=re.compile(r'('+MONTH+r')\s+(\d{1,2}),\s+(\d{4})')
ROW=re.compile(r'('+MONTH+r')\s+(\d{1,2})\s*-\s*(?:('+MONTH+r')\s+)?(\d{1,2})(?:,\s*(\d{4}))?\s*\(('+ '|'.join(WEEK)+r')\s*-\s*('+ '|'.join(WEEK)+r')\)')


def need(ok,reason):
    if not ok:raise ValueError('STOP_S11_PARSE_'+reason)


def day(match):
    return date(int(match[2]),MONTHS.index(match[0])+1,int(match[1]))


def parse(body,record):
    text=visible(body);year=record['plan_year']
    heading=re.search(r'\bPress Release\b',text)
    need(heading is not None,'PRESS_RELEASE')
    article=text[heading.end():]
    marker=re.search(r'tentative meeting schedule for '+str(year)+r'\s*:',article,re.I)
    need(marker is not None,'ANNUAL_PLAN_BODY_MARKER')
    header,tail=article[:marker.start()],article[marker.end():]
    dates=DATE.findall(header);need(len(dates)==1,'PUBLICATION_DATE_COUNT')
    published=day(dates[0]);last=re.findall(r'Last Update:\s*('+MONTH+r'\s+\d{1,2},\s+\d{4})',tail)
    need(len(last)==1,'LAST_UPDATE_COUNT')
    updated=day(DATE.fullmatch(last[0]).groups())
    need(published.isoformat()==record['stated_publication_date'] and updated.isoformat()==record['last_update'],'REGISTERED_HEADER')
    need(published.year<year and updated.year<year,'PRIOR_PLAN_YEAR')
    instruction=re.findall(r'For (?:immediate release|release at \d{1,2}:\d{2} [ap]\.m\. EDT)',header)
    need(len(instruction)==1,'RELEASE_INSTRUCTION')
    content=tail.split('Last Update:',1)[0];matches=list(ROW.finditer(content))
    need(len(matches)==9,'EXACT_NINE_INTERVALS')
    need(re.search(MONTH+r'\s+\d',ROW.sub('',content)) is None,'UNCONSUMED_PLANNED_DATE')
    intervals=[]
    for number,match in enumerate(matches):
        a,dd,b,ee,yy,w1,w2=match.groups();event_year=int(yy) if yy else year
        start=date(event_year,MONTHS.index(a)+1,int(dd));end=date(event_year,MONTHS.index(b or a)+1,int(ee))
        need((end-start).days==1,'TWO_DAY_INTERVAL')
        need(WEEK[start.weekday()]==w1 and WEEK[end.weekday()]==w2,'WEEKDAY')
        need(start.year==(year if number<8 else year+1),'INTERVAL_YEAR')
        need(number<8 or start.month==1,'FOLLOWING_JANUARY')
        need(not intervals or intervals[-1]['end']<start.isoformat(),'ORDER')
        intervals.append(dict(start=start.isoformat(),end=end.isoformat(),precision='DATE_INTERVAL',
            announced_text=match.group(),future_statement_time=None))
    public_text=article.split('Last Update:',1)[0].split('For media inquiries',1)[0].strip()
    return dict(scope='S11_INITIAL_ANNUAL_PLAN_AS_RECORDED',source_status='PENDING_INDEPENDENT_VALIDATION',
        plan_year=year,url=record['url'],body_sha256=sha256(body).hexdigest(),stated_publication_date=published.isoformat(),
        last_update=updated.isoformat(),publication_instruction=instruction[0],
        publication_precision='DATE_ONLY' if 'immediate' in instruction[0] else 'RELEASE_INSTRUCTION_EDT',
        available_from_kind='CONDITIONAL_PLAN_YEAR_JAN1_09_MOSCOW',
        eligible_from=f'{year}-01-01T09:00:00 Europe/Moscow',eligible_origin_year=year,
        actual_first_delivery=None,historical_bytes_certified=False,latest_actual_schedule=False,
        no_event_claim=False,intervals=intervals,source_text=public_text)
