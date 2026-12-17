"""Independent six-document date grammar. No primary parser imports or IO."""
from html.parser import HTMLParser
from datetime import date
import re
MONTHS=('January','February','March','April','May','June','July','August','September','October','November','December')
WEEK=('Monday','Tuesday','Wednesday','Thursday','Friday','Saturday','Sunday')
MONTH='(?:'+'|'.join(MONTHS)+')'
DATE=re.compile(r'('+MONTH+r')\s+(\d{1,2}),\s*(\d{4})')
ROW=re.compile(r'('+MONTH+r')\s+(\d{1,2})\s*-\s*(?:('+MONTH+r')\s+)?(\d{1,2})(?:,\s*(\d{4}))?\s*\(([^()]*)\)')
class Text(HTMLParser):
    def __init__(self):super().__init__(convert_charrefs=True);self.hidden=0;self.parts=[]
    def handle_starttag(self,tag,attrs):
        if tag in ('script','style','noscript'):self.hidden+=1
    def handle_endtag(self,tag):
        if tag in ('script','style','noscript'):self.hidden=max(0,self.hidden-1)
    def handle_data(self,value):
        if not self.hidden:self.parts.append(value)
def calendar_date(parts):return date(int(parts[2]),MONTHS.index(parts[0])+1,int(parts[1]))
def parse(body,record):
    parser=Text();parser.feed(body.decode('utf-8-sig'));parser.close()
    text=re.sub(r'\s+',' ',' '.join(parser.parts).replace('\u2013','-').replace('\u2014','-')).strip()
    article=re.split(r'\bPress Release\b',text,maxsplit=1);assert len(article)==2
    article=article[1];year=record['plan_year'];marker=re.search(r'tentative meeting schedule for\s+'+str(year)+r'\s*:',article,re.I);assert marker
    header=article[:marker.start()];tail=article[marker.end():];pub=DATE.findall(header);assert len(pub)==1
    published=calendar_date(pub[0]);last=re.findall(r'Last Update:\s*('+MONTH+r'\s+\d{1,2},\s*\d{4})',tail);assert len(last)==1
    updated=calendar_date(DATE.fullmatch(last[0]).groups());assert str(published)==record['stated_publication_date'] and str(updated)==record['last_update'] and published.year<year and updated.year<year
    instruction=re.findall(r'For (?:immediate release|release at \d{1,2}:\d{2} [ap]\.m\. EDT)',header);assert len(instruction)==1
    content=tail.split('Last Update:',1)[0];matches=list(ROW.finditer(content));assert len(matches)==9
    assert not re.search(MONTH+r'\s+\d',ROW.sub('',content));rows=[]
    for i,match in enumerate(matches):
        a,day1,b,day2,explicit,weekdays=match.groups();y=int(explicit) if explicit else year
        first=date(y,MONTHS.index(a)+1,int(day1));lastday=date(y,MONTHS.index(b or a)+1,int(day2));week=[v.strip() for v in weekdays.split('-')]
        assert (lastday-first).days==1 and week==[WEEK[first.weekday()],WEEK[lastday.weekday()]] and first.year==(year if i<8 else year+1)
        assert i<8 or first.month==1
        assert not rows or rows[-1]['end']<str(first)
        rows.append(dict(start=str(first),end=str(lastday),precision='DATE_INTERVAL',announced_text=match.group(),future_statement_time=None))
    source_text=article.split('Last Update:',1)[0].split('For media inquiries',1)[0].strip()
    return dict(plan_year=year,stated_publication_date=str(published),last_update=str(updated),publication_instruction=instruction[0],publication_precision='DATE_ONLY' if 'immediate' in instruction[0] else 'RELEASE_INSTRUCTION_EDT',intervals=rows,source_text=source_text)
