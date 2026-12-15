"""S52-A. CDX metadata only, without replay or redirections."""
from pathlib import Path
from datetime import date, datetime, timedelta
from hashlib import sha256
from urllib import request, parse
from zoneinfo import ZoneInfo
import csv
import json
import re
import sys

KEYS = ['timestamp','original','mimetype','digest']
HOST = 'www.cmegroup.com'
BASE = 'https://web.archive.org/cdx/search/cdx?'
PATH = {s:'/daily_bulletin/current/Section'+s+'_Interest_Rate_Futures'+
        ('_Continued' if s=='10' else '')+'.pdf' for s in ('09','10')}
LO,HI = '20140101000000','20191231235959'
MSK = ZoneInfo('Europe/Moscow')


def uri(sec):
    return BASE + parse.urlencode([('url',HOST+PATH[sec]),('output','json'),
        ('from',LO),('to',HI),('filter','statuscode:200'),
        ('fl',','.join(KEYS)),('limit',10000)])


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def valid(sec, payload):
    require(isinstance(payload,list) and payload and payload[0]==KEYS,'schema')
    rows=payload[1:]
    require(len(rows)<10000,'cap')
    for row in rows:
        require(isinstance(row,list) and len(row)==4 and
                all(isinstance(s,str) for s in row),'row')
        stamp,url,mime,key=row
        require(bool(re.fullmatch('[0-9]{14}',stamp)) and LO<=stamp<=HI,'time')
        datetime.strptime(stamp,'%Y%m%d%H%M%S')
        require(bool(re.fullmatch(r'https?://www\.cmegroup\.com(:80)?'+
                                  re.escape(PATH[sec]),url)),'path')
    return rows


def morning(day):
    d=date.fromisoformat(day[0:4]+'-'+day[4:6]+'-'+day[6:8])+timedelta(days=2)
    return datetime(d.year,d.month,d.day,9,tzinfo=MSK)


def useful(r):
    return r[2]=='application/pdf' and r[3] not in ('','-')


def derive(raw):
    stats, common, cuts, details=[],[],[],[]
    dates={}
    for s,rows in raw.items():
        first={}
        for r in rows:
            if useful(r):
                first[r[3]]=min(first.get(r[3],r[0]),r[0])
        eligible=[r for r in rows if useful(r)]
        days={r[0][:8] for r in eligible}
        new={t[:8] for t in first.values()}
        dates[s]=(days,new)
        for t in sorted(days):
            details.append([s,t,morning(t).isoformat(),int(t in new)])
        for year in range(2014,2020):
            a=[r for r in rows if r[0][:4]==str(year)]
            b=[r for r in a if useful(r)]
            stats.append([s,year,len(a),len(set(map(tuple,a))),
                len({r[0] for r in a}),len({r[0][:8] for r in a}),
                len({r[0][:6] for r in a}),sum(r[2]!='application/pdf' for r in a),
                sum(r[3] in ('','-') for r in a),len(b),
                len({r[0] for r in b}),len({r[0][:8] for r in b}),
                len({r[0][:6] for r in b}),len({r[3] for r in b}),
                sum(t[:4]==str(year) for t in first.values()),
                sum(t[:4]==str(year) for t in new)])
    for year in range(2014,2020):
        line=[year]
        for j in (0,1):
            a,b=({d for d in dates[s][j] if d[:4]==str(year)} for s in PATH)
            line.extend([len(a&b),len(a|b)])
        common.append(line)
    for end in (2016,2018):
        for y in range(2015,end+1):
            for m in ((1,) if y==end else (1,4,7,10)):
                cut=datetime(y,m,1,tzinfo=MSK)
                line=[end,cut.date().isoformat()]
                for j in (0,1):
                    a,b=({morning(d) for d in dates[s][j] if morning(d)<cut}
                         for s in PATH)
                    line.extend([len(a),len(b),len(a&b)])
                nsep={2016:8,2018:16}[end]
                line.extend([nsep,int(line[-1]>nsep)] if y==end else ['',''])
                cuts.append(line)
    return stats,common,cuts,details


def save(name,header,rows):
    with open(name+'.csv','x') as out:
        w=csv.writer(out,lineterminator='\n')
        w.writerow(header.split())
        w.writerows(rows)


def process(raw):
    stats,common,cuts,details=derive(raw)
    save('stats','section year raw unique_rows times days months nonpdf missing pdf_digest_rows valid_times valid_days valid_months distinct_digest first_digest first_days',stats)
    save('common','year intersection union first_intersection first_union',common)
    save('cuts','branch cut all09 all10 both new09 new10 new_both sep greater',cuts)
    save('days','section utc_date assumed_msk first_digest_day',details)


class Halt(request.HTTPRedirectHandler):
    def redirect_request(self,*args):
        return None


def collect():
    for line in Path('PIN.sha256').read_text().splitlines():
        key,p=line.split()
        require(sha256(Path(p).read_bytes()).hexdigest()==key,'pin')
    urls=Path('urls.txt').read_text().splitlines()
    require(urls==[uri(s) for s in PATH],'urls')
    raw={}
    with open('log.jsonl','x') as f:
        for s in PATH:
            u=uri(s)
            entry={'section':s,'url':u}
            try:
                with request.build_opener(Halt).open(u,timeout=45) as ans:
                    entry['status']=ans.status
                    require(ans.status==200 and ans.geturl()==u,'status or URL')
                    body=ans.read()
                    entry['sha256']=sha256(body).hexdigest()
                    raw[s]=valid(s,json.loads(body))
                    with open('cdx'+s+'.json','xb') as dest:
                        dest.write(body)
            except Exception as exc:
                entry['error']=repr(exc)
                entry['status']=getattr(exc,'code',entry.get('status',None))
                raise
            finally:
                f.write(json.dumps(entry)+'\n')
                f.flush()
    process(raw)


if __name__=='__main__':
    if sys.argv[1:]==['pin']:
        with open('urls.txt','x') as file:
            for s in PATH:
                print(uri(s),file=file)
    elif sys.argv[1:]==['collect']:
        collect()
    else:
        raise ValueError('pin or collect')
