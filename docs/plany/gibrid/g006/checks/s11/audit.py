"""S11. Only historical, fixed FOMC announcements. Never follow links."""
from bs4 import BeautifulSoup
import hashlib, calendar, csv, datetime as dt, re, subprocess, sys
from pathlib import Path
CODES=['20120516b','20130405a','20140605b','20150511a','20160628a','20170511b','20180525a']
ARCH='https://www.federalreserve.gov/newsevents/pressreleases/monetary'
M={name:i for i,name in enumerate(calendar.month_name) if name}
months='|'.join(M)
pat=re.compile(rf'({months})\s+(\d+)[-–](?:({months})\s+)?(\d+)(?:,\s*(\d{{4}}))?\s*\((\w+)[-–](\w+)\)')
def sha(b):return hashlib.sha256(b).hexdigest()
def compare(name,rows):
    path=Path(__file__).parent/name
    if path.exists():
        with path.open() as f: saved=list(csv.reader(f))
        wanted=[[str(x) for x in r] for r in rows]
        if name in ('releases.csv','support.csv'):
            for a,b in zip(saved[1:],wanted[1:]):
                k=4 if name=='releases.csv' else 1
                if name=='support.csv' and not a[0].endswith('.htm'):continue
                if a[k]!=b[k]:print('HTML drift',a[0])
                del a[k],b[k]
        assert saved==wanted,name
    else:
        with path.open('x') as f:csv.writer(f,lineterminator='\n').writerows(rows)
s=[['url','date','release','last_update','html_sha256','article_text_sha256','pairs_sha256']]
out=[['announced','conservative_msk_date','first','last','source']]
allplans={}
for code in CODES:
    url=ARCH+code+'.htm'
    page=subprocess.check_output(['curl','-fsS','--max-time','30','--retry','2',url])
    tree=BeautifulSoup(page,'html.parser')
    article=tree.select_one('#article')
    body=' '.join(article.get_text(' ',strip=True).split())
    issued=dt.datetime.strptime(code[:8],'%Y%m%d').date()
    date=dt.datetime.strptime(article.select_one('.article__time').get_text(strip=True),'%B %d, %Y').date()
    assert issued==date and date.year<2020
    release=' '.join(article.select_one('.releaseTime').get_text(strip=True).split()).removesuffix('Share')
    updated=' '.join(tree.select_one('#lastUpdate').get_text(' ',strip=True).split()).split(':')[-1].strip()
    text_sha=sha(body.encode())
    if code==CODES[0]:body=body[body.index('Tentative meeting schedule for 2013:'):]
    periods=[]
    for mon,a,mon2,b,yr,first,last in pat.findall(body):
        y=int(yr) if yr else issued.year+1
        left=dt.date(y,M[mon],int(a));right=dt.date(y,M[mon2 or mon],int(b))
        assert left.strftime('%A')==first and right.strftime('%A')==last and (right-left).days==1
        periods.append((left,right))
        if 2014<=y<=2019:
            allplans.setdefault((left,right),[]).append(date)
            out.append([date,date+dt.timedelta(days=2),left,right,url])
    print(date,release,updated,len(periods),str(periods[-1]) if periods else '-')
    assert len(periods)==9
    s.append([url,date,release,updated,sha(page),text_sha,sha(''.join(f'{a},{b}\n' for a,b in periods).encode())])
assert len(allplans)==48 and len(out)==55
assert all(sum(int(a.year==yr) for a,b in allplans)==8 for yr in range(2014,2020))
assert all(len(ds)==(2 if a.month==1 else 1) for (a,b),ds in allplans.items())
compare('releases.csv',s);compare('announcements.csv',out)
print('PASS 48 distinct future plans. January announced twice for every year.')
