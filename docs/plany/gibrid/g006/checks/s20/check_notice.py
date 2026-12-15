from inventory import get,links,time,json,re,datetime,timezone,Path,sha256
from zoneinfo import ZoneInfo
from html import unescape

def visible(b):
    h=b.decode('utf-8','replace')
    h=re.sub(r'(?is)<(script|style|head)\b[^>]*>.*?</\1>','',h)
    return ' '.join(unescape(re.sub(r'(?s)<[^>]+>',' ',h)).split())

def stamp(t):
    x=re.findall(r'(?i)\b[A-Z]+ \d{1,2}, 2019 (?:at )?\d{1,2}:\d{2} (?:[AP]M )?(?:UTC|GMT)\b',t)
    dates=set()
    for part in x:
        ampm=re.search(' [AP]M ',part.upper())
        fmt='%B %d, %Y '+('%I:%M %p' if ampm else '%H:%M')
        dates.add(datetime.strptime(part[:-4].replace(' at ',' '),fmt).replace(tzinfo=timezone.utc))
    if len(dates)!=1:return {'check':'manual','timestamps':x,'first':t[:130]}
    dt=next(iter(dates))
    return dict(check='ok',timestamps=x,utc=dt.isoformat(),msk=dt.astimezone(ZoneInfo('Europe/Moscow')).isoformat())
def flags(t):
    t=t.lower()
    return dict(plan='will post' in t,posted='have been posted' in t,artgo='artgo' in t,
                contrary='contrary to what was announced' in t,withdrawal='will not' in t or 'cancel' in t)
def main():
    a=Path('ADD_TIME.md').read_bytes()
    assert sha256(a).hexdigest()=='c5b1a11164f845504413262c3b539e29e5a10ea073b2b5c4703fb5faeba3cc77'
    expected=re.findall(r'(?m)^    ([a-f0-9]{64})$',a.decode())
    ids=[k for k in links if 'msg' in k]
    assert len(ids)==len(expected)==4
    with open('review_time.jsonl','x') as out:
        for i,k in enumerate(ids):
            if i:time.sleep(1.0)
            r,b=get(k)
            out.write(json.dumps(r)+'\n');out.flush()
            assert r['status']==200 and r['url']==r['url2'] and r['sha']==expected[i]
            text=visible(b)
            record=dict(id=k,**stamp(text),**flags(text))
            print(record)
            out.write(json.dumps(record)+'\n');out.flush()

if __name__=='__main__':main()
