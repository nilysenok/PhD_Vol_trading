"""S20-A, 98d8df1d3. No redirects, no raw files, no linked documents."""
import csv, datetime as dt, hashlib, html.parser, http.client, json, re, ssl, time
from pathlib import Path
import fitz

months = ['Feb','May','Aug','Nov']
periods = [(year, month) for year in range(2014,2020) for month in months]
URL = 'https://www.msci.com/eqb/gimi/{}/MSCI_{}{}_{}PublicList.pdf'
notices = [('May19','release','8zgn0CWKFwg%3D'), ('Nov19','plan','oJmlGwMoIsM%3D'),
           ('Nov19','release','r9EduRI%2B4uM%3D'),('Nov19','withdrawal_CN','nhh9dmgwGz4%3D')]
def urls():
    for year, month in periods:
        for folder,code in [('stdindex','ST'),('smallcap','SC')]:
            yield month+str(year)[-2:],code,URL.format(folder,month,str(year)[-2:],code)
    for name,kind,key in notices:
        yield name,kind,'https://app2.msci.com/webapp/index_ann/DocGet?format=html&lang=en&pub_key='+key

def clean(s):return ' '.join(s.split())
class Text(html.parser.HTMLParser):
    def __init__(self):super().__init__();self.t=[]
    def handle_data(self,data):self.t.append(data)

def parse(rec, b):
    if rec['kind'] not in ['ST','SC']:
        parser=Text()
        parser.feed(b.decode('utf-8','replace'))
        x=clean(' '.join(parser.t))
        m=re.search(r'(?:May|November|October) \d+, 2019 at \d+:\d+ [AP]M (?:UTC|GMT)',x)
        if not m:rec['status']='unconfirmed_notice';return
        rec.update(status='notice',notice_stamp=m.group(0),
                   posted=('have been posted' in x),withdrawal=('will not add' in x))
        return
    if b'%PDF' not in b[:64]:rec['status']='non_pdf';return
    with fitz.open(stream=b,filetype='pdf') as doc:
        rec.update(pages=len(doc),created=doc.metadata.get('creationDate'),modified=doc.metadata.get('modDate'))
        title=clean(doc[0].get_text())
        family='STANDARD' if rec['kind']=='ST' else 'SMALL CAP'
        m=re.search(r'Geneva,? ([A-Za-z]+ \d+, 20\d\d)',title,re.I)
        if not m or ('MSCI GLOBAL '+family+' INDEXES') not in title.upper():
            rec['status']='cover_check';return
        date=dt.datetime.strptime(m.group(1),'%B %d, %Y')
        if date.strftime('%b%y')!=rec['period']:rec['status']='period_check';return
        c=re.search(r'close of ([a-zA-Z]+ \d+, 20\d\d)',title)
        rec.update(date=str(date.date()),close=c.group(1) if c else '',status='pdf')
        for i,p in enumerate(doc):
            words=p.get_text('words')
            rows={}
            for x0,y0,x1,y1,w,*_ in words:
                rows.setdefault(round((y1+y0)/2),[]).append((x0,w))
            lines=[(y, sorted(x), clean(' '.join(w for _,w in sorted(x)))) for y,x in sorted(rows.items())]
            for j,(y,row,label) in enumerate(lines):
                if re.search(r'\bRUSSIA\b',label,re.I):
                    if 'INDEX' not in label.upper():rec.setdefault('summary',[]).append((i+1,label[:100]));continue
                    section=[]
                    for z,parts,t in lines[j+1:j+21]:
                        if 'MSCI' in t.upper() or t.startswith('Page '):break
                        section.append((z,[(round(a,2),w) for a,w in parts]))
                    rec.setdefault('russia',[]).append((i+1,section))
            if re.search(r'\b(revised|updated|correction|amended|restated)\b',clean(p.get_text()),re.I):
                rec.setdefault('check_revision',[]).append(i+1)

def fetch(r):
    host, leaf = r['url'][8:].split('/',1)
    con=http.client.HTTPSConnection(host,timeout=18,context=ssl.create_default_context())
    try:
        con.request('GET','/'+leaf,headers={'Accept-Encoding':'identity','Connection':'close'})
        resp=con.getresponse()
        r.update(http=resp.status)
        if resp.status!=200:
            r.update(status='http_error',location=resp.getheader('Location',''))
            return resp.status not in (404,410)
        b=resp.read(16000001)
        if len(b)>16000000:r['status']='size_limit';return True
        r.update(size=len(b),sha256=hashlib.sha256(b).hexdigest())
        try:parse(r,b)
        except Exception as e:r.update(status='parser_error',error=repr(e))
        return r['status'] in ['non_pdf','period_check']
    except Exception as e:
        r.update(status='network_error',error=repr(e));return True
    finally:con.close()

def main():
    stop=False
    with Path('scan.jsonl').open('x') as out:
        for a,b,url in urls():
            r={'period':a,'kind':b,'url':url,'status':'not_checked_after_stop'}
            if not stop:
                r['checked_utc']=dt.datetime.now(dt.timezone.utc).isoformat()
                stop=fetch(r)
                print(a,b,r['status'],r.get('error',''),flush=True)
                time.sleep(1)
            print(json.dumps(r),file=out,flush=True)
if __name__=='__main__':main()
