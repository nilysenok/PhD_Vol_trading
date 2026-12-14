from audit import s,sha,ARCH,subprocess,BeautifulSoup,compare
from pathlib import Path
from pypdf import PdfReader
from io import BytesIO
import re
passport=(Path(__file__).resolve().parents[2]/'sources/S11.md').read_text()
for row in s[2:]:
    assert row[0] in passport and row[5] in passport
entries=[['url','raw_sha256','article_sha256','notes']]
for url,ix in [(ARCH+'20130313a.htm',None),('https://www.federalreserve.gov/mediacenter/files/FOMCpresconf20180613.pdf',1),('https://www.federalreserve.gov/monetarypolicy/files/20190222_mprfullreport.pdf',50)]:
    data=subprocess.check_output(['curl','-fsS','--max-time','30','--retry','2',url])
    digest=sha(data)
    if ix is None:
        article=BeautifulSoup(data,'html.parser').select_one('#article')
        body=' '.join(article.get_text(' ',strip=True).split())
        a=sha(body.encode()); assert a in passport and '2 p.m. Eastern Time' in body
        entries.append([url,digest,a,'ET'])
    else:
        pdf=PdfReader(BytesIO(data));assert digest in passport
        txt=' '.join(pdf.pages[ix].extract_text().split())
        print(txt.lower().find('every'),re.findall(r'.{0,80}(?:every|each|january).{0,75}',txt,flags=re.I)[:4])
        entries.append([url,digest,'',str(pdf.metadata.creation_date)+' / '+str(pdf.metadata.modification_date)])
assert all(e[0] in passport for e in entries[1:])
compare('support.csv',entries)
print('PASS passport SHA 7 articles and two PDFs')
