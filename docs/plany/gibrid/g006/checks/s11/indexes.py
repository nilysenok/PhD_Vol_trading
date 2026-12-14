from audit import subprocess, BeautifulSoup, compare, sha
import re
links=[['index','file','title_sha256','updated_title']]
for year in range(2013,2020):
    src=f'https://www.federalreserve.gov/newsevents/pressreleases/{year}'+('all.htm' if year<=2015 else '-press.htm')
    data=subprocess.check_output(['curl','-fsS','--max-time','30','--retry','2',src])
    names={}
    for link in BeautifulSoup(data,'html.parser').select('a[href]'):
        stem=link['href'].rsplit('/',1)[-1]
        if not re.fullmatch(rf'monetary{year}\d{{4}}[a-z]\.htm',stem):continue
        txt=' '.join(link.get_text(' ',strip=True).split())
        if re.search(r'schedul|postpone|delay|time change|meeting dates|change (?:in|to) the date|(?:news|press) conference',txt,re.I):
            names[stem]=txt
    for stem,txt in sorted(names.items()):
        flag=bool(re.search(r'postpone|delayed|reschedul|time change|change (?:in|to) the date',txt,re.I))
        links.append([src,stem,sha(txt.encode()),int(flag)])
    print(year,sorted(names))
compare('indexes.csv',links)
