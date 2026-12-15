from source import sources, available, fetch
from geometry import circles, years
from collections import Counter
import fitz, re, json, time, importlib, traceback, sys
import parser51


def inspect(pg, day):
    paths=pg.get_drawings()
    words = pg.get_text('words')
    print(day, pg.rect, 'shapes', len(paths))
    print('axis',[(w[4],round(w[0],2),round(w[1],2),round(w[3],2)) for w in words
         if re.fullmatch(r'\d+(?:\.\d+)?',w[4]) and
         (int(float(w[4])) in years(day) or float(w[4])<8)])
    print('shapes',Counter((len(d['items']), d['type'],
          d['items'][0][0],round(d['rect'].width,1),round(d['rect'].height,1))
           for d in paths).most_common(10))
    print('lines',[(round(d['rect'].x0,2),round(d['rect'].y0,2),round(d['rect'].x1,2))
         for d in paths if d['rect'].height<1][:25])
    print('note',pg.get_text()[-650:])


def process(row, log):
    day, cap, url, sha = row
    try:
        data=fetch(row)
    except Exception as e:
        print(day,repr(e))
        log.write(json.dumps([day,'unavailable',repr(e)])+'\n')
        return
    with fitz.open(stream=data,filetype='pdf') as pdf:
        page=pdf[2]
        print(day, 'verified',page.get_text()[:100].replace('\n',' '))
        while True:
            try:
                ans=parser51.read(page,day)
            except Exception:
                err=traceback.format_exc()
                print(err)
                log.write(json.dumps([day,'unresolved',err])+'\n')
                inspect(page,day)
                cmd = input('retry or stop? ')
                if cmd != 'retry':
                    break
                importlib.reload(parser51)
            else:
                print(day,ans['totals'],ans['residual'])
                log.write(json.dumps([day,'resolved',ans])+'\n')
                break


with open('events.jsonl','x',buffering=1) as log:
    for row in sources():
        process(row,log)
        time.sleep(1)
