from geometry import circles,count,years
from statistics import median
import re


def axis(pg,day):
    words = pg.get_text('words')
    paths = pg.get_drawings()
    pts = [(w[4], (w[0]+w[2])/2,(w[1]+w[3])/2) for w in words]
    ends = [[(x,y) for t,x,y in pts if t == str(k)] for k in years(day)]
    centres,heights=zip(*max(((a,b) for a in ends[0] for b in ends[1]
        if abs(a[1]-b[1])<2 and 40<b[0]-a[0]<180),key=lambda pair:pair[0][1]))
    gap = centres[1]-centres[0]
    assert 40 < gap < 180 and abs(heights[0]-heights[1])<2
    labels = [(float(t),x,y) for t,x,y in pts if x>pg.rect.width*0.79
              and re.fullmatch(r'\d(\.\d+)?',t) and y<heights[0]]
    zero=max(y for q,x,y in labels if q==0)
    ticks = sorted({d['rect'].y0 for d in paths
                    if d['rect'].width > 3 and d['rect'].height<0.1})
    mapping={}
    for q,x,y in labels:
        if y<=zero:
            py=min(ticks,key=lambda t:abs(t-y))
            if abs(py-y)<4:
                mapping[q]=py
    base=mapping[0]
    scale=(base-mapping[1])
    good={q:p for q,p in mapping.items() if abs(base-scale*q-p)<0.15}
    assert len(good)>=5 and 10<scale<180
    scale=(base-good[max(good)])/max(good)
    return centres,gap,base,scale,paths,good


def read(pg,day):
    assert re.search(r'Figure\s+2',pg.get_text(),re.I)
    centres,gap,base,scale,paths,good=axis(pg,day)
    marks=[(x,y,w) for x,y,w in circles(paths)
           if centres[0]-gap/2 < x < centres[1]+gap/2
           and min(good.values())-1 <= y <= base+1]
    freq,res=count(day,centres,gap,marks,lambda y:(base-y)*8/scale)
    assert sum(freq.values())==len(marks)
    assert all(abs(median([x for x,y,w in marks if abs(x-a)<gap/2])-a)<1.5
               for a in centres)
    return dict(centres=centres,gap=gap,base=base,scale=scale,ticks=good,
                residual=res,totals=[sum(n for (k,q),n in freq.items() if k==y)
                                    for y in years(day)],
                rows=[[k,q,n] for (k,q),n in sorted(freq.items())],
                glyphs=sorted(marks))
