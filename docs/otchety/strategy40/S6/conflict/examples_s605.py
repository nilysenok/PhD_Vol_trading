"""Small arithmetic examples fixed in the two pre-implementation reviews."""
def quote(c,v=1,h=None,l=None):
    return float(c),float(c if h is None else h),float(c if l is None else l),float(c),float(v)


def tape(rows):
    return [(600+10*i,*x) for i,x in enumerate(rows) if x is not None]


def fill(rows,a,b,c):
    rows[a:b+1]=[quote(c)]*(b+1-a)


def example(a=1,b=1,c=1,end=None):
    rows=[quote(100)]*47
    rows[0]=quote(100,h=104,l=96)
    fill(rows,23,29,99)
    rows[24]=quote(99,h=101 if b else 103,l=97 if b else 95)
    fill(rows,30,33,101.25)
    rows[34]=quote(102)
    later=103+2*a if end is None else end
    fill(rows,35,40,103+c)
    fill(rows,41,44,(6*(106-c)-later-106)/4)
    rows[45]=quote(later)
    rows[46]=quote(106)
    return rows


def pattern(k):
    if k<8:
        return example(k//4,(k//2)%2,k%2)
    rows=example()
    if k==8:
        fill(rows,12,33,110)
        rows[34]=quote(105)
        fill(rows,35,44,106)
        fill(rows,45,46,108)
    elif k==9:
        fill(rows,24,29,106)
        rows[34]=quote(105)
        rows[46]=quote(108)
    elif k==10:
        fill(rows,23,28,101)
        fill(rows,29,34,99)
    elif k==11:
        rows[34]=quote(99)
    elif k==12:
        fill(rows,23,28,101)
        fill(rows,29,34,103)
    elif k==13:
        rows[23]=quote(89)
        fill(rows,24,46,101)
    elif k==14:
        rows=[quote(100)]*47
        rows[0]=quote(100,h=104,l=96)
        rows[6]=quote(132,v=12)
        rows[46]=quote(105)
    elif k==15:
        rows=[quote(100)]*47
        rows[0]=quote(100,h=104,l=96)
    elif k==16:
        fill(rows,12,33,108.25)
        fill(rows,34,46,105)
        rows[35:45]=[quote(105,l=99)]*10
    else:
        raise ValueError("case")
    return rows
