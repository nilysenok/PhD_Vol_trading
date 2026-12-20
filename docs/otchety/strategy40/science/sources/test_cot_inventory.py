from datetime import date, timedelta
from io import BytesIO
from zipfile import ZipFile

import pytest
import cot_inventory as c


def mock():
    header=['Market_and_Exchange_Names','asof','Report_Date','CFTC_Market_Code']+['n']*126
    data=[','.join(header)]
    for i in range(52):
        d=(date(2020,1,1)+timedelta(days=i*7)).isoformat()
        data.append('"name, name",x,'+d+',067651'+',0'*126)
    return data


@pytest.mark.parametrize('bad',[False,2014,2021,2022,2015.,'2015'])
def test_scope(bad):
    with pytest.raises(ValueError):
        c.link(bad)


@pytest.mark.parametrize('case',['good','width','year','duplicate','dates','members','path'])
def test_reports(case):
    text=mock()
    if case=='width':
        text[1]+=','
    if case=='year':
        text[1]=text[1].replace('2020','2021')
    if case=='duplicate':
        text.append(text[-1])
    if case=='dates':
        text=text[:-5]
    dst=BytesIO()
    with ZipFile(dst,'w') as z:
        z.writestr('../x.txt' if case=='path' else 'f.txt','\r\n'.join(text))
        if case=='members':
            z.writestr('b.csv','')
    def parse():
        return c.audit(c.decode(dst.getvalue())[1],2020)[1]
    if case=='good':
        result=parse()
        assert result['markets']['067651']['n']==52
        assert result['markets']['085692']['missing']==result['dates']
    else:
        with pytest.raises(ValueError):
            parse()
