"""Independent methodology and real-origin sparse-state admission; offline only."""
import base64,csv,hashlib,json,statistics
from datetime import datetime,timezone
from html.parser import HTMLParser
from zoneinfo import ZoneInfo
import numpy as np
from check import SRC,OUT,inspect


class Text(HTMLParser):
    def __init__(self):super().__init__();self.parts=[];self.href=[]
    def handle_data(self,data):self.parts.append(data)
    def handle_starttag(self,tag,attrs):
        if tag.lower()=='a':self.href.extend(v for k,v in attrs if k.lower()=='href')


def methods():
    cdx={r[0]:r for r in json.loads((SRC/'alternative_1.txt').read_text())[1:]}
    result=[]
    for m in json.loads((SRC/'method_replays.json').read_text()):
        body=(SRC/m['file']).read_bytes();row=cdx[m['capture_utc']]
        assert row[1]==m['original'] and row[2]=='200'
        sha=base64.b32encode(hashlib.sha1(body).digest()).decode().rstrip('=')
        assert sha==row[-1]==m['sha1']
        assert hashlib.sha256(body).hexdigest()==m['sha256']
        assert len(body)==m['bytes']
        assert m['url']==f"https://web.archive.org/web/{row[0]}id_/{row[1]}"
        parser=Text();parser.feed(body.decode('cp1252'))
        text=' '.join(' '.join(parser.parts).split())
        assert '30-day forward price' in text
        if 'FAQ' in m['original']:
            assert 'multiply it by 100 to express the VVIX in percent' in text
            assert 'interpolate a 30-day expected variance' in text
            assert '/publish/scheduledtask/mktdata/datahouse/VVIXtimeseries.csv' in parser.href
        else:assert 'deannualized and expressed in decimals' in text
        result.append(dict(capture_utc=row[0],digest_passed=True,
                           final_url_retained=not m.get('final_url_not_retained',False)))
    assert len(result)==2
    return result


def origins():
    zone=ZoneInfo('Europe/Moscow')
    cdx={r[0]:r for r in json.loads((SRC/'cdx_0.txt').read_text())[1:]}
    states=[]
    for m in json.loads((SRC/'versions.json').read_text()):
        mapped={**m,'body_sha1':m['sha1'],'cdx_sha1':cdx[m['capture_utc']][-1]}
        r,t=inspect((SRC/m['file']).read_bytes(),mapped,cdx[m['capture_utc']])
        cap=datetime.strptime(m['capture_utc'],'%Y%m%d%H%M%S').replace(tzinfo=timezone.utc)
        last=max(day for day,value in t.items() if value is not None)
        states.append((cap.astimezone(zone).date(),m['capture_utc'],last,t[last]))
    actual=list(csv.DictReader((SRC/'real_origins.csv').open()))
    expected=[];groups={}
    for branch,year in [('full',2016),('T2019',2018)]:
        with np.load(SRC.parent/'early_830'/f'prefix_{branch}.npz',allow_pickle=False) as d:
            axis=d['s']
        for origin in axis:
            day=datetime.fromisoformat(str(origin)).date()
            eligible=[s for s in states if s[0]<day]
            assert eligible,'Missing should be explicit before initial capture'
            local,stamp,last,level=eligible[-1]
            block=str(year) if day.year==year else f'{day.year}Q{(day.month-1)//3+1}'
            record=dict(branch=branch,origin=str(day),block=block,capture_utc=stamp,
                        capture_local_date=str(local),last_row=str(last),known=1,level=level,
                        capture_age_days=(day-local).days,row_age_days=(day-last).days)
            expected.append(record);groups.setdefault((branch,block),[]).append(record)
    assert len(actual)==len(expected)==1724
    for a,e in zip(actual,expected):
        assert set(a)==set(e)
        for k,v in e.items():
            if isinstance(v,(int,float)):assert abs(float(a[k])-v)<1e-12,(k,a[k],v)
            else:assert a[k]==v,(k,a[k],v)
    summaries=[]
    for key,rs in sorted(groups.items()):
        age=[r['row_age_days'] for r in rs]
        summaries.append(dict(branch=key[0],block=key[1],origins=len(rs),known=len(rs),
                              unique_captures=len({r['capture_utc'] for r in rs}),
                              min_row_age=min(age),median_row_age=statistics.median(age),max_row_age=max(age)))
    published=list(csv.DictReader((SRC/'real_coverage.csv').open()))
    assert len(published)==len(summaries)
    for a,e in zip(published,summaries):
        for k,v in e.items():
            if isinstance(v,(int,float)):assert abs(float(a[k])-v)<1e-12
            else:assert a[k]==v
    return dict(real_origins=len(expected),per_branch={b:sum(r['branch']==b for r in expected) for b in ('full','T2019')},
                summaries=summaries,passed=True)


def main():
    result=dict(methodology=methods(),real_origin_join=origins(),
                source_admission='PASS_NARROW_SPARSE_STATE',
                allowed_fields=['last_captured_positive_VVIX_percent','row_age_calendar_days'],
                audit_fields=['capture_utc','capture_Moscow_date','last_row_date','known'],
                asof='capture Moscow date strictly earlier than origin date',
                unknown_action='explicit NA and parent forecast fallback; retain evaluation row',
                allowed_model_origin_range='2014-08-01 through 2018-12-29, existing two prefix axes only',
                predictor_use='separate pre-registered model card required; no forecast benefit admitted',
                contract_sha256=hashlib.sha256((SRC/'SOURCE_CONTRACT.md').read_bytes()).hexdigest())
    (OUT/'validation_narrow.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='real_origin_join'}))

if __name__=='__main__':main()
