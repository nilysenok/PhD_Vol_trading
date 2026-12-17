"""Offline HTML/JS metadata only. No quote/data files, JS execution or HTTP."""
from hashlib import sha256
from html.parser import HTMLParser
import json,re,sys
from pathlib import Path

DOC=Path(__file__).resolve().parent
BASE=DOC.parent
INPUTS={
 'react':('source_alfred_bulk_react/local_raw/response.body','eee05bbaa511a9021929c1f16e0b0d25291354b666ff412548051b8beb4530a6'),
 'VIXCLS':('source_alfred_bulk_real_form/local_raw/response.body','3afa139ac1feb16d3886cf9adf67ae90885c7524c884d41e8e10959ac28ca75b'),
 'VXVCLS':('source_alfred_bulk_vxv_pilot/local_raw/1.body','837a33bd230356b3cb4a45f9f1eed95621ffdeab27636ed9d1601064e580abf0')}


class Form(HTMLParser):
    def __init__(self):super().__init__();self.selected=False;self.dates=[];self.entered=[];self.scripts=[]
    def handle_starttag(self,tag,attrs):
        a=dict(attrs)
        if tag=='select':self.selected=a.get('name')=='form[selected_vintage_dates][]'
        if tag=='option' and self.selected and re.fullmatch(r'2018-10-\d\d',a.get('value','')):
            self.dates.append(a['value'])
        if tag=='input' and a.get('name')=='form[entered_vintage_dates]':
            self.entered.append(dict(name=a['name'],type=a.get('type'),maxlength=a.get('maxlength'),
                event_attribute_names=sorted(k for k in a if k.startswith('on'))))
        if tag=='script':self.scripts.append(dict(external='src' in a))
    def handle_endtag(self,tag):
        if tag=='select':self.selected=False


def main():
    bodies={}
    for key,(path,expected) in INPUTS.items():
        raw=(BASE/path).read_bytes();assert sha256(raw).hexdigest()==expected
        bodies[key]=raw.decode('utf-8')
    s=bodies['react']
    start=s.index('handleChangeVintageTextDate(e){');end=s.index('handleChangeVintageSelectDate(e){',start)
    handler=s[start:end]
    assert 'pr(e.target.value,' in handler and '.isValid()' in handler and 'n(i,o,e.target.value)' in handler
    assert 'jxe=(t,e,r)=>n=>{n({type:cJ,seriesKey:t,fredSeriesKey:e,date:r})' in s
    assert 'case cJ:{r.setFredSeries(e.seriesKey,e.fredSeriesKey,"vintage_date",e.date)' in s
    assert 'setFredSeries(e,r,n,i){' in s
    setter=s[s.index('setFredSeries(e,r,n,i){'):s.index('copyTransformationToAllFredSeries(')]
    assert 'a[r][n]=i' in setter
    form_metadata={}
    for key in ('VIXCLS','VXVCLS'):
        p=Form();p.feed(bodies[key]);assert len(p.entered)==1 and not p.entered[0]['event_attribute_names']
        assert p.entered[0]['type']=='text' and '2018-10-05' in p.dates
        form_metadata[key]=dict(october2018_listed_revision_dates=p.dates,entered_field=p.entered[0],
            bulk_custom_date_resolution_javascript_identified=False)
    result=dict(scope='SAVED_FIRST_PARTY_UI_METADATA_ONLY',passed=True,
        input_sha256={k:v[1] for k,v in INPUTS.items()},forms=form_metadata,
        graph_handler_validates_date_and_passes_original_text=True,
        graph_action_and_reducer_assign_original_date=True,
        graph_handler_sha256=sha256(handler.encode()).hexdigest(),
        graph_setter_sha256=sha256(setter.encode()).hexdigest(),
        graph_code_proves_bulk_backend_resolution=False,
        bulk_backend_next_nearest_floor_rule='UNKNOWN',
        requested_header_proves_internal_actual_vintage=False,
        scripts_executed=False,new_HTTP=0,quote_rows_read=0,source_admission=False)
    target=DOC/'UI_METADATA.json'
    if '--check' in sys.argv:assert json.loads(target.read_text())==result
    else:
        with target.open('x') as out:json.dump(result,out,sort_keys=True,indent=2);out.write('\n')
    print('PASS offline saved UI metadata: rawdate graph passthrough; bulk server resolution UNKNOWN; HTTP0/rows0')


if __name__=='__main__':main()
