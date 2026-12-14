"""Only artificial published summaries. No market history."""
import gzip
import json
from pathlib import Path
import shutil
import subprocess
import sys
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'docs/plany/diap/krugi'))
import revision_panel as panel


def book():
    common = dict.fromkeys(panel.D_FIELDS,0)
    common.update(n=2,net=.25)
    day = dict(common,**dict.fromkeys(panel.EXTRA,0))
    day['day_fraction'] = None
    d = {k:{'0':day} for k in panel.DAY}
    d.update(all=day,t={k:day for k in panel.PAPERS},year={'2016':day},quarter={'2016-Q1':day},
             ym={'2016-01':day},month={'01':day},regime={'NA':day},stage={'flat':day})
    d['net_t_quarter'] = {k+'/2016-Q1':.25 for k in panel.PAPERS}
    d['net_t_year'] = {k+'/2016':.25 for k in panel.PAPERS}
    h = dict(all=common,h={'0':common,'2':common},part={'R1':common},part_h={'R1/2':common})
    t = dict.fromkeys(panel.T_FIELDS,0)
    t.update(n=2,stats={k:[1,.5,.5,.5,.5] for k in panel.PATHS})
    t['stats']['evening'] = [0,None,None,None,None]
    groups = {k:{'0':t} for k in panel.TRADES}
    groups.update(all=t,overnight={'2+':t},clock={'11:40':t},route={'day':t},liq={'NA':t})
    return dict(D=d,H=h,T=groups,F={'unpublished':'not-to-leak'},J={})


def synthetic(root,damage=None):
    records = [dict(status='START')]
    for role in ('author','independent'):
        books = {str(i):book() for i in range(12)}
        if damage=='key':
            del books['0']['D']['t']['MOEX']
        if damage=='schema':
            del books['0']['T']['all']['stats']['lo']
        if damage=='empty':
            books['0']['T']['all']['stats']['evening'] = [0,0.,0.,0.,0.]
        if damage=='injection':
            books['0']['D']['regime'] = {'</script>':books['0']['D']['all']}
        if damage=='sign' and role=='independent':
            books['0']['T']['all']['stats']['net'][1] = -1e-14
        if damage=='sign' and role=='author':
            books['0']['T']['all']['stats']['net'][1] = 1e-14
        payload = gzip.compress(json.dumps(books).encode())
        (root/(role+'.json.gz')).write_bytes(payload)
        records.append(dict(status='SAVED',role=role,bytes=len(payload),sha256=panel.sha(payload)))
    records.append(dict(status='SUCCESS',max_delta=0.))
    if damage=='status':
        records[-1]['status']='ERROR'
    if damage=='order':
        records[1],records[2]=records[2],records[1]
    if damage=='sha':
        records[1]['sha256']='a'*64
    if damage=='length':
        records[2]['bytes']=1
    if damage=='delta':
        records[-1]['max_delta']=1.
    raw=b'\n'.join(json.dumps(dict(r,comparison='a'*64)).encode() for r in records)
    (root/'journal.jsonl').write_bytes(raw)
    return 'b'*64 if damage=='pin' else panel.sha(raw)


def test_save(tmp_path):
    root=tmp_path.resolve()
    pin=synthetic(root)
    target=root/'view.html'
    size,digest=panel.save(root,pin,target)
    assert size==target.stat().st_size and digest==panel.sha(target.read_bytes())
    html=target.read_text()
    assert all(k in html for k in panel.IDS)
    assert all(k not in html for k in ['not-to-leak','http:','https:','__DATA__','__PIN__'])
    assert pin in html and 'Путь сделки' in html
    with pytest.raises(FileExistsError):
        panel.save(root,pin,target)


@pytest.mark.parametrize('bad',['key','schema','empty','injection','sign','status','order','sha','length','delta','pin'])
def test_guard(tmp_path,bad):
    root=tmp_path.resolve()
    pin=synthetic(root,bad)
    with pytest.raises(ValueError):
        panel.save(root,pin,root/'view.html')
    assert not (root/'view.html').exists()


@pytest.mark.skipif(not shutil.which('osascript'),reason='macOS JavaScriptCore')
def test_browser(tmp_path):
    root=tmp_path.resolve()
    js=panel.render(root,synthetic(root)).decode().split('<script>')[1].split('</script>')[0]
    runner="""
    const controls={};
    const document={getElementById(k){if(!controls[k])controls[k]={value:k==='view'?'D':'',style:{}};return controls[k]}};
    """+js+"""
    let count=0;
    for(const k in data)for(const view of ['D','H','T','P']){
        el('view').value=view;el('book').value=k;reset();
        for(const field in selected()){
            el('slice').value=field;refresh();
            const t=el('table').innerHTML;
            if(/NaN|undefined|Infinity/.test(t)||!t.includes('<table>'))throw Error(k+view+field);
            if(view==='P' && (!t.includes('NA')||!t.includes('MFE')))throw Error('missing');
            const columns=t.match(/<thead>.*?<\\/thead>/)[0].split('<th>').length-1;
            for(const row of t.split('<tbody>')[1].split('<tr>').slice(1))
                if(row.split('<td').length!==columns)throw Error('shape'+view+field);
            count++;
        }
    }
    'PASS '+count
    """
    result=subprocess.run(['osascript','-l','JavaScript'],input=runner,text=True,
                          capture_output=True,timeout=45,check=True)
    assert result.stdout.strip()=='PASS 516'
