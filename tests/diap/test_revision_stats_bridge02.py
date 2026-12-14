"""Generated D panel and summaries. No external data or live archives."""
from pathlib import Path
import sys
import json
import pandas as pd
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'docs/plany/diap/krugi'))
import revision_stats_bridge02 as b
from revision_market_verify import VALUE


def data():
    days = [y+md for y in b.YEARS for md in ('-03-31','-04-01','-07-01','-10-01')]
    df = pd.MultiIndex.from_product([range(12),b.PAPERS,days], names=['i','t','d']).to_frame(index=False)
    for k in VALUE['D'].split():
        df[k] = 0.
    df.loc[(df.t=='AFLT') & (df.d=='2015-03-31'),'net'] = 17.
    df.loc[(df.t=='AFLT') & (df.d=='2015-04-01'),'net'] = -17.
    df.loc[(df.t=='SBER') & (df.d=='2016-10-01'),'net'] = 34.
    return df


def save(path,data):
    if not isinstance(data,bytes):
        data = json.dumps(data).encode()
    path.write_bytes(data)
    return b.sha(data)


def journal(path,rows):
    return save(path,b'\n'.join(json.dumps(r).encode() for r in rows))


def generate(root,bad=None):
    df = data()
    tables = {k:dict(max_delta=0.) for k in 'DTFHJLPR'}
    tables['D'].update(rows=len(df),columns=len(df.columns))
    report = dict(stage='A',status='PASS',availability={},tables=tables,journals=[])
    blob = df.to_parquet(index=False)
    for tag in ('author','check'):
        a = root/('revision_market_author_01' if tag=='author' else 'revision_market_check_02')
        a.mkdir()
        digests = {key+'.parquet':'x' for key in tables}
        digests['D.parquet'] = save(a/'D.parquet',blob)
        m = dict(ids=b.IDS,ref={},inputs={'x':'y'},stage='A',sha256=digests,
                 role='author' if tag=='author' else 'independent')
        h = report[tag+'_sha256'] = save(a/'manifest.json',m)
        events = [dict(unit='run',status='START')]
        for unit in b.IDS+['meta124','meta125','meta126','meta128']:
            events += [dict(unit=unit,status=status) for status in ('START','SUCCESS')]
        events.append(dict(unit='run',status='SUCCESS',manifest_sha256=h))
        report['journals'].append(journal(a/'journal.jsonl',events))
        s = root/f'revision_stats_{tag}_01'
        s.mkdir()
        amounts = dict(Y=dict(values=[0.,2.]+[0.]*5),P=dict(values=[2. if t=='SBER' else 0. for t in b.PAPERS]))
        if bad=='scale':
            amounts['Y']['values'][1] = 34.
        if bad=='shape':
            amounts['P']['values'].pop()
        if bad=='small':
            amounts['Y']['values'][0] = 1e-14
        rows = {b.IDS[i]:amounts for i in b.CENTRES}
        rows.update({str(i):{} for i in range(148)})
        if bad=='intersection':
            rows[b.IDS[0]] = rows.pop(b.IDS[2])
        payload = dict(m=156,N=20534,A=dict(rows=rows),B=dict(rows=rows))
        digest = save(s/'result.json',payload)
        journal(s/'journal.jsonl',[dict(status='START'),dict(status='SUCCESS',sha256=digest)])
    if bad=='pass':
        report['status']='ERROR'
    if bad=='binding':
        report['author_sha256']='bad'
    if bad=='sha':
        save(a/'D.parquet',b'wrong')
    if bad=='stats':
        save(s/'result.json',b'wrong')
    save(root/b.COMPARE,report)


def test_matrix(tmp_path):
    p = tmp_path.resolve()
    generate(p)
    b.run(p)
    target = p/b.OUT
    result = json.loads((target/'result.json').read_text())
    assert result['comparisons']['author/A']=={'n':192,'max_delta':0.}
    assert not result['quarters_in_F'] and len(result['excluded'])==4
    assert len(result['rows'])==12
    row = result['rows'][b.IDS[0]]
    assert row['AFLT/2015-Q1']==17 and row['2015-Q2']==-17
    assert row['2015']==row['AFLT']==0 and row['SBER/2016']==34
    assert row['2016-Q4']==34 and row['2016']==34
    audit = [json.loads(v) for v in (target/'journal.jsonl').read_text().splitlines()]
    assert [v['status'] for v in audit]==['START','SUCCESS']
    assert audit[-1]['sha256']==b.sha((target/'result.json').read_bytes())
    with pytest.raises(FileExistsError):
        b.run(p)


@pytest.mark.parametrize('bad',['scale','shape','intersection','pass','binding','sha','stats'])
def test_block(tmp_path,bad):
    p = tmp_path.resolve()
    generate(p,bad)
    with pytest.raises(ValueError):
        b.run(p)
    assert not (p/b.OUT/'result.json').exists()
    assert [json.loads(x)['status'] for x in (p/b.OUT/'journal.jsonl').read_text().splitlines()]==['START','ERROR']


def test_sign(tmp_path):
    p = tmp_path.resolve()
    generate(p,'small')
    b.run(p)
    result = json.loads((p/b.OUT/'result.json').read_text())
    assert len(result['sign_differences'])==32


@pytest.mark.parametrize('case',['duplicate','leak','nan','partial','period','ticker'])
def test_grid(case):
    d = data()
    if case=='duplicate':
        d=pd.concat([d,d.iloc[:1]])
    if case=='leak':
        d.loc[0,'d']='2022-01-03'
    if case=='nan':
        d.loc[0,'net']=float('nan')
    if case=='partial':
        d=d.iloc[1:]
    if case=='period':
        d=d[d.d!='2015-07-01']
    if case=='ticker':
        d.loc[0,'t']='OTHER'
    with pytest.raises(ValueError):
        b.summarize(d)
