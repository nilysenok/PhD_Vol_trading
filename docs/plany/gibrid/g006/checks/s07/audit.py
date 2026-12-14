"""Independent S07 publication-metadata audit. No network or report bodies."""
from pathlib import Path
from datetime import date,timedelta
from collections import defaultdict,Counter
import csv
import hashlib
import json
import re

OUT=Path(__file__).resolve().parent
SOURCE=OUT.parents[1]/'sources/s07'
META=['key','http','sha256','report','previous','updated','ruble','code','unit','open_interest','spreads','source']
START=date(2014,1,7);END=date(2019,12,24)


def load_csv(path,fields=None):
    with path.open(newline='') as stream:
        reader=csv.DictReader(stream)
        if fields is not None:assert reader.fieldnames==fields,(path.name,reader.fieldnames)
        rows=list(reader)
    return rows


def day(text):return date.fromisoformat(text) if text else None
def week(d):return d-timedelta(days=d.weekday())+timedelta(days=1)
def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def validate_documents(rows,form):
    assert len({r['key'] for r in rows})==len(rows)
    for r in rows:
        key=day(r['key']);assert date(2014,1,1)<=key<=date(2019,12,30)
        url=f'https://www.cftc.gov/sites/default/files/files/dea/cotarchives/{key.year}/futures/{form}{key:%m%d%y}.htm'
        assert r['source']==url,(r['source'],url)
        assert r['http'] in ('200','404'),r
        if r['http']=='404':
            assert all(not r[c] for c in META if c not in ('key','http','source')),r
            continue
        assert re.fullmatch('[0-9a-f]{64}',r['sha256'])
        assert all(r[c] in ('','0','1') for c in ('ruble','unit','open_interest','spreads'))
        assert r['code'] in ('','089741')
        report=day(r['report']);updated=day(r['updated']);day(r['previous'])
        assert report is not None and date(2014,1,1)<=report<=END
        assert updated is not None and report<=updated<=date(2019,12,31)
        if r['ruble']=='0':assert not r['code']


def grouped(rows):
    groups=defaultdict(list)
    for r in rows:
        if r['http']=='200':groups[week(day(r['report']))].append(r)
    return {k:sorted(v,key=lambda x:x['key']) for k,v in groups.items()}


def derive(rows):
    groups=grouped(rows);result=[]
    assert all(START<=k<=END for k in groups)
    slots=[];s=START
    while s<=END:slots.append(s);s+=timedelta(days=7)
    for i,slot in enumerate(slots):
        docs=groups.get(slot,[])
        predecessor=groups.get(slots[i-1],[]) if i else []
        prior_reports={r['report'] for r in predecessor}
        previous_mismatch=bool(docs and predecessor and any(r['previous'] not in prior_reports for r in docs))
        inversion=bool(docs and predecessor and min(day(r['updated']) for r in docs)<max(day(r['updated']) for r in predecessor))
        complete=bool(docs) and all(all(r[c]=='1' for c in ('ruble','unit','open_interest','spreads')) and r['code']=='089741' for r in docs)
        result.append(dict(slot=str(slot),n_documents=len(docs),keys='|'.join(r['key'] for r in docs),
            report='|'.join(sorted({r['report'] for r in docs})),previous='|'.join(sorted({r['previous'] for r in docs})),updated='|'.join(sorted({r['updated'] for r in docs})),
            lag='|'.join(str(x) for x in sorted({(day(r['updated'])-day(r['report'])).days for r in docs})),
            complete_section=complete,previous_mismatch=previous_mismatch,updated_inversion=inversion,
            filename_disagreement=any(r['key']!=r['report'] for r in docs)))
    return result


def catchup():
    # Conditional reconstruction of the release plan quoted in PROTOCOL/README.
    reports=[date(2018,12,24),date(2018,12,31)]
    reports += [date(2019,1,8)+timedelta(days=7*j) for j in range(9)]
    release=date(2019,2,1);out={}
    for report in reports:
        out[week(report)]=(report,release)
        release+=timedelta(days=4 if release.weekday()==4 else 3)
    return out


def status(row):
    if not row['n_documents']:return 'missing'
    if row['n_documents']>1:return 'duplicate'
    if not row['complete_section']:return 'scope'
    if row['previous_mismatch']:return 'previous_conflict'
    if row['updated_inversion']:return 'out_of_order'
    return 'metadata_only'


def timetable(slot):
    if slot==date(2018,12,18):return 'last_release',date(2018,12,21)
    plan=catchup()
    if slot not in plan:return '',None
    report,release=plan[slot]
    if slot==date(2018,12,25):label='restart_expected'
    elif release-week(report)==timedelta(days=3):label='first_regular_scenario'
    else:label='catchup_scenario'
    return label,release


def compare_controls(short,controls,form):
    lookup={r['key']:r for r in short};out=[]
    for r in controls:
        assert r['key'] in lookup
        s=lookup[r['key']]
        differences=[]
        for field in ('http','report','previous','updated','ruble','code','unit','open_interest','spreads'):
            # Empty means untested/unconfirmed, not measured absence.
            if r[field] and s[field] and r[field]!=s[field]:differences.append(field)
        out.append(dict(form=form,key=r['key'],http_short=s['http'],http_control=r['http'],report_short=s['report'],report_control=r['report'],previous_short=s['previous'],previous_control=r['previous'],updated_short=s['updated'],updated_control=r['updated'],differences='|'.join(differences)))
    return out


def write_csv(name,rows):
    with (OUT/name).open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def main():
    hashes={name:digest(SOURCE/name) for name in ('documents.csv','controls.csv','financial.csv','weeks.csv','README.md','PROTOCOL.md','initial.csv')}
    inputs={}
    for filename in ('documents.csv','controls.csv','financial.csv'):
        rows=load_csv(SOURCE/filename,META);inputs[filename]=rows
    validate_documents(inputs['documents.csv'],'deacmesf')
    validate_documents(inputs['controls.csv'],'deacmelf')
    validate_documents(inputs['financial.csv'],'financial_lf')
    own=derive(inputs['documents.csv']);write_csv('WEEKS_INDEPENDENT.csv',own)
    saved=load_csv(SOURCE/'weeks.csv')
    assert [r['slot'] for r in saved]==[r['slot'] for r in own]
    for a,b in zip(own,saved):
        for field in ('keys','report','previous','updated','lag'):
            assert set(a[field].split('|'))==set(b[field].split('|')),(a['slot'],field,a[field],b[field])
        assert status(a)==b['status'],(a['slot'],'status',status(a),b['status'])
        label,planned=timetable(day(a['slot']))
        expected_date=str(planned) if planned is not None else ''
        agreement=str(set(a['updated'].split('|'))=={expected_date}) if planned is not None else ''
        assert (b['timetable'],b['planned'],b['agreement'])==(label,expected_date,agreement),(a['slot'],'timetable')
    metrics=dict(addresses=len(inputs['documents.csv']),http=dict(Counter(r['http'] for r in inputs['documents.csv'])),weeks=len(own),
        with_documents=sum(r['n_documents']>0 for r in own),with_section=sum(r['complete_section'] for r in own),
        with_section_single=sum(r['complete_section'] and r['n_documents']==1 for r in own),
        missing=[r['slot'] for r in own if not r['n_documents']],
        missing_section=[r['slot'] for r in own if r['n_documents'] and not r['complete_section']],
        previous_mismatch=[r['report'] for r in own if r['previous_mismatch']],
        inverted_updated=[r['slot'] for r in own if r['updated_inversion']])
    addresses={r['key'] for r in inputs['documents.csv']}
    assert {r['slot'] for r in own}.issubset(addresses),'Incomplete nominal Tuesday inventory'
    dated=[r for r in own if r['n_documents']]
    metrics['three_day_lag']=sum(r['lag']=='3' for r in dated)
    metrics['lag_min']=min(int(x) for r in dated for x in r['lag'].split('|'))
    metrics['lag_max']=max(int(x) for r in dated for x in r['lag'].split('|'))
    metrics['statuses']=dict(Counter(status(r) for r in own))
    controls=compare_controls(inputs['documents.csv'],inputs['controls.csv'],'full')+compare_controls(inputs['documents.csv'],inputs['financial.csv'],'financial')
    write_csv('CONTROL_COMPARISON.csv',controls)
    metrics['controls']=len(inputs['controls.csv']);metrics['financial']=len(inputs['financial.csv'])
    metrics['control_disagreements']=[(r['form'],r['key'],r['differences']) for r in controls if r['differences']]
    years=[]
    for y in range(2014,2020):
        group=[r for r in own if r['slot'].startswith(str(y))]
        years.append(dict(year=y,weeks=len(group),with_documents=sum(r['n_documents']>0 for r in group),with_section=sum(r['complete_section'] for r in group)))
    write_csv('YEARS.csv',years)
    readme=(SOURCE/'README.md').read_text()
    stated=re.findall(r'\|\s*(201[4-9])\s*\|\s*(\d+)\s*\|\s*(\d+)\s*\|\s*(\d+)\s*\|',readme)
    assert [[int(x) for x in row] for row in stated]==[[r[c] for c in ('year','weeks','with_documents','with_section')] for r in years]
    assert re.search(r'Проверен\s+321\s+адрес',readme) and re.search(r'311\s+ответ с документом',readme) and re.search(r'10\s+код 404',readme)
    assert (metrics['addresses'],metrics['http'],metrics['weeks'],metrics['with_documents'],metrics['with_section'],metrics['with_section_single'])==(321,{'200':311,'404':10},312,310,307,306)
    assert (metrics['three_day_lag'],metrics['lag_min'],metrics['lag_max'])==(286,2,70)
    assert metrics['control_disagreements']==[('full','2018-09-25','updated'),('full','2018-12-24','previous')]
    assert 'Ряд для обучения и прогноза не допущен' in readme
    assert 'Это реконструкция графика' in readme and 'Подставлять Updated' in readme
    initial=load_csv(SOURCE/'initial.csv',META)
    old=[r for r in initial if r['key']=='2017-01-03']
    new=[r for r in inputs['documents.csv'] if r['key']=='2017-01-03']
    assert len(old)==len(new)==1 and old[0]['updated']=='' and new[0]['updated']=='2017-01-06'
    assert old[0]['sha256']!=new[0]['sha256']
    assert all(old[0][c]==new[0][c] for c in META if c not in ('sha256','updated'))
    write_csv('VERSIONS.csv',[dict(key='2017-01-03',old_updated=old[0]['updated'],new_updated=new[0]['updated'],old_sha256=old[0]['sha256'],new_sha256=new[0]['sha256'])])
    check=[]
    groups=grouped(inputs['documents.csv'])
    for slot,(report,release) in catchup().items():
        docs=groups[slot]
        assert all(day(r['updated'])==release and day(r['report'])==report for r in docs)
        check.append(dict(slot=str(slot),report=str(report),release_scenario=str(release)))
    write_csv('CATCHUP_SCENARIO.csv',check)
    write_csv('INPUTS.csv',[dict(file=k,sha256=v) for k,v in hashes.items()])
    for name,value in hashes.items():assert digest(SOURCE/name)==value,('Input changed during audit',name)
    (OUT/'RESULT.json').write_text(json.dumps(metrics,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(metrics,ensure_ascii=False,indent=2))
    print('PASS312weeks, all10fields,6annualcounts,12controls,11conditionalrelease-scenario dates and README arithmetic; metadata only, no forecast admission')


if __name__=='__main__':main()
