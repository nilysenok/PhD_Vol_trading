import csv
from io import StringIO
import json
import pytest
from peer606 import runner,review_input
from peer606.record import packed
from peer606.matrix import digest
from peer606.test_public_peer_s606 import filled,counter
from peer606.test_sessions_peer_s606 import sample,example
from peer606.universe import TABLES


def fabricated():
    mock=filled()
    for name,table in dict(sample(),funnel=example()).items():
        keys=TABLES[name].split()
        mock[name]=[dict(**dict(zip(keys,key)),**row) for key,row in table.items()]
    for row in mock['boundaries']:
        if row['control'] in ('BZ','E_BZ') and row['side']=='right' and row['tag']=='j8':
            row['tag']='earlier'
    data,columns,files={},{},{}
    for table,rows in mock.items():
        fields=tuple(rows[0] if rows else TABLES[table].split())
        out=StringIO(newline='')
        csv_file=csv.DictWriter(out,fieldnames=fields)
        csv_file.writeheader()
        csv_file.writerows(rows)
        data[table+'.csv']=out.getvalue().encode()
        files[table]={'rows':len(rows),'sha':digest(data[table+'.csv'])}
        columns[table]=fields
    n=sum(v['rows'] for v in files.values())
    data['summary01.jsonl']=packed(dict(event='START',calls=0,limit=24*2**20,
                                        plan='3'*64,pair='d'*64))+packed(
                                            dict(event='SUCCESS',calls=0,files=files,seconds=1))
    data['S606_COUNT_01.json']=packed(counter())
    return data,n,columns


def test_new_receipt(monkeypatch,tmp_path):
    data,n,headers=fabricated()
    # Only mock bindings. Source-dependent logic is exercised in full.
    monkeypatch.setattr('peer606.authorized.COUNT_HASH',digest(data['S606_COUNT_01.json']))
    from peer606.authorized import Bindings as Actual
    monkeypatch.setattr(runner,'Bindings',lambda *args:Actual(*args,count=digest(data['S606_COUNT_01.json'])))
    monkeypatch.setattr(review_input,'HERE',tmp_path)
    monkeypatch.setattr(review_input,'fingerprints',
                        lambda grant,sources:({'example':'1'*64},headers))
    seen=[]
    def read(path,version):
        first,=(tmp_path/'result01.jsonl').read_text().splitlines()
        assert json.loads(first)['event']=='START' and path.name not in seen
        seen.append(path.name)
        return data[path.name]
    monkeypatch.setattr(review_input,'versioned',read)
    args=['01','f'*9,digest(data['summary01.jsonl']),str(n)]
    pin=runner.main(args)
    raw=(tmp_path/'result01.jsonl').read_bytes()
    start,terminal=map(json.loads,raw.splitlines())
    assert len(seen)==41 and digest(raw)==pin and start['scope']['rows']==n
    assert start['calls']==terminal['calls']==0 and terminal['event']=='SUCCESS'
    result=terminal['result']
    assert len(result['supplement']['sessions'])==74 and len(result['supplement']['funnel'])==12
    assert result['N']==21030 and result['boundaries']['fractional']==16
    assert result['tests']['E_A~REF~R2~K']['B7']==[128,128,128,128]
    assert result['decisions']['C']['stage']=='REJECT'
    with pytest.raises(FileExistsError):
        runner.main(args)


@pytest.mark.parametrize('bad',[[],['02','e'*9,'e'*64,'13'],['01','wrong','e'*64,'1'],
                                ['01','e'*9,'a'*63,'2'],['01','e'*9,'a'*64,'1.2']])
def test_bad_argument(bad):
    with pytest.raises(ValueError):
        runner.main(bad)
