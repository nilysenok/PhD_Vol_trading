"""Fake metadata only, no fixture or market directories."""
import pytest
import json
from release07 import output as r


def approval():
    return dict(mode='R',trial='01',round='S507',N=21082,decision='GO',calls=0,
                grant='1'*64,count='2'*64,audit='3'*64,method='4'*64,test='5'*64)


def test_ok():
    d=approval()
    assert r.approval(r.packed(d),d['method'])==d


@pytest.mark.parametrize('bad',[dict(mode='matrix'),dict(trial='02'),dict(round='S505'),
                        dict(calls=1),dict(calls=False),dict(N=21056),dict(N=21082.),
                        dict(method='6'*64),dict(decision='STOP'),dict(grant=''),dict(audit='x'*64),
                        dict(test=None),dict(count='0'*65),dict(extra='x')])
def test_act(bad):
    with pytest.raises(ValueError,match='approval'):
        r.approval(r.packed(dict(approval(),**bad)),'4'*64)


def test_methods(monkeypatch):
    monkeypatch.setattr(r.bound,'code',lambda:{'unbound':True})
    with pytest.raises(ValueError,match='frozen study'):
        r.code()


def test_memory_start(tmp_path,monkeypatch):
    log=tmp_path/'one.jsonl'
    monkeypatch.setattr(r,'TEST',log)
    monkeypatch.setattr(r,'TEMP',tmp_path.resolve())
    monkeypatch.setattr(r,'code',lambda:{'mock':True})
    def fail(mode):
        assert json.loads(log.read_bytes())['event']=='START' and mode=='cash'
        raise ValueError('bad source')
    monkeypatch.setattr(r.export,'study',fail)
    monkeypatch.setattr(r,'pack',lambda *args:pytest.fail('decoded'))
    with pytest.raises(ValueError,match='bad source'):
        r.memory('01')
    assert [json.loads(b)['event'] for b in log.read_bytes().splitlines()]==['START','ERROR']
    with pytest.raises(ValueError,match='reuse|unique rehearsal'):
        r.memory('01')


@pytest.mark.parametrize('field',['sha','bytes','plain_sha','plain_bytes','rows','omitted','total','charged','used'])
def test_change(field):
    files={k:dict(sha='6'*64,bytes=100,rows=1,plain_sha='1'*64,plain_bytes=120) for k in r.export.ALL}
    end=dict(files=files,total=3000,charged=1000,used=2000)
    assert r.equivalent(files,end,1000,1000)['files']==44
    new={k:dict(v) for k,v in files.items()}
    if field in ('total','charged','used'):
        end[field]+=1
    elif field=='omitted':
        new.pop('adjustment')
    else:
        new['fronts'][field]=0
    with pytest.raises(ValueError):
        r.equivalent(new,end,1000,1000)


@pytest.mark.parametrize('key',['cash','matrix','positive','R'])
def test_no_input_without_correct_journal(key,monkeypatch):
    monkeypatch.setattr(r.bound,'checked_bytes',lambda path:b'changed')
    with pytest.raises(ValueError):
        r.issued(key,{})


@pytest.mark.parametrize('arg',['matrix','positive','cash','R_01'])
def test_wrong_run(arg):
    with pytest.raises(ValueError,match='R release'):
        r.run(arg,'01','3'*64)


@pytest.mark.parametrize('extra',[0,1])
def test_report_quota(extra):
    used=48*r.MIB
    one=[dict(event='SUCCESS',calls=0,total=used,charged=used)]
    if extra==0:
        assert r.release_limit(one,0,16*r.MIB,1)==64*r.MIB
    else:
        with pytest.raises(ValueError):
            r.release_limit(one,0,16*r.MIB+extra,1)


def frame(n=0):
    return r.pd.DataFrame({'value':[None if i%2 else 1/7 for i in range(n)],
                           'ratio':['7/10']*n,'ticker':['Тест']*n})


@pytest.mark.parametrize('n',[0,1,16,17,7984,7985,15001])
def test_gzip_in_memory(n,monkeypatch):
    monkeypatch.setattr(r.export,'ALL',{'table'})
    data={'table':frame(n)}
    blobs,records=r.encode(data)
    assert r.encode(data)==(blobs,records)
    blob,record=blobs['table'],records['table']
    assert len(blob)==record['bytes'] and blob[:10].hex()=='1f8b08000000000002ff'
    raw=r.export.check_form(blob,record)
    assert record['rows']==n and len(raw)==record['plain_bytes']
    assert r.digest(raw)==record['plain_sha'] and r.digest(blob)==record['sha']
    lines=raw.splitlines()
    assert len(lines)<=500 and json.loads(lines[0])=={'columns':['value','ratio','ticker'],'rows':n}
    rows=[row for ln in lines[1:] for row in json.loads(ln)]
    assert rows==[[None if i%2 else 1/7,'7/10','Тест'] for i in range(n)]


@pytest.mark.parametrize('attack',['more','short','second','tail','mtime','small','zero',
                            'sha','bytes','plain_sha','rows','claimed','oversize','columns','width','lines'])
def test_bad_stream(attack):
    raw=''.join(r.export.lines(frame(3))).encode()
    blob,info=r.export.record(raw,3)
    if attack in ('columns','width','lines'):
        if attack=='lines':
            raw=b'{"columns":["x"],"rows":500}\n'+500*b'[[0]]\n'
            info['rows']=500
        elif attack=='width':
            raw=b'{"columns":["x"],"rows":3}\n[[1],[2,3],[4]]\n'
        else:
            raw=raw.replace(b'"ratio"',b'"value"')
        info.update(plain_bytes=len(raw),plain_sha=r.digest(raw))
        blob=r.export.compress(raw)
    if attack=='more':
        blob=r.export.compress(raw+b' '*100000)
    if attack=='short':
        blob=blob[:-1]
    if attack=='second':
        blob=blob+blob
    if attack=='tail':
        blob+=b'\0'
    if attack=='mtime':
        blob=blob[:4]+b'\x01'+blob[5:]
    info.update(bytes=len(blob),sha=r.digest(blob))
    if attack in ('small','zero','claimed','oversize'):
        info['plain_bytes']={'small':len(raw)-1,'zero':0,'claimed':len(raw)+1,
                             'oversize':r.export.MAX_RAW+1}[attack]
    if attack in ('bytes','rows'):
        info[attack]+=1
    if attack in ('sha','plain_sha'):
        info[attack]='0'*64
    with pytest.raises(ValueError):
        r.export.check_form(blob,info)


def test_wrong_inventory_and_bounds(monkeypatch):
    with pytest.raises(ValueError,match='release set'):
        r.encode({'table':frame(1)})
    monkeypatch.setattr(r.export,'ALL',{'table'})
    monkeypatch.setattr(r.export,'MAX_RAW',1)
    with pytest.raises(ValueError,match='serialization limits'):
        r.encode({'table':frame(1)})


def test_method_hash(monkeypatch):
    monkeypatch.setattr(r,'METHOD',r.digest(r.packed({'output':{'k':'x'}})))
    monkeypatch.setattr(r.bound,'code',lambda:{'output':{'k':'x'}})
    current=r.code()
    assert current['report']=={'k':'x'} and current['witness']==r.STUDY_TEST
    monkeypatch.setattr(r,'STUDY_TEST','6'*64)
    assert r.code()!=current


def fake_receipt(mode,frozen,prior,charged):
    start=dict(event='START',scope=r.export.binding(mode,'01'),study=r.export.PIN,
               cap=r.LIMIT,inputs=r.export.FIX,reserve=r.export.RESERVE,calls=0,code=frozen['report'])
    frame_data=frame(2)
    blobs,files=r.encode({k:frame_data for k in r.export.ALL})
    end=dict(event='SUCCESS',coordinates=0,edge_changes=0,graph='AGREE',calls=0,files=files,
             used=prior+charged,charged=charged,total=8568832+prior+charged)
    return start,end


@pytest.mark.parametrize('bad',['','sha','event','calls','code','mode','total','order','publication'])
def test_whole_witness(tmp_path,monkeypatch,bad):
    frozen={'report':r.export.code()}
    def out(v):
        return json.dumps(v,sort_keys=True).encode()+b'\n'
    mode='cash'
    temp=tmp_path.resolve()
    log=temp/'receipt.jsonl'
    monkeypatch.setattr(r,'TEST',log)
    monkeypatch.setattr(r,'TEMP',temp)
    monkeypatch.setattr(r.export,'TEMP',temp)
    monkeypatch.setattr(r,'code',lambda:frozen)
    specs={}
    for i,mode in enumerate(r.FIX):
        first,end=fake_receipt(mode,frozen,i*500000,695744 if i==2 else 500000)
        data=out(first)+out(end)
        path=r.export.directory(mode,'01')[1]
        path.write_bytes(data)
        monkeypatch.setitem(r.FIX,mode,r.digest(data))
        specs[mode]=end
    def study(mode):
        used=[1000000,2000000,8568832][list(specs).index(mode)]
        return mode,{},dict(event='SUCCESS',charged=used if used==1000000 else
                            used-(2000000 if used>2000000 else 1000000),total=used,calls=0)
    monkeypatch.setattr(r.export,'study',study)
    monkeypatch.setattr(r,'pack',lambda name,*args:({},specs[name]['files']))
    r.memory('01')
    rows=list(map(json.loads,log.read_bytes().splitlines()))
    assert rows[-1]['written']==0 and rows[-1]['event']=='SUCCESS'
    if bad=='sha':
        rows[2]['record']['sha']='e'*64
    if bad=='event':
        rows[-1]['event']='ERROR'
    if bad=='calls':
        rows[4]['calls']=1
    if bad=='code':
        rows[0]['code']={}
    if bad=='mode':
        rows[5]['mode']='cash'
    if bad=='total':
        rows[-1]['total']+=1
    if bad=='order':
        rows[2],rows[3]=rows[3],rows[2]
    if bad=='publication':
        r.export.directory('matrix','01')[1].write_bytes(b'changed')
    raw=b''.join(map(out,rows))
    log.write_bytes(raw)
    if bad:
        with pytest.raises(ValueError):
            r.certificate(r.digest(raw),frozen)
    else:
        r.certificate(r.digest(raw),frozen)
