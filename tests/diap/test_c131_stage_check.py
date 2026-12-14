"""Private temporary roots only. Exercise publication, never generate or a strategy."""
import csv
import hashlib
import os
from pathlib import Path
import sys
import pandas as pd
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'docs/plany/diap/krugi'))
import c131_stage as s
from c131_budget import Budget,GIB,parse_entry
from c104_registry import HEADER


def rows(p):
    return [parse_entry(b) for b in p.read_bytes().splitlines()]


def read_csv(p):
    with p.open(newline='') as f:
        return list(csv.reader(f))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fake(name):
    fields = s.MONEY if name==s.ALL[0] else s.MONEY|s.EXTRA
    tabs = {k:pd.DataFrame({'position':[1.],'a':[7]}) for k in fields}
    views = s.VIEWS if name==s.ALL[0] else ['primary']
    meta = dict(policy_id=name,feature_version='C131:T-S6:1')
    return dict(views={v:dict(tables=tabs,metadata=meta) for v in views})


def score(result,strategy):
    assert strategy=='S6'
    scores = {}
    for v in result['views']:
        scores[v] = dict.fromkeys(s.SCORES,1.)
        scores[v]['years'] = {str(y):1. for y in range(2015,2022)}
        scores[v]['sharpe_ew'] = 1.5
        scores[v]['mera'] = 1. if v in ('primary','normalized_cut_fullraw') else 0.
    return scores


def fresh(tmp_path,role='independent',kind='cash',**kw):
    return s.Publication(Budget(tmp_path.resolve(),**kw),role,kind)


def before(pub,i):
    a = rows(pub.logpath)[-1]
    assert a['status']=='START' and a['name']==s.ALL[i] and a['strategy']=='S6'
    assert a['run_id']==pub.uid and a['role']==pub.role and a['provenance_sha256']==pub.h
    matches = list(pub.root.glob('id_*_'+a['attempt_id']+'/START.json'))
    assert len(matches)==1 and rows(matches[0])==[a]
    csv_rows = read_csv(pub.registry)
    assert len(csv_rows)==i+2 and csv_rows[0]==HEADER
    col = csv_rows[-1]
    assert col[0]==str(i+1) and col[2:]==['']*6
    assert col[1]==a['name']+'; START; synthetic T-S6'+''.join(
        '; '+k+'='+a[k] for k in ('attempt_id','run_id','provenance_sha256'))
    return matches[0]


@pytest.mark.parametrize('role,kind',[('author','R'),('foreign','cash'),('independent','OOS')])
def test_synthetic_guard(tmp_path,role,kind):
    with pytest.raises(ValueError):
        fresh(tmp_path,role,kind)
    assert not (tmp_path/'boot.jsonl').exists()


@pytest.mark.parametrize('role,kind',[('author','cash'),('independent','positive')])
def test_small_publication(tmp_path,role,kind):
    pub = fresh(tmp_path,role,kind)
    assert rows(pub.boot)[0]['status']=='START'
    assert rows(pub.logpath)[0]['status']=='RUN_START'
    assert not pub.registry.exists()
    with pytest.raises(ValueError):
        pub.attempt(s.ALL[1],lambda:pytest.fail('out of order'),score)
    with pytest.raises(ValueError):
        pub.finish()
    for i,name in enumerate(s.ALL):
        def fake_call():
            before(pub,i)
            return fake(name)
        pub.attempt(name,fake_call,score)
        ev = rows(pub.logpath)
        assert [x['status'] for x in ev[-2:]]==['START','SUCCESS']
        assert all(ev[-1][k]==ev[-2][k] for k in ('name','attempt_id','run_id','provenance_sha256'))
        path = pub.root/ev[-1]['manifest']
        assert sha(path)==ev[-1]['manifest_sha256']
        manifest = parse_entry(path.read_bytes())
        assert manifest['attempt_id']==ev[-1]['attempt_id']
        for view in manifest['views'].values():
            pos = view['artifacts']['positions']
            assert pos['input_columns']==['position','a']
            assert list(s.verify_table(pub.root,pos))==['a','position']
            assert ('primary_screen' in view['metrics'])==(i==7)
    pub.finish()
    assert [r['status'] for r in rows(pub.boot)]==['START','SUCCESS']
    events = rows(pub.logpath)
    assert events[-1]['status']=='RUN_SUCCESS'
    assert len(set(r['attempt_id'] for r in events if r['status']=='START'))==8
    assert len(read_csv(pub.registry))==9
    s.verify_completion(pub.root,pub.logpath.read_bytes(),events,True)
    result = parse_entry((pub.root/'result.json').read_bytes())
    assert all(result[s.ALL[-1]]['primary']['primary_screen'].values())
    assert pub.b.read_emergency() is None
    with pytest.raises(ValueError):
        pub.finish()
    with pytest.raises(ValueError):
        pub.aborted(RuntimeError('late'))
    with pytest.raises(ValueError):
        Budget(tmp_path.resolve())


@pytest.mark.parametrize('exc,status',[(ValueError,'ERROR'),(KeyboardInterrupt,'INTERRUPTED'),
                                        (SystemExit,'INTERRUPTED')])
def test_partial_failure(tmp_path,exc,status):
    pub = fresh(tmp_path)
    pub.attempt(s.ALL[0],lambda:fake(s.ALL[0]),score)
    error = exc('broken')
    error.c131_partial_ticker = 'FAKE'
    error.c131_damage = (pd.Timestamp('2016-01-05 13:10'),1,'FAKE',2)
    error.c131_partial = {'orders':pd.DataFrame({'bar':[0,1]})}
    def crash():
        before(pub,1)
        raise error
    with pytest.raises(exc):
        pub.attempt(s.ALL[1],crash,score)
    pub.aborted(error)
    a,partial,failure,end = rows(pub.logpath)[-4:]
    assert [a['status'],partial['status'],failure['status'],end['status']]==[
        'START','PARTIAL_TRACE',status,'RUN_'+status]
    assert end['not_run']==list(s.ALL[2:])
    assert a['attempt_id']==failure['attempt_id']==partial['attempt_id']
    assert rows(pub.boot)[-1]['status']==status
    p = pub.root/partial['manifest']
    assert sha(p)==partial['manifest_sha256']
    info = parse_entry(p.read_bytes())
    assert info['ticker']=='FAKE' and info['damage'][1:]==[1,'FAKE',2]
    pd.testing.assert_frame_equal(s.verify_table(pub.root,info['artifacts']['orders']),error.c131_partial['orders'])
    failed = parse_entry((pub.root/failure['failure_manifest']).read_bytes())
    for name,value in failed['files'].items():
        assert sha(pub.root/name)==value
    assert len(read_csv(pub.registry))==3
    assert not (pub.root/'result.json').exists()


@pytest.mark.parametrize('abort',[False,True])
def test_no_retry(tmp_path,abort):
    pub = fresh(tmp_path)
    error = RuntimeError('fake')
    def crash():
        raise error
    with pytest.raises(RuntimeError):
        pub.attempt(s.ALL[0],crash,score)
    if abort:
        pub.aborted(error)
    prior = pub.logpath.read_bytes()
    with pytest.raises(ValueError):
        pub.attempt(s.ALL[0],lambda:pytest.fail('retry ran'),score)
    assert pub.logpath.read_bytes()==prior


def test_bad_score(tmp_path):
    pub = fresh(tmp_path)
    with pytest.raises(ValueError) as exc:
        pub.attempt(s.ALL[0],lambda:fake(s.ALL[0]),lambda *_:{})
    pub.aborted(exc.value)
    assert rows(pub.logpath)[-2]['status']=='ERROR'
    assert rows(pub.logpath)[-1]['not_run']==list(s.ALL[1:])


def test_log_tamper(tmp_path):
    pub = fresh(tmp_path)
    with pub.logpath.open('ab') as f:
        f.write(b'{}\n')
    prior = pub.logpath.read_bytes()
    with pytest.raises(ValueError):
        pub.attempt(s.ALL[0],lambda:pytest.fail('modified log'),score)
    assert pub.logpath.read_bytes()==prior and not pub.registry.exists()


@pytest.mark.parametrize('field',['registry','start','provenance'])
def test_tamper_before_success(tmp_path,field):
    pub = fresh(tmp_path)
    def mutate():
        start = before(pub,0)
        path = {'registry':pub.registry,'start':start,'provenance':pub.root/'provenance.json'}[field]
        with path.open('ab') as f:
            f.write(b'{}\n')
        return fake(s.ALL[0])
    with pytest.raises(ValueError):
        pub.attempt(s.ALL[0],mutate,score)
    assert not any(e['status']=='SUCCESS' for e in rows(pub.logpath))


def test_short_csv(tmp_path):
    def short(fd,data):
        if data.startswith(b'n,opisanie'):
            return os.write(fd,data[:7])
        return os.write(fd,data)
    pub = fresh(tmp_path,write_fd=short)
    with pytest.raises(OSError) as exc:
        pub.attempt(s.ALL[0],lambda:pytest.fail('CSV absent'),score)
    pub.aborted(exc.value)
    event = rows(pub.logpath)[-1]
    slot = Budget.recover(pub.b.root)
    assert slot['attempt_id']==event['attempt_id'] and slot['status']=='ERROR'
    assert slot['prefix_sha256']==sha(pub.logpath) and pub.registry.stat().st_size==7
    with pytest.raises(ValueError):
        pub.b.emergency(slot)


def test_boot_stopped(tmp_path):
    root = tmp_path.resolve()
    def meter():
        return 0 if (root/'boot.jsonl').exists() else 3*GIB
    with pytest.raises(OSError):
        fresh(tmp_path,meter=meter)
    assert rows(root/'boot.jsonl')[0]['status']=='START'
    slot = Budget.recover(root)
    assert slot and slot['attempt_id']=='BOOT' and slot['status']=='ERROR'


@pytest.mark.parametrize('last',['START','SUCCESS'])
def test_postappend_budget(tmp_path,last):
    root = tmp_path.resolve()
    log = root/'selected'/'lifecycle.jsonl'
    def meter():
        if log.exists() and rows(log)[-1]['status']==last:
            return 0
        return 3*GIB
    pub = fresh(tmp_path,meter=meter)
    with pytest.raises(OSError) as exc:
        pub.attempt(s.ALL[0],lambda:fake(s.ALL[0]),score)
    pub.aborted(exc.value)
    slot = Budget.recover(root)
    expected = rows(log)[-1]['attempt_id'] if last=='START' else 'BOOT'
    assert slot and slot['attempt_id']==expected and slot['status']=='ERROR'
    if expected=='BOOT':
        boot = sha(pub.boot)
        exposed = log.read_bytes()
        log.write_bytes(exposed.replace(b'SUCCESS',b'FAILURE'))
        assert sha(pub.boot)==boot
        with pytest.raises(ValueError):
            Budget.recover(root)


def test_bad_publication_order(tmp_path):
    pub = fresh(tmp_path)
    pub.attempt(s.ALL[0],lambda:fake(s.ALL[0]),score)
    old = pub.registry.read_bytes()
    with pytest.raises(ValueError):
        pub.attempt(s.ALL[0],lambda:pytest.fail('duplicate'),score)
    assert pub.registry.read_bytes()==old
    err = KeyboardInterrupt('pre-attempt')
    pub.aborted(err)
    assert rows(pub.logpath)[-1]['not_run']==list(s.ALL[1:])
    with pytest.raises(ValueError):
        pub.aborted(err)
    with pytest.raises(ValueError):
        pub.attempt(s.ALL[1],lambda:pytest.fail('post terminal'),score)


def test_refuse_new_callback_after_corrupt_csv(tmp_path):
    pub = fresh(tmp_path)
    pub.attempt(s.ALL[0],lambda:fake(s.ALL[0]),score)
    prior = pub.registry.read_bytes()
    pub.registry.write_bytes(prior+prior.splitlines(keepends=True)[-1])
    with pytest.raises(ValueError) as err:
        pub.attempt(s.ALL[1],lambda:pytest.fail('CSV altered'),score)
    pub.aborted(err.value)
    assert len([r for r in rows(pub.logpath) if r['status']=='SUCCESS'])==1
    assert rows(pub.logpath)[-1]['status']=='RUN_ERROR'


def test_recover_partial(tmp_path):
    pub = fresh(tmp_path)
    def partial():
        err = ValueError('bad OHLC')
        err.c131_partial = {'events':pd.DataFrame({'bar':[3]})}
        raise err
    with pytest.raises(ValueError) as exc:
        pub.attempt(s.ALL[0],partial,score)
    # Model interruption before the wave terminal after an already recorded ERROR.
    with pytest.raises(ValueError):
        pub.b.emergency(dict(status='ERROR',role=pub.role,run_id=pub.uid,
                             attempt_id=pub.starts[0]['attempt_id'],provenance_sha256=pub.h,
                             prefix_sha256=sha(pub.logpath)))
    pub.aborted(exc.value)
    assert pub.b.read_emergency() is None


def test_recover_after_partial_before_failure(tmp_path):
    root = tmp_path.resolve()
    path = root/'selected'/'lifecycle.jsonl'
    def meter():
        if path.exists() and rows(path)[-1]['status']=='PARTIAL_TRACE':
            return 0
        return 3*GIB
    pub = fresh(tmp_path,meter=meter)
    def fail():
        err = ValueError('broken')
        err.c131_partial = {'orders':pd.DataFrame({'bar':[1]})}
        raise err
    with pytest.raises(OSError) as exc:
        pub.attempt(s.ALL[0],fail,score)
    pub.aborted(exc.value)
    state = Budget.recover(root)
    assert state['attempt_id']==pub.starts[0]['attempt_id']
    assert state['status']=='ERROR' and state['prefix_sha256']==sha(path)
    with path.open('ab') as stream:
        stream.write(b'{}\n')
    with pytest.raises(ValueError):
        Budget.recover(root)


@pytest.mark.parametrize('bad',['policy','version','views','money'])
def test_bad_value(tmp_path,bad):
    pub = fresh(tmp_path)
    pub.attempt(s.ALL[0],lambda:fake(s.ALL[0]),score)
    value = fake(s.ALL[1])
    primary = value['views']['primary']
    if bad=='policy':
        primary['metadata']['policy_id'] = s.ALL[2]
    elif bad=='version':
        primary['metadata'].pop('feature_version')
    elif bad=='views':
        value['views']['foreign'] = primary
    else:
        primary['tables'].pop('dni')
    with pytest.raises((KeyError,ValueError)) as exc:
        pub.attempt(s.ALL[1],lambda:value,score)
    pub.aborted(exc.value)
    assert [r['status'] for r in rows(pub.logpath)[-3:]]==['START','ERROR','RUN_ERROR']


@pytest.mark.parametrize('bad',['registry','start','provenance','manifest','table'])
def test_changed_before_seal(tmp_path,bad):
    pub = fresh(tmp_path)
    for n in s.ALL:
        pub.attempt(n,lambda:fake(n),score)
    item = {'registry':pub.registry,'start':next(pub.root.glob('id_*/START.json')),
            'provenance':pub.root/'provenance.json','manifest':next(pub.root.glob('id_*/manifest.json')),
            'table':next(pub.root.glob('id_*/*/positions.parquet'))}[bad]
    with item.open('ab') as out:
        out.write(b'{}\n')
    with pytest.raises(ValueError):
        pub.finish()
    assert rows(pub.logpath)[-1]['status']!='RUN_SUCCESS'


def test_score_mutation(tmp_path):
    pub = fresh(tmp_path)
    retained = {}
    def retain(value,strategy):
        out = score(value,strategy)
        retained['m'] = out
        return out
    for name in s.ALL:
        pub.attempt(name,lambda:fake(name),retain)
    retained['m']['primary']['sharpe_ew'] = 9999.
    with pytest.raises(ValueError):
        pub.finish()
    assert not (pub.root/'completion.json').exists()
    assert all(r['status']!='RUN_SUCCESS' for r in rows(pub.logpath))


@pytest.mark.parametrize('target',['START','SUCCESS'])
def test_torn_append(tmp_path,target):
    def short(fd,data):
        if (b'"name":"C131:CTRL-S6"' in data and ('"status":"'+target+'"').encode() in data
                and data.startswith(b'{')):
            return os.write(fd,data[:6])
        return os.write(fd,data)
    pub = fresh(tmp_path,write_fd=short)
    with pytest.raises(OSError) as exc:
        pub.attempt(s.ALL[0],lambda:fake(s.ALL[0]),score)
    pub.aborted(exc.value)
    tail = pub.logpath.read_bytes().split(b'\n')
    assert len(tail[-1])==6
    slot = Budget.recover(pub.b.root)
    expected = 'BOOT' if target=='START' else pub.starts[0]['attempt_id']
    assert slot['attempt_id']==expected and slot['status']=='ERROR'
