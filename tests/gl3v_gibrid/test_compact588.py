"""Small synthetic fixtures only. No legacy archive reads."""
import json
import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.gibrid import compact588 as store


def synth(root, period='full', h=1, n=588):
    assert store.DATA == root and root.name in ('synthetic588_a', 'mini')
    anchor, manifest, paths = store.paths(n, period, h)
    for folder in (anchor.parent, manifest.parent):
        folder.mkdir(parents=True, exist_ok=True)
    date = pd.date_range('2019-01-08', periods=4)
    rv = np.array([.1, .2, .3, .4])
    ref = pd.DataFrame(dict(ticker=['AA', 'BB', 'ББ', 'AA'], date=date,
                            tp=date + pd.Timedelta(days=h), rv=rv,
                            state=[0, 0, 1, 0], baseline=rv, H152_P22=rv,
                            f_harj=rv, D=[0., np.nan, -0., .3]))
    with anchor.open('xb') as f:
        ref.to_parquet(f, index=False)
    frames = {}
    for j,key in enumerate(store.KEYS, 1):
        p = ref.assign(B=rv, x1=rv, x2=[0., -0., np.nan, .1],
                       x3=rv * j, b1=rv, b2=rv * j, b3=rv)
        p[f'H{n}_{key}'] = rv * j
        x = p.x2.to_numpy(copy=True)
        x.view('uint64')[2] = 0x7ff8000000000032
        p['x2'] = x
        assert p.x2.to_numpy().view('uint64')[2] == 0x7ff8000000000032
        frames[key] = p
    frames['P63'].loc[0, 'x1'] = np.nextafter(rv[0], np.inf)
    frames['P63'].loc[0, 'x2'] = -0.
    return anchor, manifest, paths, frames


@pytest.fixture
def mini(tmp_path, monkeypatch):
    root = tmp_path / 'mini'
    monkeypatch.setattr(store, 'DATA', root)
    return root


@pytest.mark.parametrize('period,h', [('full', 1), ('extended', 5), ('T2019', 22)])
def test_roundtrip(mini, period, h):
    anchor, manifest, paths, frames = synth(mini, period, h)
    token = store.write_group(588, period, h, frames)
    for k,path in paths.items():
        raw = pd.read_parquet(path, filters=store.bounds(period))
        assert set(store.KEEP + store.BS) <= set(raw)
        assert not {'D','baseline'}.intersection(raw)
        expected = ['x1','x2'] if k == 'P5' else []
        assert [x for x in store.XS if x not in raw] == expected
        saved = store.read(path, manifest_sha256=token)
        pd.testing.assert_frame_equal(saved, frames[k], check_exact=True)
        for c in saved.select_dtypes(include='number'):
            assert saved[c].values.tobytes() == frames[k][c].values.tobytes()
        assert list(store.read(path, ['D', 'x1'])) == ['D','x1']
    with pytest.raises(FileExistsError):
        store.write_group(588, period, h, frames)
    with pytest.raises(ValueError):
        store.read(paths['P5'], manifest_sha256='0'*64)


@pytest.mark.parametrize('case', ['order','missing','outside','ticker','extra','zero','type','nan'])
def test_fail_before_write(mini,case):
    anchor,m,paths,f = synth(mini)
    if case=='order': f['P5']=f['P5'].iloc[::-1].reset_index(drop=True)
    if case=='missing': f['P63']=f['P63'].drop(columns=['b1'])
    if case=='outside': f['P22'].loc[1,'tp']=pd.Timestamp('2026-02-04')
    if case=='ticker': f['P5'].loc[0,'ticker']=None
    if case=='extra': f['unknown']=f['P5']
    if case=='zero': f['P5'].loc[0,'D']=-0.
    if case=='type': f['P5']['B']=f['P5'].B.astype('float32')
    if case=='nan': f['P22'].loc[0,'H588_P22']=np.nan
    with pytest.raises(ValueError):
        store.write_group(588,'full',1,f)
    assert not list(m.parent.iterdir())


@pytest.mark.parametrize('k',['version','field','extra','hash','order','shared','duplicate','parquet'])
def test_reject_modified(mini,k):
    _,m,paths,f = synth(mini)
    store.write_group(588,'full',1,f)
    j=json.loads(m.read_bytes())
    p=j['files']['P5']
    if k=='version': j['version']=2.
    if k=='field': j['h']=True
    if k=='extra': j['anchor_path']='../other'
    if k=='hash': p['logical_sha256']='f'*64
    if k=='order': p['columns'].reverse()
    if k=='shared': p['shared_x']=['x2']
    if k=='parquet':
        with paths['P63'].open('ab') as out:out.write(b'bad')
    data=json.dumps(j)
    m.write_text('{"h":1,'+data[1:] if k=='duplicate' else data)
    with pytest.raises(ValueError):
        store.read(paths['P5'])


@pytest.mark.parametrize('location',['anchor','manifest','peer','folder','hard','root','indirect'])
def test_no_links(mini,location):
    anchor,m,paths,f=synth(mini)
    store.write_group(588,'full',1,f)
    loc={'anchor':anchor,'manifest':m,'peer':paths['P22'],'folder':m.parent,
         'hard':paths['P5'],'root':mini,'indirect':mini}[location]
    target=mini.parent/'outside'
    if location=='indirect':
        target.symlink_to(mini,target_is_directory=True)
        with pytest.raises(ValueError):
            store.read(target/m.parent.name/paths['P5'].name)
        return
    loc.rename(target)
    if location=='hard':
        import os
        os.link(target,loc)
    else:
        loc.symlink_to(target,target_is_directory=target.is_dir())
    with pytest.raises((OSError,ValueError)):
        store.read(paths['P5'])


def test_late_anchor(mini):
    anchor,m,paths,f=synth(mini)
    p=f['P22'][list(store.ORIGINAL)].copy()
    p.loc[0,'tp']=pd.Timestamp('2026-02-04')
    p.to_parquet(anchor,index=False)
    with pytest.raises(ValueError,match='out of bounds'):
        store.write_group(588,'full',1,f)
    assert not m.exists()


def test_not_ready(mini):
    _,m,paths,f=synth(mini)
    with pytest.raises(FileNotFoundError):
        store.read(paths['P22'])
    paths['P5'].symlink_to(mini.parent/'external')
    with pytest.raises(FileExistsError):
        store.write_group(588,'full',1,f)
    assert not m.exists() and not (mini.parent/'external').exists()


@pytest.mark.parametrize('args',[(587,'full',1),(588,'train',1),(588,'T2019',True)])
def test_scope(args):
    with pytest.raises(ValueError):
        store.paths(*args)


def test_synthetic_size_and_masks(mini):
    # Compare immutable byte streams, never write either comparison batch to disk.
    from io import BytesIO
    rng = np.random.default_rng(588)
    n = 384
    dates = pd.date_range('2018-01-01', periods=n)
    ref = pd.DataFrame(dict(ticker=['AA']*n, date=dates,
                            tp=dates+pd.Timedelta(days=1), rv=rng.random(n),
                            state=rng.integers(8, size=n), H152_P22=rng.random(n),
                            f_harj=rng.random(n), D=rng.random(n)))
    group = ref.assign(x1=rng.random(n), x2=rng.random(n), x3=rng.random(n),
                       B=rng.random(n), b1=rng.random(n), b2=0., b3=0.)
    group.loc[1,'x1'] = np.nan
    a, _, _ = store.paths(588,'full',1)
    group_bytes = {}
    anchor_buffer = BytesIO()
    ref.to_parquet(anchor_buffer,index=False)
    group_bytes[a] = anchor_buffer.getvalue()
    def memory(path,payload=None):
        if payload is None:
            return group_bytes[path]
        assert path not in group_bytes
        group_bytes[path] = payload
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(store,'transfer',memory)
        panels={key:group.assign(**{f'H588_{key}':rng.random(n)}) for key in store.KEYS}
        size = 0
        for p in panels.values():
            v1=BytesIO()
            p.drop(columns=['D']).to_parquet(v1,index=False,compression='zstd')
            size+=len(v1.getvalue())
        store.write_group(588,'full',1,panels)
        total=sum(len(buf) for path,buf in group_bytes.items() if path!=a)
        print('synthetic bytes, v1 payload only, v2 with manifest', size, total)
        assert total<size


@pytest.mark.parametrize('which',['mask','payload','all'])
def test_exact_aliases(mini,which):
    _,m,paths,f = synth(mini)
    f['P5']['x3']=f['P22']['x3']
    if which=='mask':f['P5'].loc[0,'x2']=np.nan
    if which=='payload':
        x = f['P5'].x2.to_numpy(copy=True)
        x.view('uint64')[2] = 0x7ff8000000000033
        f['P5']['x2'] = x
        assert f['P5'].x2.to_numpy().view('uint64')[2] == 0x7ff8000000000033
    store.write_group(588,'full',1,f)
    assert json.loads(m.read_bytes())['files']['P5']['shared_x']==(
        ['x1','x2','x3'] if which=='all' else ['x1','x3'])
    assert store.logical(store.read(paths['P5']))==store.logical(f['P5'])


def test_partial_manifest(mini):
    _,m,paths,f = synth(mini)
    m.symlink_to(mini.parent/'invalid')
    with pytest.raises(FileExistsError):
        store.write_group(588,'full',1,f)
    with pytest.raises(OSError):
        store.read(paths['P22'])
    assert not (mini.parent/'invalid').exists()


def test_v2_not_accepted_in_working_copy(mini):
    _,m,paths,f = synth(mini, 'T2019', 22)
    store.write_group(588, 'T2019', 22, f)
    j=json.loads(m.read_bytes())
    assert j['version']==3 and j['files']['P5']['shared_x']==['x1','x2']
    j['version']=2
    m.write_text(json.dumps(j))
    with pytest.raises(ValueError):
        store.read(paths['P5'])
    with pytest.raises(ValueError):
        store.read(paths['P5'],version=2)


def test_one_prediction_per_rule(mini):
    _,m,_,f=synth(mini)
    f['P22']['H588_P5']=f['P22'].H588_P22
    with pytest.raises(ValueError,match='ambiguous forecast'):
        store.write_group(588,'full',1,f)
    assert not list(m.parent.iterdir())


@pytest.fixture
def scope(mini,monkeypatch):
    docs=mini.parent/'docs'
    docs.mkdir()
    mini.mkdir()
    monkeypatch.setattr(store,'DOCS',docs)
    return mini,docs


def make_groups(root,n=588):
    tokens={}
    for period,h in store.GROUPS:
        _,_,_,frames=synth(root,period,h,n)
        tokens[f'{period}_h{h}']=store.write_group(n,period,h,frames)
    return tokens


def test_registry(scope):
    root,docs=scope
    store.guard(588,False)
    store.guard(588,False,create=True)
    tokens=make_groups(root)
    with pytest.raises(FileExistsError):
        store.guard(588,False)
    with pytest.raises(FileNotFoundError):
        store.guard(588,True)
    with pytest.raises(ValueError):
        store.publish(588,dict(tokens,full_h1='0'*64))
    store.publish(588,tokens)
    store.guard(588,True)
    with pytest.raises(FileExistsError):
        store.publish(588,tokens)
    dest=store.paths(588,'full',1)[2]['P5']
    assert list(store.read_registered(dest,['x1','rv']))==['x1','rv']
    idx=store.index_path(588)
    raw=idx.read_bytes()
    for changes in ({'round':589}, {'version':3.0}, {'path':'bad'},
                    {'groups':dict(tokens,full_h1='0'*64)},
                    {'groups':dict(tokens,full_h1=tokens['full_h5'])},
                    {'groups':{}}, {'groups':dict(tokens,full_h1='abc')}):
        idx.write_text(json.dumps({**json.loads(raw),**changes}))
        with pytest.raises(ValueError):
            store.read_registered(dest)
    idx.write_bytes(b'{"round":588,'+raw[1:])
    with pytest.raises(ValueError,match='duplicate'):
        store.read_registered(dest)
    idx.rename(docs/'external.json')
    idx.symlink_to(docs/'external.json')
    with pytest.raises(OSError):
        store.read_registered(dest)


def test_partial_disk(scope):
    store.guard(588,False,create=True)
    _,_,_,v=synth(scope[0])
    store.write_group(588,'full',1,v)
    with pytest.raises(ValueError):
        store.guard(588,True)
    with pytest.raises(FileExistsError):
        store.guard(588,False)


@pytest.mark.parametrize('which',[0,1])
def test_directory_ancestor(scope,which):
    root=scope[which]
    outside=root.parent/'outside'
    outside.mkdir()
    (root/'krug_588').symlink_to(outside,target_is_directory=True)
    with pytest.raises(OSError):
        store.guard(588,False,create=True)
    assert not list(outside.iterdir())


def test_registered_pipeline(scope,monkeypatch):
    """Simulate a round without reading any original input or running any score."""
    from models_v2.gl3v.gibrid import g005_outputs as output, compact519
    from models_v2.gl3v.gibrid import deep_round
    root,docs=scope
    monkeypatch.setattr(output,'ROOT',docs)
    monkeypatch.setattr(output,'DATA',root)
    monkeypatch.setattr(deep_round,'DATA',root)
    series={}
    for period,h in store.GROUPS:
        ref,_,_,fs=synth(root,period,h)
        for df in fs.values():
            df['baseline_reference']=df['baseline']
        series[period,h]=(ref,fs)
    def base(period,h):
        path,frames=series[period,h]
        return frames['P5'][['ticker','date','tp','rv','baseline_reference']].copy(),path
    def calculate(_,period,h,n):
        return {key:series[period,h][1][key] for key in rules}
    monkeypatch.setattr(output,'read_inputs',base)
    seen=[]
    monkeypatch.setattr(output,'evaluate',lambda _p,name,h,period,rows:seen.append((period,h,name)))
    monkeypatch.setattr(output,'tables',lambda _: {'REZ':pd.DataFrame({'a':[1]})})
    monkeypatch.setattr(output,'register',lambda *args:{})
    monkeypatch.setattr(pd.DataFrame,'pivot',lambda *args,**kwargs:'synthetic only')
    rules=['P63','P22','P5']
    output.run(588,False,rules,calculate,'test')
    output.run(588,True,rules,calculate,'test')
    assert seen==[(p,h,f'H588_{r}') for p,h in store.GROUPS for r in rules]*2
    path=store.paths(588,'full',1)[2]['P5']
    f=series['full',1][1]['P5']
    pd.testing.assert_frame_equal(compact519.read(path),f,check_exact=True)
    pd.testing.assert_series_equal(deep_round.forecast(588,5,'full',1,f),f.H588_P5)
    with pytest.raises(ValueError):
        compact519.write(path,f)
    with pytest.raises(FileExistsError):
        output.run(588,False,rules,calculate,'test')


def test_full_benchmark_and_comparison_synthetic(scope, monkeypatch):
    """Test dispatch only: all sources replaced, score functions stubbed."""
    import sys
    from models_v2.gl3v.gibrid import krug36_38_bench as bench, krug45_50_comparison as compare
    root,docs=scope
    local=root.parent
    doc=local/'docs/plany/gibrid/krug_588'
    doc.mkdir(parents=True)
    monkeypatch.setattr(bench.puti,'REPO',local)
    store.guard(588,False,create=True)
    store.publish(588,make_groups(root))
    synthetic={}
    address=local/'data/regen/gl3v_gibrid'
    rows=[]
    for period,h in store.GROUPS:
        frame=store.read_registered(store.paths(588,period,h)[2]['P22'])
        synthetic[period,h]=frame[['ticker','date','tp','rv']].assign(f=frame.rv)
        for k in store.KEYS:
            rows.append(dict(period=period,h=h,pravilo=f'H588_{k}',m17=0.))
    # comparison uses the canonical DATA location under puti.REPO
    # symlink-free second root controlled by this test, created without copying
    address.parent.mkdir(parents=True)
    root.rename(address)
    monkeypatch.setattr(store,'DATA',address)
    pd.DataFrame(rows).to_csv(doc/'REZ.csv',index=False)
    def synthetic_inputs(benchmark,period,h):
        x=synthetic[period,h]
        return x,x.assign(loss=0.)
    monkeypatch.setattr(bench.chtenie,'zagruzit',synthetic_inputs)
    monkeypatch.setattr(bench.metr,'qlike',lambda x,y:x*0)
    monkeypatch.setattr(bench.znach,'dm',lambda x,h:dict(p2=.5))
    monkeypatch.setattr(bench.znach,'holm',lambda x:x)
    monkeypatch.setattr(sys,'argv',['synthetic','588'])
    bench.main()
    monkeypatch.setattr(sys,'argv',['synthetic','588','--check'])
    bench.main()
    raw_reader=pd.read_parquet
    def read_old(file,*args,**kwargs):
        if hasattr(file,'parent'):
            assert file.parent==address/'krug_44'
            period,h=file.stem.split('_')[2:]
            p=synthetic[period,int(h[1:])]
            return p.assign(H44_W75=p.rv)
        return raw_reader(file,*args,**kwargs)
    monkeypatch.setattr(pd,'read_parquet',read_old)
    monkeypatch.setattr(bench.metr,'m17',lambda *args:0.)
    target,out=compare.calculate(588)
    assert target==doc and len(out['BASELINE_COMPARISON'])==27


def test_early_check_does_not_require_live_registry(scope,monkeypatch):
    from models_v2.gl3v.gibrid import round_batch as rb, g006_guard
    # Stub branch and card checks using a small isolated work tree.
    repo=scope[0].parent/'PhD_Vol_trading_gl3v_gibrid'
    docs=repo/'docs/plany/gibrid'
    (docs/'kartochki').mkdir(parents=True)
    rule=docs/'kartochki/K591_krug588.md'
    rule.write_bytes(b'card')
    monkeypatch.setattr(rb,'ROOT',docs)
    monkeypatch.setattr(rb,'card_path',lambda n:rule)
    monkeypatch.setattr(g006_guard,'verify',lambda r,n:None)
    def check(cmd,**kwargs):
        return b'gl3-v-gibrid' if cmd[1]=='branch' else b'card'
    monkeypatch.setattr(rb.subprocess,'check_output',check)
    rb.guard(588,True,588)
    with pytest.raises(FileNotFoundError):
        rb.batch(588,True,588)
