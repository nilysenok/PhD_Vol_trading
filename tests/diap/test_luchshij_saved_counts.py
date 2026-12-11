"""Independent fake-doc only saved-counts contract, no real packet/market."""
import ast
import hashlib
import importlib.util
import json
from pathlib import Path
import pytest
ROOT=Path(__file__).resolve().parents[2]
SPEC=importlib.util.spec_from_file_location('saved_counts_under_test',ROOT/'scripts/diap/luchshij_saved_counts.py')
M=importlib.util.module_from_spec(SPEC);SPEC.loader.exec_module(M)
SOURCE=('Преамбула: старые метрики 123,45; не трогать.\n'
 'Просмотров вне реестра: S5 7, S6 9 (всего 16)\n'
 'Попыток (варианты этапа «Ц» в реестре, без повторов):\n'
 '  S5: этап «Ц» 1; до этапа «Ц» 2; просмотры 7 = 10\n'
 '  S6: этап «Ц» 3; до этапа «Ц» 4; просмотры 9 = 16\n'
 'DSR при N попыток (разр. — разработка, пров. — проверка)\n'
 'показатель          S5 кр.8    S6 кр.8    S5 отб.    S6 отб.\n'
 'DSR разр.           0,11 0,12 0,13 0,14\n'
 'DSR пров. N откр    0,21 0,22 0,23 0,24\n'
 'DSR пров. N всех    0,31 0,32 0,33 0,34\n'
 'N разр.=попыток     1111 2222 3333 4444\n'
 'N откр.+соседи      111 222 333 444\n'
 'N попыт.+откр.      11111 22222 33333 44444\n'
 'После: raw snapshot ROOTUPPERBOUND112/73.\n').encode()
PACKET=('Пакет: доходность 5,44; не новая гипотеза.\n'
 '## S5: вариант хэш aaa\n'
 'Правила S5: 17 тикеров, 2015–2021, устойчивость −0,88.\n'
 'DSR разр.: 0,00 (N = 1); DSR пров.: 0,01 (N = 2)\n'
 '## S6: вариант хэш bbb\n'
 'Правила S6: комис.0,05%; Шарп0,98; дни54,6.\n'
 'DSR разр.: 0,02 (N = 3); DSR пров.: 0,03 (N = 4)\n'
 'Хвост: 2022–2025; нельзя переписать цифру7.\n').encode()


def files(tmp_path):
    s=tmp_path/'source.md';p=tmp_path/'packet.md';s.write_bytes(SOURCE);p.write_bytes(PACKET)
    plan=M.plan_files(s,p);out=tmp_path/'archive';out.mkdir()
    return s,p,plan,out


def applied(tmp_path):
    s,p,plan,out=files(tmp_path);result=M.apply(plan,out,M.TOKEN)
    assert result['status']=='PASS'
    return s,p,plan,out


def reseal(out):
    finish=json.loads((out/'completion.json').read_bytes())
    finish['files']={k:M.sha((out/k).read_bytes()) for k in finish['files']}
    (out/'completion.json').write_bytes(M.canonical(finish))


def test_exact_literal_claims_all_four_columns_and_two_inline_replacements():
    plan=M.build_plan(SOURCE,PACKET);result,proof=M.render(PACKET,plan['edits'])
    claims=M.source_claims(SOURCE)
    assert claims['values']['DSR пров. N всех']==('0,31','0,32','0,33','0,34')
    assert claims['dsr'].encode() in result and claims['attempts'].encode() in result
    assert b'DSR' in result
    assert 'DSR разр.: 0,13 (N = 3333); DSR пров.: 0,23 (N = 333)\n'.encode() in result
    assert 'DSR разр.: 0,14 (N = 4444); DSR пров.: 0,24 (N = 444)\n'.encode() in result
    assert len(plan['edits'])==3 and proof==plan['unchanged_segments']
    assert M.render(result,M.declared_edits(SOURCE,result))[0]==result


def test_outside_segments_proven_by_independent_byte_splice():
    plan=M.build_plan(SOURCE,PACKET);result,_=M.render(PACKET,plan['edits'])
    cursor=0;rebuilt=b'';outside=0
    for edit,proof in zip(plan['edits'],plan['unchanged_segments']):
        part=PACKET[cursor:edit['start']]
        assert proof==dict(start=cursor,end=edit['start'],size=len(part),sha256=hashlib.sha256(part).hexdigest())
        rebuilt+=part+edit['new'].encode();outside+=len(part);cursor=edit['end']
    rebuilt+=PACKET[cursor:];outside+=len(PACKET[cursor:])
    assert rebuilt==result and outside==plan['unchanged_bytes']
    for text in ['Правила S5: 17 тикеров, 2015–2021, устойчивость −0,88.',
                 'Правила S6: комис.0,05%; Шарп0,98; дни54,6.',
                 'Хвост: 2022–2025; нельзя переписать цифру7.']:
        assert text.encode() in result


@pytest.mark.parametrize('bad',[
    SOURCE.replace('DSR при N попыток'.encode(),b'UNKNOWN',1),
    SOURCE+SOURCE[SOURCE.index('DSR при N попыток'.encode()):],
    SOURCE.replace('S5 кр.8'.encode(),'S5 иное'.encode()),
    SOURCE.replace(b'0,31 0,32 0,33 0,34',b'0,31 0,32 0,33'),
    SOURCE.replace('DSR пров. N всех'.encode(),'DSR неизвестное'.encode()),
    SOURCE.replace('N откр.+соседи'.encode(),'N откр.+соседи X'.encode()),
    SOURCE.replace('  S6: этап'.encode(),'  S6: неизвестно'.encode()),
    SOURCE+'Просмотров вне реестра: duplicate\\n'.encode(),
    SOURCE.replace(b'\n',b'\r\n'),
])
def test_source_missing_duplicate_unknown_or_partial_anchor_is_rejected(bad):
    with pytest.raises(ValueError):M.build_plan(bad,PACKET)


@pytest.mark.parametrize('bad',[
    PACKET.replace('## S5: вариант хэш'.encode(),b'## unknown',1),
    PACKET+PACKET,
    PACKET.replace('DSR пров.:'.encode(),b'DSR extra:',1),
    PACKET.replace(b'(N = 1)',b'(N = 1; extra = 7)',1),
    b'<!-- SAVED_COUNTS_V1_BEGIN -->\n'+PACKET,
    PACKET+b'<!-- SAVED_COUNTS_V1_BAD -->\n',
])
def test_packet_unknown_duplicate_or_missing_scope_fails_closed(bad):
    with pytest.raises(ValueError):M.build_plan(SOURCE,bad)


def test_owned_block_unknown_content_is_not_silently_removed():
    result,_=M.render(PACKET,M.declared_edits(SOURCE,PACKET))
    result=result.replace('Правила, метрики'.encode(),'Подмена, метрики'.encode())
    with pytest.raises(ValueError):M.build_plan(SOURCE,result)


@pytest.mark.parametrize('mutate',['edits','unknown','hash','proof'])
def test_plan_tampering_cannot_change_number_outside_scope(tmp_path,mutate):
    s,p,plan,out=files(tmp_path)
    if mutate=='edits':plan['edits'].append(dict(anchor='outside',start=0,end=1,old='П',new='7'))
    if mutate=='unknown':plan['new_financial_field']=7
    if mutate=='hash':plan['source_sha256']='0'*64
    if mutate=='proof':plan['unchanged_segments'][0]['sha256']='0'*64
    with pytest.raises(ValueError):M.verified_plan(plan,SOURCE,PACKET)
    assert s.read_bytes()==SOURCE and p.read_bytes()==PACKET and list(out.iterdir())==[]


def test_plan_and_verify_are_readonly_then_apply_archives_exact_original(tmp_path):
    s,p,plan,out=files(tmp_path);snapshot=(s.read_bytes(),p.read_bytes(),list(out.iterdir()))
    expected=M.verified_plan(plan,*M.current(plan))
    assert (s.read_bytes(),p.read_bytes(),list(out.iterdir()))==snapshot
    result=M.apply(plan,out,M.TOKEN)
    assert result['history_calls']==0 and result['edits']==3
    assert s.read_bytes()==SOURCE and p.read_bytes()==expected
    assert (out/'source.md').read_bytes()==SOURCE
    assert (out/'original.md').read_bytes()==PACKET
    assert (out/'result.md').read_bytes()==expected
    assert M.check(out)==result


@pytest.mark.parametrize('change',['source','packet'])
def test_changed_document_since_plan_rejected_without_writing(tmp_path,change):
    s,p,plan,out=files(tmp_path);target=s if change=='source' else p
    target.write_bytes(target.read_bytes()+b'changed')
    with pytest.raises(ValueError):M.apply(plan,out,M.TOKEN)
    assert list(out.iterdir())==[] and not p.with_name(p.name+'.saved_counts.lock').exists()


@pytest.mark.parametrize('kind',['wrong_go','nonempty','missing_out','existing_lock'])
def test_explicit_go_and_archive_no_overwrite_guards(tmp_path,kind):
    s,p,plan,out=files(tmp_path);token=M.TOKEN
    if kind=='wrong_go':token='GO'
    if kind=='nonempty':(out/'sentinel').write_bytes(b'preserve')
    if kind=='missing_out':out.rmdir()
    if kind=='existing_lock':p.with_name(p.name+'.saved_counts.lock').write_bytes(b'other writer')
    with pytest.raises((ValueError,FileExistsError)):M.apply(plan,out,token)
    assert s.read_bytes()==SOURCE and p.read_bytes()==PACKET
    if kind=='nonempty':assert (out/'sentinel').read_bytes()==b'preserve'
    if kind=='existing_lock':assert p.with_name(p.name+'.saved_counts.lock').read_bytes()==b'other writer'


def test_atomic_replace_happens_only_after_durable_archive(tmp_path,monkeypatch):
    s,p,plan,out=files(tmp_path);real=M.os.replace;observed=[]
    def replace(src,dest):
        assert Path(dest)==p and p.read_bytes()==PACKET
        assert (out/'original.md').read_bytes()==PACKET
        assert (out/'source.md').read_bytes()==SOURCE
        assert (out/'result.md').read_bytes()==Path(src).read_bytes()
        observed.append(True);real(src,dest)
    monkeypatch.setattr(M.os,'replace',replace)
    assert M.apply(plan,out,M.TOKEN)['status']=='PASS' and observed==[True]


@pytest.mark.parametrize('change',['source','packet'])
def test_conflict_after_archive_before_replace_preserves_archive(tmp_path,monkeypatch,change):
    s,p,plan,out=files(tmp_path);real=M.os.chmod
    def chmod(path,mode):
        target=s if change=='source' else p
        target.write_bytes(target.read_bytes()+b'conflict')
        return real(path,mode)
    monkeypatch.setattr(M.os,'chmod',chmod)
    with pytest.raises(ValueError):M.apply(plan,out,M.TOKEN)
    assert (out/'original.md').read_bytes()==PACKET and (out/'source.md').read_bytes()==SOURCE
    assert not (out/'completion.json').exists()
    assert p.read_bytes()==(PACKET+b'conflict' if change=='packet' else PACKET)
    assert not list(tmp_path.glob('.saved_counts_*'))
    with pytest.raises(ValueError):M.check(out)


def test_failed_atomic_replace_keeps_old_packet_and_rollback_archive(tmp_path,monkeypatch):
    s,p,plan,out=files(tmp_path)
    def fail(*args):raise OSError('injected replace failure')
    monkeypatch.setattr(M.os,'replace',fail)
    with pytest.raises(OSError):M.apply(plan,out,M.TOKEN)
    assert p.read_bytes()==PACKET and (out/'original.md').read_bytes()==PACKET
    assert not (out/'completion.json').exists() and not list(tmp_path.glob('.saved_counts_*'))


@pytest.mark.parametrize('damage',['archive','hash_missing','unknown_file','missing_file','live_source','live_packet','plan_unknown','duplicate_key','coherent_result_change'])
def test_saved_check_detects_damage_without_repair(tmp_path,damage):
    s,p,plan,out=applied(tmp_path)
    if damage=='archive':(out/'original.md').write_bytes(b'damaged')
    elif damage=='hash_missing':
        finish=json.loads((out/'completion.json').read_bytes());finish['files'].pop('source.md')
        (out/'completion.json').write_bytes(M.canonical(finish))
    elif damage=='unknown_file':(out/'unknown').write_bytes(b'X')
    elif damage=='missing_file':(out/'result.md').unlink()
    elif damage=='live_source':s.write_bytes(SOURCE+b'changed')
    elif damage=='live_packet':p.write_bytes(b'changed')
    elif damage=='plan_unknown':
        q=json.loads((out/'plan.json').read_bytes());q['unknown']=1
        (out/'plan.json').write_bytes(M.canonical(q));reseal(out)
    elif damage=='duplicate_key':
        raw=(out/'plan.json').read_bytes();(out/'plan.json').write_bytes(b'{"version":"BAD",'+raw[1:]);reseal(out)
    elif damage=='coherent_result_change':
        (out/'result.md').write_bytes((out/'result.md').read_bytes()+b'7');p.write_bytes((out/'result.md').read_bytes());reseal(out)
    snapshot={str(f):f.read_bytes() for f in [s,p,*[x for x in out.iterdir() if x.is_file()]]}
    with pytest.raises((ValueError,FileNotFoundError)):M.check(out)
    assert all(Path(f).read_bytes()==data for f,data in snapshot.items())


def test_new_helper_imports_only_stdlib_and_never_legacy_generator():
    tree=ast.parse((ROOT/'scripts/diap/luchshij_saved_counts.py').read_text())
    imports={n.names[0].name.split('.')[0] for n in ast.walk(tree) if isinstance(n,ast.Import)}
    imports|={n.module.split('.')[0] for n in ast.walk(tree) if isinstance(n,ast.ImportFrom)}
    assert imports<={'argparse','hashlib','json','os','pathlib','re','tempfile'}


def test_fake_cli_plan_verify_check_no_overwrite_and_no_history(tmp_path,capsys):
    s,p,plan,out=files(tmp_path);planpath=tmp_path/'plan.json'
    M.main(['plan','--source',str(s),'--packet',str(p),'--plan',str(planpath)])
    stored=planpath.read_bytes()
    M.main(['verify','--plan',str(planpath)])
    assert p.read_bytes()==PACKET and s.read_bytes()==SOURCE and list(out.iterdir())==[]
    with pytest.raises(FileExistsError):
        M.main(['plan','--source',str(s),'--packet',str(p),'--plan',str(planpath)])
    assert planpath.read_bytes()==stored
    M.main(['apply','--plan',str(planpath),'--out',str(out),'--parent-go',M.TOKEN])
    before={str(f):f.read_bytes() for f in [s,p,*out.iterdir()]}
    M.main(['check','--out',str(out)])
    assert all(Path(f).read_bytes()==value for f,value in before.items())
    with pytest.raises(ValueError):M.apply(plan,out,M.TOKEN)
    assert all(Path(f).read_bytes()==value for f,value in before.items())
    assert '"history_calls": 0' in capsys.readouterr().out


def test_failure_after_replace_retains_new_packet_and_original_archive(tmp_path,monkeypatch):
    s,p,plan,out=files(tmp_path);real=M.exclusive
    def exclusive(path,data):
        if Path(path).name=='completion.json':raise OSError('injected completion failure')
        return real(path,data)
    monkeypatch.setattr(M,'exclusive',exclusive)
    with pytest.raises(OSError):M.apply(plan,out,M.TOKEN)
    expected=M.render(PACKET,plan['edits'])[0]
    assert p.read_bytes()==expected and (out/'original.md').read_bytes()==PACKET
    assert (out/'source.md').read_bytes()==SOURCE and (out/'result.md').read_bytes()==expected
    assert not (out/'completion.json').exists()
    assert not p.with_name(p.name+'.saved_counts.lock').exists()
    with pytest.raises(ValueError):M.check(out)
