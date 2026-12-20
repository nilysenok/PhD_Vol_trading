import pytest
from peer606.matrix import seals, read, CODE, ENGINE
from peer606.record import packed
from peer606.universe import TABLES, BOOKS
from peer606.reconcile import scores, OBJECTIVES


def demo():
    h={k:v.split() for k,v in TABLES.items()}
    files={k:dict(rows=0,bytes=15,sha='a'*64) for k in h}
    files['days']['rows']=69048
    return [dict(event='START',calls=0),
            dict(event='CONFIRMED',label='matrix_01',headers=h,files=39),
            dict(event='SEALED',label='matrix_01',files=files),
            dict(event='PASS',calls=0)]


def test_binding():
    assert len(seals(b''.join(map(packed,demo()))))==39
    assert len(CODE)==len(set(CODE))==len(ENGINE)+3


@pytest.mark.parametrize('bad',['rows','seal','header','missing','call','terminal','label','dupe'])
def test_tampering(bad):
    rows=demo()
    if bad=='rows':
        rows[2]['files']['days']['rows']-=1
    elif bad=='seal':
        rows[2]['files']['days']['sha']='0'
    elif bad=='header':
        rows[1]['headers']['sensitivity'].remove('control')
    elif bad=='missing':
        del rows[2]['files']['trades']
    elif bad=='call':
        rows[0]['calls']=1
    elif bad=='terminal':
        rows[3]['event']='STOP'
    elif bad=='label':
        rows[2]['label']='oracle_01'
    else:
        rows.insert(1,rows[2])
    with pytest.raises(ValueError):
        seals(b''.join(map(packed,rows)))


def test_no_alias(tmp_path):
    p=tmp_path/'local.csv'
    q=tmp_path/'link.csv'
    p.write_text('data')
    q.symlink_to(p)
    assert read(p)==b'data'
    with pytest.raises(ValueError):
        read(q)


def test_dominance():
    rows={(p,'primary'):dict.fromkeys(OBJECTIVES, str(i)) for i,p in enumerate(BOOKS)}
    for view in ('1','2','3','normalized_cut_fullraw'):
        rows['CTRL',view]={}
    result=scores(rows)
    assert result['day']==['C'] and result['full']==['E_C']
    rows['E_C','primary'][OBJECTIVES[0]]=''
    assert scores(rows)['full']==['E_CU']
