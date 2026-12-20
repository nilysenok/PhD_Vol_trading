import struct
import pytest

from audit_s501_keys import KEY, CURRENT, RANK, S5_RUN, inspect_maps, lines, read, verify_map


@pytest.mark.parametrize('which',[0,1])
@pytest.mark.parametrize('folder,version',[(KEY,'01'),(CURRENT,'02')])
def test_stored_rank_examples(which,folder,version):
    test=lines(read(RANK/'synth01.jsonl'))[3+which]
    case=lines(read(folder/f'synth{version}.jsonl'))[2+which]
    assert case['mode']==test['mode']
    out=inspect_maps(S5_RUN/f'key05_synth_{version}'/case['mode'],case['result'],test['items'])
    assert out['maps']==20 and out['moved']==0 and out['rows']==3010*which


def example(order):
    blob=b''.join(struct.pack('<iii',i,i+1,p) for i,p in enumerate(order))
    mark=dict(equal=False,close=False,uncertain=False)
    edges={p:dict(author=mark,independent=mark,cross=0) for p in ('1','5','10')}
    info=dict(rows=len(order),selected=1,checked_key_duration=True,checked_exact_orders=True,
              boundaries_separated=True,sign_changes=0,selected_order_delta=0,
              maximum_span=0.,maximum_error=0.,edges=edges,max_shift=2,changed_ids=3,
              decision='PERMUTATION',moved_blocks=1,largest_block=3)
    item=dict(rows=len(order),bytes=len(blob),moved=3,diagnostic=info)
    return blob,item,info


def test_cycle_and_changed_removal():
    assert verify_map(*example([1,3,4,2]))==(3,1)
    with pytest.raises(ValueError,match='crossing'):
        verify_map(*example([2,3,1,4]))
    with pytest.raises(ValueError,match='non-bijective'):
        verify_map(*example([1,4,4,2]))
    blob,item,info=example([1,3,4,2])
    with pytest.raises(ValueError,match='diagnostic binding'):
        verify_map(blob[:-1],item,info)
