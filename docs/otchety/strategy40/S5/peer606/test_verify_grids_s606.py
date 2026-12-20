import pytest
from peer606.invariants import Compare
from peer606.selection import omission_keys
from peer606.universe import STAT_KEYS, YEARS, mask_keys, ALL_PAIRS, PART
from peer606.verify_grids import integer, verify_masks, pair_numbers, pair_keys

SYMS = [f't{i}' for i in range(17)]


def empty():
    omit = {k:{'active':str(k[-2]=='P' or int(k[-1]) in YEARS[k[2]]), 'effect':'0'}
            for k in omission_keys(SYMS)}
    shared = {g:dict(U='0',D='0',T='',win_U='0',win_D='0',winner='S6-06:A~AD:R1:K',
                     L=str(n),n=str(n),nmax=str(n),holm=str(n),N='',corrected='')
              for g,n in [('B4',16),('B7',128)]}
    rows = {k:shared[k[-2]] for k in mask_keys()}
    pairs = {key[:-1]:{k+'_'+g+'_'+f:str(n)+'.0' for k in ('X','K')
                        for g,n in [('B4',16),('B7',128)] for f in ('n','nmax')}
             for key in STAT_KEYS}
    return omit, rows, pairs


def test_exact_big_integers():
    assert integer('-123456789012345678901.00') == -123456789012345678901
    with pytest.raises(ValueError):
        integer('0.2')


def test_full_zero_grid():
    omit, rows, pairs = empty()
    out = verify_masks(omit,rows,pairs,SYMS,None,Compare())
    assert out['B4']['min_n']==16 and out['B7']['min_max']==128
    for g in ('B4','B7'):
        row = rows[(*STAT_KEYS[0], g, 0)]
        row.update(N='21030',corrected=row['L'])
    assert out==verify_masks(omit,rows,pairs,SYMS,21030,Compare())
    rows[(*STAT_KEYS[0],'B7',0)]['corrected']='1'
    with pytest.raises(ValueError):
        verify_masks(omit,rows,pairs,SYMS,21030,Compare())


@pytest.mark.parametrize('bad,change', [('U','1'),('D','1'),('T','0'),('winner','bad'),
                                       ('n','0'),('nmax','1'),('N','1'),('holm','1')])
def test_bad_row(bad,change):
    omit, rows, pairs = empty()
    key = (*STAT_KEYS[0],'B7',0)
    rows[key] = {**rows[key],bad:change}
    with pytest.raises(ValueError):
        verify_masks(omit,rows,pairs,SYMS,None,Compare())


def test_no_extra_results():
    pairs = {(*pair,r):{} for pair in ALL_PAIRS for r in PART}
    pair_keys(pairs)
    row = {prefix+side: '0' for prefix in ('net','X','K') for side in ('_a','_b')}
    for k in ('net','X','K'):
        row['delta_'+k]='0'
        row['pass_'+k]=''
        for grid in ('B4','B7'):
            row[k+'_'+grid+'_n'] = row[k+'_'+grid+'_nmax'] = ''
    key = ('AD','Z','R2')
    assert pair_numbers(row,key,Compare())=={}
    row['pass_X']='False'
    with pytest.raises(ValueError):
        pair_numbers(row,key,Compare())
