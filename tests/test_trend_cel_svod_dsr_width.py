"""Pure renderer regression: prepared DSR input, no market or RF computation."""
import sys,copy
from pathlib import Path
ROOT=Path('/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_trend')
sys.path[:0]=[str(ROOT/'scripts/trend')]
import pandas as pd
import pytest
import cel_svod as SV


def old_dsr_line(s,n,d):
    return (f"{s:>4} {n:>6} {d['sharpe']:.3f} {d['T']:>5} {d['skew']:.2f} {d['kurt']:>6.2f} {d['var']:.4f} {d['sr0']:.3f} {d['dsr']:.4f}"
            if d else f"{s:>4} {n:>6}  DSR не определён (знаменатель ≤ 0)")


def payload(large=True):
    a=dict(sharpe=311.732 if large else .987,T=1067,skew=-1.41,kurt=6.9,
           var=8092.0197 if large else .1234,sr0=234.118 if large else 1.234,dsr=1.)
    b={**a,'sr0':316.974 if large else 1.456,'dsr':.3295}
    return [('S3',123,a),('S3',2660,b),('S4',123,copy.deepcopy(a)),('S4',2660,copy.deepcopy(b))]


def render(monkeypatch,values):
    names=('synthetic_S3','synthetic_S4')
    registry=pd.DataFrame({'name':names,'sharpe':[1.,1.],'krug':[1,1]})
    row=dict(num='123',time='2026-12-11 00:00:00',s3=names[0],s4=names[1],mera_pair='0',planka='5')
    for strat in ('S3','S4'):
        row.update({strat+'_'+k:str(v) for k,v in dict(sharpe=311.732,ret=1067.,expo=95.6,tpy=8.8,dd=-1.1,wr=66.3,
                         lag_sharpe=0,lag_ret=0,lag_dd=0,lag_wr=0).items()})
    monkeypatch.setattr(SV,'dsr_rows',lambda *a:(123,values))
    return SV.build_svod(registry,[row],[],lambda row:pytest.fail('No market/series loader allowed'),None)


def test_observed_large_dsr_fields_wrap_without_rounding_or_clamping_payload(monkeypatch):
    values=payload();before=copy.deepcopy(values)
    text,metadata,_=render(monkeypatch,values)
    assert values==before and metadata['dsr']==before
    assert all(len(line)<=60 for line in SV.fenced_lines(text))
    section=text.split('## Число 2.')[1].split('## Число 3.')[0]
    for value in ('311.732','1067','-1.41','6.90','8092.0197','234.118','316.974','1.0000','0.3295'):
        assert value in section,value


def test_ordinary_dsr_rows_remain_byte_exact(monkeypatch):
    values=payload(False)
    text,metadata,_=render(monkeypatch,values)
    lines=SV.fenced_lines(text)
    assert all(old_dsr_line(*v) in lines for v in values)
    assert metadata['dsr']==values and all(len(line)<=60 for line in lines)


def test_dsr_block_lossless_reconstructs_both_identities_and_none():
    for s,n,d in payload()+payload(False)+[('S4',2660,None)]:
        lines=SV.dsr_block(s,n,d)
        assert lines and all(isinstance(x,str) and len(x)<=60 for x in lines)
        assert ' '.join(' '.join(lines).split())==' '.join(old_dsr_line(s,n,d).split())
        if len(old_dsr_line(s,n,d))<=60:assert lines==[old_dsr_line(s,n,d)]


def test_old_single_line_formatter_mutation_is_caught_by_observed_case(monkeypatch):
    def old(s,n,d):return [old_dsr_line(s,n,d)]
    monkeypatch.setattr(SV,'dsr_block',old)
    with pytest.raises(AssertionError):
        test_observed_large_dsr_fields_wrap_without_rounding_or_clamping_payload(monkeypatch)


def old_both(dsr,ref):
    out=[];seen=set()
    for (s,n,d),(s2,n2,r) in zip(dsr,ref):
        assert (s,n)==(s2,n2)
        if d and s not in seen:
            seen.add(s);out.append(f"{s}: Шарп {d['sharpe']:.3f} T {d['T']} g3 {d['skew']:.2f} g4 {d['kurt']:.2f}")
    out.append('стр      N  дисп.о SR0.о  DSR.о  дисп.т SR0.т  DSR.т')
    for (s,n,d),(_,_,r) in zip(dsr,ref):
        cell=lambda x:f"{x['var']:.4f} {x['sr0']:.3f} {x['dsr']:.4f}" if x else 'не определён'
        out.append(f"{s:>3} {n:>6}  {cell(d)}  {cell(r)}")
    return out


def test_calendar_and_itog_dsr_renderers_reconstruct_old_formatted_numbers():
    import cel_svodk as K
    import cel_itog3_doc2 as I
    for large in (False,True):
        values=payload(large);ref=copy.deepcopy(values);ref[0][2]['var']=-8092.0197 if large else .2
        for actual,expected in [(K.dsr_lines(values),[' стр      N  Шарп     T  g3     g4    дисп.  SR0   DSR']+[old_dsr_line(*x) for x in values]),
                                (I.dsr_both(values,ref),old_both(values,ref))]:
            assert all(len(line)<=60 for line in actual)
            assert ' '.join(' '.join(actual).split())==' '.join(' '.join(expected).split())
            if all(len(x)<=60 for x in expected):assert actual==expected


def test_negative_and_nonfinite_display_inputs_preserve_existing_formatter_semantics():
    for value in (-311.732,float('nan'),float('inf'),float('-inf')):
        d=payload()[0][2].copy();d.update(sharpe=value,var=value,sr0=value,dsr=value)
        lines=SV.dsr_block('S4',2660,d)
        assert all(len(x)<=60 for x in lines)
        assert ' '.join(' '.join(lines).split())==' '.join(old_dsr_line('S4',2660,d).split())
