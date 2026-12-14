"""Only registered report corrections/counters after K456R, no new metrics."""
from pathlib import Path
import importlib.util,re
import numpy as np
import pandas as pd
spec=importlib.util.spec_from_file_location('checkedreport453',Path(__file__).with_name('otchet453_455.py'));old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
ROOT=old.ROOT

def audit():
 old.audit();old.registered_prose();text=(ROOT/'OTCHET_krugi_453_455.md').read_text()
 initial=pd.read_csv(ROOT/'initial453/krug_453/REZ.csv').set_index(['period','h','pravilo']).sort_index();current=pd.read_csv(ROOT/'krug_453/REZ.csv').set_index(['period','h','pravilo']).sort_index();pd.testing.assert_index_equal(initial.index,current.index)
 assert len(initial)==36;difference=float(abs(initial.m17-current.m17).max());assert difference<8e-16
 first=pd.read_csv(ROOT/'initial453/deep_455/JOINT.csv').set_index(['k','period','h']).sort_index();second=pd.read_csv(ROOT/'deep_455/JOINT.csv').set_index(['k','period','h']).sort_index();pd.testing.assert_index_equal(first.index,second.index);np.testing.assert_array_equal(first.isna(),second.isna())
 maximum=float(np.nanmax(abs(first.to_numpy()-second.to_numpy())));assert maximum<7e-14
 pop=old.old.read(ROOT/'POPYTKI.csv');opening=old.old.read(ROOT/'OTKRYTIYA.csv');previous=pop.loc[pop.krug.eq(461),'nomer'].max();repeat=pop.loc[pop.krug.eq(453)&pop.nomer.gt(previous)]
 assert len(repeat)==36;end=repeat.nomer.max();count=len(pop.loc[pop.nomer<=end]);o_prev=opening.loc[opening.krug.eq(461),'nomer'].max();o_repeat=opening.loc[opening.krug.eq(453)&opening.nomer.gt(o_prev)];assert len(o_repeat)==18
 end_o=o_repeat.nomer.max();last=opening.loc[opening.nomer.le(end_o)].sort_values('nomer').iloc[-1]
 counts=tuple(int(last[c]) for c in ('nakop_pary_full','nakop_pary_T2019','nakop_chisla_full','nakop_chisla_T2019'))
 assert re.search(r'После повтора\s+'+str(count)+r' попыток,\s*'+f'{counts[0]}/{counts[1]} пар, {counts[2]}/{counts[3]} чисел',text)
 prior=opening.loc[opening.nomer<=o_prev].sort_values('nomer').iloc[-1]
 assert last.nakop_pary_full==prior.nakop_pary_full and last.nakop_pary_T2019==prior.nakop_pary_T2019
 assert int(last.nakop_chisla_full-prior.nakop_chisla_full)==9 and int(last.nakop_chisla_T2019-prior.nakop_chisla_T2019)==9
 print('PASS repeat453 after461:36attempts,18opening rows,unique pairs unchanged,+9numbers per period',count,counts)
 print('PASS registered maximum changes REZ',difference,'JOINT',maximum)
if __name__=='__main__':audit()
