"""Independent 534 report tables and filtered central ledgers only."""
from pathlib import Path
import io,re
import pandas as pd
import numpy as np
ROOT=Path(__file__).resolve().parents[4]/'docs/plany/gibrid'
GOAL={'full':{1:.292,5:.469,22:.678},'T2019':{1:.207,5:.293,22:.310},'extended':{1:.292,5:.469,22:.678}}

def selected(path):
 with path.open() as f:
  header=f.readline();lines=[]
  for line in f:
   fields=line.split(',',2)
   if len(fields)>1 and fields[1]=='534':lines.append(line)
 return pd.read_csv(io.StringIO(header+''.join(lines)))

def audit():
 text=(ROOT/'krug_534/OTCHET.md').read_text();sections=dict(re.findall(r'^### (H534_P(?:5|22|63))\s*\n(.*?)(?=^### |\Z)',text,re.M|re.S));assert set(sections)=={'H534_P5','H534_P22','H534_P63'}
 scores=pd.read_csv(ROOT/'krug_534/REZ.csv').set_index(['period','h','pravilo']);bench=pd.read_csv(ROOT/'krug_534/DM_BENCHMARKS.csv');dm=pd.read_csv(ROOT/'krug_534/ZNACH.csv').set_index(['period','h','pravilo']);cells=0
 for rule,section in sections.items():
  rows=re.findall(r'^(2017–25|2019|03\.02)\s+(1|5|22)\s+([0-9.]+)\s+([0-9.]+)\s+([+−-][0-9.]+)\s+(да|нет)\s*$',section,re.M);assert len(rows)==9 and len({(r[0],r[1]) for r in rows})==9
  for period,h,target,value,delta,hit in rows:
   period={'2017–25':'full','2019':'T2019','03.02':'extended'}[period];h=int(h);g=GOAL[period][h];v=scores.loc[(period,h,rule),'m17'];assert float(target)==g and value==f'{v:.6f}' and delta.replace('−','-')==f'{v-g:+.6f}' and hit==('да' if v<=g else 'нет')
  q=bench.loc[bench.pravilo.eq(rule)&bench.benchmark.eq('harj')].set_index(['period','h']);lines=re.findall(r'^\s*(1|5|22)\s+([0-9.eE+−-]+)\s+([0-9.eE+−-]+)\s+([0-9.eE+−-]+)\s+([0-9.eE+−-]+)\s+([0-9.eE+−-]+)\s*$',section,re.M);assert len(lines)==3
  for h,*tokens in lines:
   h=int(h);full=q.loc[('full',h)];expected=[full.p2,full.p2_holm3_harj,full.p2_holm9,q.loc[('full_bez2022',h),'p2'],dm.loc[('extended',h,rule),'p2']];assert tokens==[f'{v:.4g}' for v in expected];cells+=5
 for filename in ('POPYTKI','OTKRYTIYA'):
  local=pd.read_csv(ROOT/f'krug_534/{filename}_k534.csv');central=selected(ROOT/(filename+'.csv'));assert len(local)==len(central)==(36 if filename=='POPYTKI' else 18)
  keys=['period','gorizont','pravilo'];left=local.set_index(keys).sort_index();right=central.set_index(keys).sort_index();pd.testing.assert_index_equal(left.index,right.index);assert central.krug.eq(534).all()
  if filename=='POPYTKI':np.testing.assert_allclose(left.m17,right.m17,rtol=1e-12,atol=1e-14);np.testing.assert_array_equal(left.kartochka,right.kartochka)
  else:np.testing.assert_array_equal(left.vid,right.vid)
 print('PASS534report27target/fact/delta/status rows,',cells,'p/Holm cells;central filtered36attempts/18openings identical to local;other-circle results not opened',flush=True)
if __name__=='__main__':audit()
