"""Early516 metadata only: paths, Parquet date statistics, code and hashes."""
from pathlib import Path
import hashlib,json,re
import pandas as pd
import pyarrow.parquet as pq
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[5];DOC=ROOT/'docs/plany/gibrid';H=ROOT.parent/'PhD_Vol_trading_gl3v_harj';READ={}
NAMES=('K11.Jl15','K14.L6250.J5-6-8-10-12.W62.U125')
def sha(p):
 digest=hashlib.sha256(p.read_bytes()).hexdigest();READ[str(p)]=digest;return digest

def run():
 rows=[]
 for name in NAMES:
  original=H/('data/regen/gl3v/HARJ/POD/K11' if name==NAMES[0] else 'data/regen/gl3v/HARJ/CENTR/K14')
  for h in (1,5,22):
   candidates=[(H/f'docs/plany/harj/ITOG2/ryady/HARJ_{name}_h{h}.parquet','package_full'),(H/f'docs/plany/harj/ITOG2/ryady/HARJ_{name}_T2019_h{h}.parquet','package_T2019'),(original/f'{name}.h{h}.dev.parquet','source_dev'),(original/f'{name}.h{h}.full.parquet','source_full'),(original/f'{name}.T2019_h{h}.parquet','source_T2019')]
   for path,kind in candidates:
    if not path.is_file():continue
    # Only footer/date statistics, never f/rv columns or observations.
    meta=pq.read_metadata(path);index=meta.schema.names.index('date');minimum=[];maximum=[]
    for i in range(meta.num_row_groups):
     stats=meta.row_group(i).column(index).statistics;assert stats is not None and stats.has_min_max;minimum.append(pd.Timestamp(stats.min));maximum.append(pd.Timestamp(stats.max))
    lo=min(minimum);hi=max(maximum);assert lo>=pd.Timestamp('2017-01-01') if kind.endswith(('full','dev')) else lo>=pd.Timestamp('2018-01-01')
    rows.append(dict(model=name,h=h,kind=kind,path=str(path),rows=meta.num_rows,date_min=str(lo),date_max=str(hi),early2015=False,early2016=False,contains2018_range=bool(lo<=pd.Timestamp('2018-12-31') and hi>=pd.Timestamp('2018-01-01'))))
  info=original/f'{name}.h1.dev.info.json'
  if info.exists():
   s=info.read_text();anchors=sorted(set(re.findall(r'"(20\d\d-\d\d-\d\d)"\s*:\s*\{',s)));READ[str(info)]=hashlib.sha256(s.encode()).hexdigest();assert not any(v<'2017-01-01' for v in anchors)
 for file in ['models_v2/gl3v/harj_k3/k3_spec.py','models_v2/gl3v/harj_pod/pd_spec.py','models_v2/gl3v/harj_pod/pd_dvizhok.py','models_v2/gl3v/harj_centr/ct_spec.py','models_v2/gl3v/harj_centr/ct_dvizhok.py','models_v2/gl3v/harj_itog2/i2_ryady.py']:sha(H/file)
 for file in ['ARCHIVE_G004.md','PROTOKOL_T2019_SEARCH.md','g006/checks/r2/ADMISSION.json','g006/checks/r2/PROVENANCE_INPUT.csv','g006/checks/r2/PROVENANCE_SHA.json']:sha(DOC/file)
 # R2 six source-file fingerprints stay valid; only opaque hashes are checked.
 old=json.loads((DOC/'g006/checks/r2/PROVENANCE_SHA.json').read_text())
 manifest=pd.read_csv(DOC/'krug_36/MANIFEST.csv',usecols=['path','sha256','period']);full_sha={Path(r.path).name:r.sha256 for r in manifest.loc[manifest.period.eq('full')].itertuples()}
 for name in NAMES:
  for h in (1,5,22):
   p=H/f'docs/plany/harj/ITOG2/ryady/HARJ_{name}_T2019_h{h}.parquet';assert sha(p)==old[str(p)]
   p=H/f'docs/plany/harj/ITOG2/ryady/HARJ_{name}_h{h}.parquet';assert sha(p)==full_sha[p.name]
 pd.DataFrame(rows).to_csv(HERE/'PARQUET_DATE_METADATA.csv',index=False);(HERE/'INPUT_MANIFEST.json').write_text(json.dumps(READ,indent=2,sort_keys=True)+'\n');print(json.dumps(dict(status='PASS_METADATA_ONLY',archives=len(rows),forecast_observations_read=0,new_fits=0,new_scores=0,exact_K11_K14_2015='not admitted by checked inventories',exact_K11_K14_2016='not admitted by checked inventories',T2019_val2018='offline causality previously admitted; hashes unchanged')),flush=True)
if __name__=='__main__':run()
