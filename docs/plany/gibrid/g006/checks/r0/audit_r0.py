"""Independent R0 identity/path audit. Metadata projections only; no panels."""
from pathlib import Path
import ast,csv,hashlib,json,re,subprocess
import pandas as pd
ROOT=Path(__file__).resolve().parents[6];DOC=ROOT/'docs/plany/gibrid';HERE=Path(__file__).resolve().parent;SRC=ROOT/'models_v2/gl3v/gibrid'
READ={}
def sha(p):
 assert not p.is_symlink();p=p.resolve();assert p.is_relative_to(ROOT) and '.claude' not in p.parts;b=p.read_bytes();s=hashlib.sha256(b).hexdigest();READ[str(p.relative_to(ROOT))]=s;return s

def audit():
 assert ROOT.name=='PhD_Vol_trading_gl3v_gibrid';assert subprocess.check_output(['git','branch','--show-current'],cwd=ROOT,text=True).strip()=='gl3-v-gibrid'
 # Independent roster from attempts and openings, not from author inventory generator.
 attempts=pd.read_csv(DOC/'POPYTKI.csv',usecols=['krug','pravilo','kartochka']);opened=pd.read_csv(DOC/'OTKRYTIYA.csv',usecols=['krug','pravilo']);expected={(n,f'H{n}_P{k}') for n in range(150,501) for k in (5,22,63)}
 def roster(p):
  p=p.loc[p.krug.between(150,500)];return {(int(n),s) for n,s in p[['krug','pravilo']].itertuples(index=False,name=None) if re.fullmatch(r'H\d+_P(?:5|22|63)',str(s))}
 assert roster(attempts)==expected and roster(opened)==expected
 for label,frame in [('POPYTKI',attempts),('OTKRYTIYA',opened)]:
  rows=frame.loc[frame.krug.between(150,500)].sort_values(list(frame.columns)).to_csv(index=False).encode();READ[label+'#metadata_projection150_500']=hashlib.sha256(rows).hexdigest()
 projection=pd.read_csv(DOC/'review_500/arch/long.csv',usecols=['n','pravilo']);assert {(int(n),s) for n,s in projection.itertuples(index=False,name=None)}==expected
 READ['long.csv#distinct(n,pravilo)']=hashlib.sha256(projection.drop_duplicates().sort_values(['n','pravilo']).to_csv(index=False).encode()).hexdigest()
 inv=pd.read_csv(DOC/'g006/reserve/inventory.csv',keep_default_na=False);assert len(inv)==1053 and not inv.duplicated(['n','pravilo']).any();assert {(int(n),s) for n,s in inv[['n','pravilo']].itertuples(index=False,name=None)}==expected
 assert set(inv.status)=={'research_replay'} and set(inv.early_oos)=={'unverified'} and set(inv.ensemble)=={'closed'}
 assert set(inv.columns)=={'n','pravilo','family','imports','loader_path','entry','status','early_oos','ensemble','module','module_sha256','card','card_sha256','amendment','amendment_sha256','verdict_link','verdict_link_sha256'}
 verified=set();graph=[]
 for n in range(150,501):
  rows=inv.loc[inv.n.eq(n)];g=3*(n//3);family=f'krug{g}_{g+2}';assert set(rows.family)=={family};assert set(rows.module)=={f'models_v2/gl3v/gibrid/{family}.py'};assert set(rows.card)=={f'docs/plany/gibrid/kartochki/K{g+3}_{g+5}_krugi{g}_{g+2}.md'}
  row=rows.iloc[0];assert row.entry==('inputs150' if n<156 else 'panel152')
  for field in ('module','card','amendment','verdict_link'):
   assert rows[field].nunique()==1 and rows[field+'_sha256'].nunique()==1
   if row[field]:
    p=ROOT/row[field];assert p.is_file();assert sha(p)==row[field+'_sha256'];verified.add(row[field])
   else:assert row[field+'_sha256']==''
  text=(ROOT/row.module).read_text();tree=ast.parse(text);imports=sorted({x.module for x in ast.walk(tree) if isinstance(x,ast.ImportFrom) and x.level==1 and x.module and (SRC/(x.module+'.py')).is_file()});assert row.imports=='|'.join(imports)
  for link in row.loader_path.split('>'):
   module=link.split('.')[0];assert (SRC/(module+'.py')).is_file()
  terminal=row.loader_path.split('>')[-1]
  if n>=156:
   mod,symbol=terminal.split('.');assert symbol=='source';t=ast.parse((SRC/(mod+'.py')).read_text());nodes=[x for x in t.body if isinstance(x,ast.FunctionDef) and x.name=='source'];assert len(nodes)==1;assert 'H152_P22_' in ast.get_source_segment((SRC/(mod+'.py')).read_text(),nodes[0]);assert mod in ('krug156_158','krug159_161')
  verdict=(ROOT/row.verdict_link).open().readline().strip();assert verdict.startswith('#') and len(verdict)>2,(n,row.verdict_link,verdict)
  graph.append(dict(n=n,family=family,imports=row.imports,loader_path=row.loader_path,entry=row.entry,verdict_header=verdict))
 # Repeat-card tokens are reconstructed independently from registry metadata.
 amended=attempts.loc[attempts.krug.between(150,500)&attempts.kartochka.str.fullmatch(r'K\d+R',na=False),['krug','kartochka']].drop_duplicates();assert set(amended.krug)=={407,421,439,453,499,500}
 for n,token in amended.itertuples(index=False,name=None):
  row=inv.loc[inv.n.eq(n)].iloc[0];stem=Path(row.amendment).stem;tokens={'K'+v for v in re.findall(r'(?:^|_)(?:K)?(\d+R)(?=_|$)',stem)};assert token in tokens,(n,token,stem)
 assert inv.loc[~inv.n.isin(amended.krug),'amendment'].eq('').all()
 # Metadata provenance content hashes; never hash/parse forecast panels.
 for f in ['g006/reserve/R0.md','g006/reserve/inventory.csv','g006/reserve/inventory.py','g006/reserve/R0_FINDINGS.md']:sha(DOC/f)
 pd.DataFrame(graph).to_csv(HERE/'STATIC_ENTRIES.csv',index=False)
 result=dict(status='PASS',identifiers=len(expected),rounds=351,families=inv.family.nunique(),unique_artifact_paths=len(verified),all_admissions='closed',repeat_rounds=sorted(map(int,amended.krug.unique())),git_head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),metadata_only=True,forecast_panel_reads=0,new_scores=0)
 (HERE/'INPUT_MANIFEST.json').write_text(json.dumps(READ,indent=2,sort_keys=True)+'\n');(HERE/'CHECK.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)
if __name__=='__main__':audit()
