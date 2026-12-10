"""Expand authentic SETKA parameters without inventing missing metrics."""
import argparse
import ast
import csv
import itertools
from pathlib import Path
parser=argparse.ArgumentParser();parser.add_argument('--out',required=True);args=parser.parse_args()
source=Path(__file__).parent/'original_S6/c111s6_s3.py'
tree=ast.parse(source.read_text())
node=next(n for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='SETKA' for t in n.targets))
# Accept only exact list(itertools.product(literal tuple,...)), not arbitrary eval.
assert isinstance(node.value,ast.Call) and isinstance(node.value.func,ast.Name) and node.value.func.id=='list'
product=node.value.args[0]
assert isinstance(product,ast.Call) and isinstance(product.func,ast.Attribute) and product.func.attr=='product'
values=[ast.literal_eval(x) for x in product.args]
grid=list(itertools.product(*values));assert len(grid)==27
with Path(args.out).open('w',newline='') as f:
 w=csv.writer(f);w.writerow(['n','opisanie_ili_pravilo','R_sharpe_ew','R1_sharpe_ew','R2_sharpe_ew','R_dohodnost_pct','R_prosadka_pct','R_dolya_pribylnyh_dnej_pct'])
 for i,(atr,vol,top) in enumerate(grid,1):
  desc=f'допучёт конфигурации из агрегата C111s6_s3 С+В: otkl_atr={atr};filtr_obem={vol};top_n={top};метрики не восстановлены;включённые в23строки частично повторяются,N консервативный'
  w.writerow([i,desc]+['']*6)
print('27 authentic grid configurations; conservative N, no metrics')
