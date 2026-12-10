"""Known S5 views only. Does not fabricate or recompute missing metrics."""
import ast
import csv
import itertools
from pathlib import Path
import argparse
parser = argparse.ArgumentParser()
parser.add_argument('--out',required=True)
args = parser.parse_args()
source = Path(__file__).parent / 'original_S5/c111s5_csv.py'
for node in ast.parse(source.read_text()).body:
    if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='OPIS' for t in node.targets):
        descriptions=ast.literal_eval(node.value)
assert len(descriptions)==10
rows=['учёт подтверждённого просмотра, метрики не восстановлены: '+v for v in descriptions.values()]
for fo,ro,vv in itertools.product((1.5,2.0,2.5),(1.0,1.5,2.0),('13:20','13:30','13:40')):
    rows.append(f'консервативный учёт подлинной сетки C111s5_s2: filtr_obem={fo};rost_pct={ro};выход={vv};метрики не восстановлены' + (';эта строка — повтор основного просмотра' if (fo,ro,vv)==(2.0,1.5,'13:30') else ''))
rows.append('подтверждённый просмотр C111s5_s3: честный выбор27точек на прошлыхгодах,склейка2018–2021;метрики не восстановлены')
assert len(rows)==38
with Path(args.out).open('w',newline='') as f:
    w=csv.writer(f)
    w.writerow(['n','opisanie_ili_pravilo','R_sharpe_ew','R1_sharpe_ew','R2_sharpe_ew','R_dohodnost_pct','R_prosadka_pct','R_dolya_pribylnyh_dnej_pct'])
    for i,desc in enumerate(rows,1):w.writerow([i,desc]+['']*6)
print('38 confirmed views; missing metrics empty')
