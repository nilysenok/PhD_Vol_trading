"""Check independent count against exact unchanged legacy functions, metadata only."""
import ast,json
from pathlib import Path
import pandas as pd
ROOT=Path('/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_trend');P=Path(__file__).parent
r=json.loads((P/'RESULT.json').read_text());main=json.loads(Path('/tmp/ROUND50_A2_ACTUAL/RESULT.json').read_text());tr=json.loads(Path('/tmp/ROUND50_PRODUCER_ACTUAL/RESULT.json').read_text())
reg=pd.read_csv(ROOT/'docs/plany/trend/cel/reestr.csv');gate=pd.read_csv(ROOT/'docs/plany/trend/cel/vorota.csv')
reg=pd.concat([reg,pd.DataFrame([{'name':main['candidate'],'sharpe':next(x['metrics']['sharpe'] for x in tr['rows'] if x['name']==main['candidate'])}])],ignore_index=True)
if len(gate)==130:gate=pd.concat([gate,pd.DataFrame([{'num':131,'s3':gate.iloc[-1].s3,'s4':main['candidate'],'S3_sharpe':main['periods']['main']['S3']['sharpe'],'S4_sharpe':main['periods']['main']['S4']['sharpe']}])],ignore_index=True)
tree=ast.parse((ROOT/'scripts/trend/cel_svod.py').read_text());nodes=[x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name in ('sign','has_dev','sign_rows')];ns={'STRATS':('S3','S4')};exec(compile(ast.Module(body=nodes,type_ignores=[]),'exact_existing_sign_functions','exec'),ns)
counts,_=ns['sign_rows'](reg,gate.to_dict('records'));assert {k:list(v) for k,v in counts.items()}==r['sign'];print('PASS: independent counts equal unchanged legacy sign_rows')
