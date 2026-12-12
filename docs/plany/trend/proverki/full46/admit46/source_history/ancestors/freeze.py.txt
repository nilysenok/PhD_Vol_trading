"""Metadata-only freeze AFTER completed run24; never reads market parquet."""
import argparse,hashlib,json
from pathlib import Path
HERE=Path(__file__).resolve().parent
ROOT=Path('/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_trend')
RUN=Path('/tmp/trend45_run')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 p=argparse.ArgumentParser();p.add_argument('--go',action='store_true');a=p.parse_args()
 if not a.go:raise PermissionError('parent metadata freeze GO required')
 terminal=json.loads((RUN/'terminal_state.json').read_text());result=json.loads((RUN/'result.json').read_text())
 assert terminal['completed'] and terminal['frozen_before_after_exact'] and terminal['stage']=='run24'
 assert result['rows']==24 and result['cap45']==123 and result['unit_policy']=='44.1-pairwise-used-scalar-v1'
 paths=list((ROOT/'scripts/trend').glob('*.py'))+list(HERE.glob('*.py'))
 paths += list((Path('/tmp/trend45_impl')/'scripts/trend').glob('*.py'))
 paths += [RUN/'terminal_state.json',RUN/'result.json',ROOT/'docs/plany/trend/cel/reestr.csv',ROOT/'docs/plany/trend/cel/vorota.csv',RUN/'docs/plany/trend/cel/reestr.csv',RUN/'docs/plany/trend/cel/selection45.csv',RUN/'docs/plany/trend/cel/control45.json',RUN/'docs/plany/trend/cel/attempts45.jsonl',Path('/tmp/trend43_precount/result/result.json')]
 # Saved45 outputs are bounded development only; never pin/read market files.
 paths += list((RUN/'docs/plany/trend/cel').glob('*/daily.parquet'))
 dest=HERE/'PINS.json'
 assert not dest.exists(),'freeze is exclusive, cannot replace prior admission proof'
 data={'status':'metadata freeze only','historical_cap':123,'files':{str(p):sha(p) for p in paths}}
 with dest.open('x') as out:out.write(json.dumps(data,indent=2)+'\n')
 print('metadata-only freeze',sha(dest))
if __name__=='__main__':main()
