# C110 saved R report gates before work

Ownership only krugi/c110_report.md, c110_evidence.json,
state/c110_report_GATES.md. No source/core/code/test writes,
commits, raw market reads, V, new fit/backtest/financial calculation.
Only sealed R110 author/independent outputs and root saved logs/
comparison JSON. Four passes before handoff; report table width<=60.

G1 CHECK: sealed lifecycle/manifests/result/provenance and comparison.
EXPECT: BOTH8SUCCESS/14views, root saved verify PASS, exact source
SHA/status/frame/units/control descriptors, no historical rerun.
EVIDENCE: sealed author/independent each8SUCCESS/0failed/14views;
ROOT collected sessions72717/85332/95051 exit0. Last saved JSON
PASS: author14/254tables, OWN14/266tables; comparison238arrays/
14views, max_abs_error7.105427357601002e-15, historical_reruns0.
All48 evidence file SHA references matched in saved-report-only
check; no new RUN/selfverify/model/financial engine invoked.

G2 CHECK: saved Jan model_states and per-centre mode metadata.
EXPECT: four learned centres alwaysN<1000/COLD_B0, no trained
scientific heads in actualR; M3deterministic. Fake42heads separate.
EVIDENCE: all28 actual Jan model rows across fourcentres/role
COLD_TRAIN, supportS5[60,195,350,469,583,730,875],
S6[66,193,333,462,579,719,852]. Executed learned modes exclusively
COLD_B0 (920S5/823S6 each), M3DETERMINISTIC920/823. Bothroles
agree; actual trained_scientific_heads0 in durable compareJSON.
42 prior fakeheads explicitly identified as synthetic, not actualR.

G3 CHECK: six-centre report against saved metrics/conditions.
EXPECT: all6 main metrics,4deficits/measure,7years/R1/R2/W5,
primary conditions, honest all6fail; own controls identified from
sealed descriptors and not conflated with research reference base.
EVIDENCE: saved-report-only assertions PASS for6centre rows,
8controlviewrows, sixmain/fourdeficits/mera/year7/R1R2/W5/flags.
Allsix primaryflags FAIL; W5 false in allsix, S6M/D alsofalse.
Full unrounded metrics and descriptors copied from sealed manifests
for bothroles. PrimaryS5legacycontrol Sh2.0954270854541934,
DD-10.44433826179845 distinguished from research2.73/-3.26.
Mera/deficits displayed as100*savedfraction; no changed metric.

G4 CHECK: four passes, exact evidence provenance, report width<=60.
EXPECT: author/root role evidence attributed,16financialcallbacks/
8perstrategy acrossroles; no new strategies/metrics/V or gate changes.
EVIDENCE:10codeblock tables, report214lines, maxline56<=60;
modecounts/Jan-pool equality and all48sourceSHA links PASS.
Fourpasses:1fullsavedcopy,2expertread/cold+units+controlidentity,
3defectsearch fixed W5public-Echild-reference wording,4exact
saved-to-report/mode/Jan-pool reread without policy/fit/R repeats.
16financialcallbacks total,8perstrategy acrossroles; V0.
No tests/source/core/input artifacts changed; root commits.

## Pre-archive output provenance (historical)

report SHA9e952a5da14efadf605e277cb2dd115f6442aac84cee45e4e34ad8b33480415f
evidence SHAd974181eace5ce29113ffe6a4bec1acde8b08c0a1fdb9b0505e197dd8b7e3403
Comparison source: data/run/diap_c110_saved_comparison_01.json.
Log full paths/SHA and exitcode attribution preserved in evidence;
At that checkpoint /tmp archival was still pending; fulfilled below.
The report check only formats/compares saved scalars/flags/metadata,
hashes allowed source files and checks width; it is not a backtest.

Initial report G1–G4 CLOSED4/4. No reporting deviations; source policies,
financial goals, fixed minN1000 and admission gates unchanged.
Cold-only activation and shared legacy control boundary are explicit
limitations, not a basis for a posthoc support/gate change.

## Durable saved-log archival continuation: gates before copies

Additional ownership only new state/c110_saved_* files and existing
report/evidence/this GATES. Original sealed OUT and /tmp logs readonly.
No code/source/count/fit/R/financial calculation or commit.

G5 CHECK: four original byte streams archived once with SHA manifest.
EXPECT: full author/OWN verify logs, comparison log and durable
comparison JSON copied byte-exact; original paths retained.
EVIDENCE: full4bytecopies written once with exclusive creation,
flushed/fsync; all four originals and copies byte-identical.
Author46768bytes/205lines; OWN1006bytes; comparisonlog371bytes;
comparisonJSON371bytes. Exact source paths preserved in manifest
and evidence, not silently redirected/lost. Original OUT unchanged.

G6 CHECK: archive manifest/evidence source SHA/status/report width.
EXPECT: archive self-check independent of /tmp survival, preserved
PASS JSON/source SHA and report lines<=60; no original OUT edits.
EVIDENCE: executed exact metadata-only command below, exit0:
PASS saved bytes / all evidence SHA / original+durable paths /
saved PASS status / report width<=60. Current report215lines,
maxline56. No pipeline imports/financial reductions/model/R calls.

## Current durable archive and output SHA

CURRENT G1–G6 CLOSED6/6; only archival/report metadata changed.
Report SHA06bdb0a711d99effbaff2e572201b716dac2c2805bbf3756c8d9b3b5b800bf58
Evidence SHA8d63e71d8886fc3b5f02903525b66db1e99d220600606a61a7c4d40d3d4905aa
Archive manifest:
state/c110_saved_manifest.json
SHAbd5ea392eb0826ffec50b697f5b40715c3da3e406b58a1d30a2be0680b830584
New complete copied files (all under state/):
c110_saved_author_verify.log
c110_saved_independent_verify.log
c110_saved_comparison.log
c110_saved_comparison.json
No truncation/filtering of log bytes, no original OUT edits, no
new counts/R/fit/strategy/checker/selfverify reruns, no commits.
SHA/checks here concern archival and saved prose evidence only.

## Exact ROOT metadata self-check from gl3-v-diap worktree

Original-file equality is checked if still present. The archive is
self-contained after /tmp expiry: all durable SHA/status checks
remain mandatory even when an original log is absent.

```sh
python3 - <<'PY'
import hashlib,json
from pathlib import Path
base=Path('docs/plany/diap')
e=json.loads((base/'krugi/c110_evidence.json').read_text())
m=json.loads((base/'state/c110_saved_manifest.json').read_text())

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def saved_json(p):
 return json.loads(next(s for s in reversed(Path(p).read_text().splitlines()) if s.startswith('{')))
def refs(v):
 if isinstance(v,dict):
  if 'path' in v and 'sha256' in v:assert sha(v['path'])==v['sha256'],v['path']
  for x in v.values():refs(x)
 elif isinstance(v,list):
  for x in v:refs(x)
refs(e)
assert m['schema']=='C110_SAVED_BYTE_ARCHIVE_V1' and len(m['copies'])==4
for r in m['copies']:
 p=Path(r['path']);data=p.read_bytes();assert len(data)==r['bytes'] and sha(p)==r['sha256']
 assert saved_json(p)['status']==r['status']=='PASS'
 original=Path(r['original_path'])
 if original.exists():assert original.read_bytes()==data
for role,kind in [('author','author_verify'),('independent','independent_verify'),('comparison','comparison_log')]:
 a=e['saved_logs'][role];r=next(x for x in m['copies'] if x['kind']==kind)
 assert all(a[k]==r[k] for k in ('path','original_path','sha256'))
 assert saved_json(a['path'])==a['saved_result']
r=next(x for x in m['copies'] if x['kind']=='comparison_json')
assert all(e['comparison'][k]==r[k] for k in ('path','original_path','sha256'))
assert saved_json(r['path'])==e['comparison']['result']==e['saved_logs']['comparison']['saved_result']
for role in e['roles'].values():
 for callback in role['callbacks'].values():
  original=json.loads(Path(callback['manifest']['path']).read_text())
  for view,v in callback['views'].items():assert v['metrics']==original['views'][view]['metrics']
report=(base/'krugi/c110_report.md').read_text();assert max(map(len,report.splitlines()))<=60
print('PASS saved bytes / all evidence SHA / original+durable paths / saved PASS status / report width<=60')
print('report_sha256',sha(base/'krugi/c110_report.md'))
print('evidence_sha256',sha(base/'krugi/c110_evidence.json'))
PY
```
