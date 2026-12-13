"""Independent partial-unit contract, FIRST before changed producer API."""
import json,math
import numpy as np
import oracle47 as O
DECLARED=[r[0] for r in O.descriptors()]
FAMILY={r[0]:r[1] for r in O.descriptors()}
class ProtocolError(ValueError):pass

def genuine_refusal(proof):
 """Necessary blocked money inferred from own states, never the status label."""
 if proof.get('kind')=='needed_unknown_exit':
  votes=proof.get('votes',[])
  valid=all(v is None or isinstance(v,(bool,np.bool_)) for v in votes)
  return valid and proof.get('prior_live') is True and len(votes)==3 and any(v is None for v in votes) and not any(v is not None and bool(v) for v in votes)
 if proof.get('kind')=='held_cross_unit':
  p=proof.get('effective_held');left=proof.get('left_era');right=proof.get('right_era')
  return isinstance(p,(int,float)) and not isinstance(p,bool) and math.isfinite(p) and p!=0 and left in (0,1) and right in (0,1) and left!=right
 return False

def terminal_audit(events,saves,rows):
 """Validate complete48 ledger; unfinished foreign failure cannot finalize."""
 allowed=set(DECLARED);started=[];terminal={};saved={}
 for n in saves:
  if n not in allowed or n in saved:raise ProtocolError('foreign or double native save')
  saved[n]=True
 for event in events:
  n=event.get('name');kind=event.get('status')
  if n not in allowed:raise ProtocolError('foreign descriptor')
  if kind=='started':
   if n in started:raise ProtocolError('duplicate start')
   started.append(n)
  else:
   if n not in started or n in terminal:raise ProtocolError('terminal before start or duplicate')
   if kind=='completed':
    if n not in saved or not event.get('saved_before_terminal'):raise ProtocolError('completed before native save')
   elif kind=='blocked_unit':
    if n in saved or not event.get('reason') or not genuine_refusal(event.get('proof',{})):raise ProtocolError('unproved or saved unit refusal')
   else:raise ProtocolError('nonunit failure cannot be terminal unit')
   terminal[n]=kind
 if len(started)!=24 or set(started)!=allowed or len(terminal)!=24:raise ProtocolError('unfinished declared24')
 expected=[n for n in DECLARED if terminal[n]=='completed']
 if rows!=expected or set(saved)!=set(expected):raise ProtocolError('rows/native must be completed names only in declared order')
 family={f:all(terminal[n]=='completed' for n in DECLARED if FAMILY[n]==f) for f in O.SPECS}
 return dict(declared=24,started=24,completed_points=len(rows),blocked_points=24-len(rows),valid_rows=len(rows),family_complete=family,family_eligibility={f:'evaluate_old_rules' if yes else 'UNKNOWN/unit-incomplete' for f,yes in family.items()},family_K={f:'all4_old_graph' if yes else None for f,yes in family.items()},engineering_complete=True)

def make_case(blocked):
 blocked=set(blocked);events=[];saves=[];rows=[]
 for n in DECLARED:
  events.append(dict(name=n,status='started'))
  if n in blocked:
   events.append(dict(name=n,status='blocked_unit',reason='necessary own unknown hold exit',proof=dict(kind='needed_unknown_exit',prior_live=True,votes=[False,None,False])))
  else:
   saves.append(n);rows.append(n);events.append(dict(name=n,status='completed',saved_before_terminal=True))
 return events,saves,rows

def attempts_summary(lines,registry=()):
 started=set();corrupt=False
 for line in lines:
  try:
   e=json.loads(line)
   if e.get('name') not in set(DECLARED):raise ProtocolError('unknown name')
   if e.get('status')=='started':started.add(e['name'])
  except (ValueError,TypeError,AttributeError):corrupt=True
 known=started|set(registry)
 return dict(exact=None if corrupt else len(known),lower_bound=len(known))

def immutable_contract(current,expected):
 if current!=expected:raise ProtocolError('science/grid/targets/nominal/control contract changed')
