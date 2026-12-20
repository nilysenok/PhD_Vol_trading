"""Verify the stored order maps without access to financial tables or price histories."""
import json
import re
import struct
import sys

from audit_pair01 import HERE, S5_RUN, CONTROL, counts, demand, lines, object_data, read, s5_result

PREVIOUS = 'd41903660b7aa35c49c34ddcf78010ea7c696201eff0c53434ea35eb4e853540'
ACT = 'c0e221357161a98645c1b1693528fc2c776292b8439e49927eb86b7cdaeceb41'
KEY = HERE/'S5/key01'
CURRENT = HERE/'S5/key02'
RANK = HERE/'S5/rank01'


def verify_map(blob,item,prior):
    n = item['rows']
    demand(item['diagnostic']==prior and n==prior['rows'] and len(blob)==item['bytes']==12*n,
           'diagnostic binding')
    demand(prior['checked_key_duration'] and prior['checked_exact_orders'] and
           prior['boundaries_separated'] and prior['sign_changes']==prior['selected_order_delta']==0
           and 0<=prior['maximum_span']<=2e-12 and 0<=prior['maximum_error']<=2e-12,'orders')
    permutation = {}
    for key,(trade,a,b) in enumerate(struct.iter_unpack('<iii',blob)):
        demand(trade==key and 0<a<=n and 0<b<=n and a not in permutation,'identity')
        permutation[a]=b
    demand(len(set(permutation.values()))==n,'non-bijective')
    moved = sum(i!=j for i,j in permutation.items())
    demand(item['moved']==moved==prior['changed_ids'] and
           prior['decision']==('PERMUTATION' if moved else 'IDENTICAL_ORDER'),'moved')
    shifts = [abs(i-j) for i,j in permutation.items()]
    demand(max(shifts,default=0)==prior['max_shift'],'shift')
    # Each nontrivial interval closes when both sets of ranks again agree.
    difference = set()
    widths = []
    start = 1
    for i in range(1,n+1):
        j = permutation[i]
        if i!=j:
            difference.symmetric_difference_update((i,j))
        if not difference:
            if i>start:
                widths.append(i-start+1)
            start=i+1
    demand(not difference and len(widths)==prior['moved_blocks']
           and max(widths,default=0)==prior['largest_block'],'blocks')
    for p in (1,5,10):
        k = min(n,max(1,round(n*(p/100))))
        edge = prior['edges'][str(p)]
        demand(edge['cross']==0 and all((i<=k)==(j<=k) for i,j in permutation.items()),'crossing')
        for side in ('author','independent'):
            demand(edge[side]==(dict(equal=False,close=False,uncertain=False) if k<n else None),
                   'boundary')
        if p==5:
            demand(k==prior['selected'] and all(i==j for i,j in permutation.items() if i<=k),
                   'selected order')
    return moved,len(widths)


def inspect_maps(root,result,diagnostics):
    out = s5_result(result)
    links=result['links']
    demand(result['advance'] is False and set(links)==set(diagnostics)==
           set(result['books'])|{'REF118','size_author','size_independent'},'map set')
    demand({p.name for p in root.iterdir()}=={k+'.i32' for k in links},'map files')
    moved = blocks = changed = rows = 0
    for book,item in links.items():
        blob = read(root/(book+'.i32'),item['sha256'])
        prior=diagnostics[book]
        diff,parts=verify_map(blob,item,prior)
        if book in result['books']:
            demand(result['books'][book]==dict(trades=item['rows'],removed=prior['selected']),'inventory')
        else:
            demand(item['rows']==result['execution']['buys'] and not diff,'REF')
        rows+=item['rows']
        moved+=diff
        blocks+=parts
        changed+=bool(diff)
    demand(result['strict_order']==('FAIL' if moved else 'PASS'),'ordinal comparison')
    return dict(out,maps=len(links),rows=rows,moved=moved,blocks=blocks,changed=changed,
                strict_order=result['strict_order'],advance=False)


def audit(pin):
    pubs,counters=counts('S5')
    act=object_data(read(CURRENT/'act02.json',ACT))
    original=object_data(read(KEY/'act01.json',PREVIOUS))
    a,b=lines(read(KEY/'supplement01.jsonl',act['failure']))
    demand(a['pin']==PREVIOUS and a['approval']==original and b['event']=='ERROR' and
           b['reason']=='JSONDecodeError' and a['calls']==b['calls']==0,'first attempt')
    start,case,end=lines(read(CURRENT/'supplement02.jsonl',pin))
    demand([r['event'] for r in (start,case,end)]==['START','CASE','SUCCESS'] and
           all(r['calls']==0 for r in (act,start,case,end)) and case['mode']=='R' and
           end['advance'] is False and 0<end['charged']<=16*1024**2,'scope')
    demand(start['approval']==act and start['pin']==ACT and act['decision']=='GO'
           and start['code']==act['code'] and start['proof']==act['proof']
           and act['runs']=={p['role']:p['receipt'] for p in pubs},'grant')
    for path,sha in act['code'].items():
        read(HERE/'S5'/path,sha)
    read(HERE/'S501_COUNT_01.json',act['counts'])
    first,last=lines(read(S5_RUN/'S501_pair_01.jsonl',act['pair']))
    demand(first['status']=='START' and last['status']=='ERROR' and first['calls']==0
           and set(last)=={'reason','status','time'}
           and first['grants']==[p['grant'] for p in pubs] and first['proof']==act['proof']
           and 'best5_ranking.barov' in last['reason'],'prior failure')
    before,done=lines(read(RANK/'diag01.jsonl',act['diag']))
    demand(before['event']=='START' and done['event']=='COMPLETE' and not done['blocked']
           and before['calls']==done['calls']==0 and all(before[k]==act[k] for k in
           ('pair','counts','runs','proof')),'diagnostic')
    result=case['result']
    prior=lines(read(HERE/'S5/pair05_01.jsonl',CONTROL))[-1]['result']
    demand(prior['hashes']==result['roles'] and all(len(p)==17 for p in prior['hashes'].values())
           and prior['ref']==dict(**result['ref'],**result['execution']),'control')
    report=inspect_maps(S5_RUN/'key05_supplement_02/R',result,done['items'])
    demand(report['strict_order']=='FAIL' and counters==dict(S5=9499,S6=11109,N=20608),'scope drift')
    return dict(report,counters=counters,calls=0)


if __name__=='__main__':
    pin,=sys.argv[1:]
    demand(re.fullmatch('[0-9a-f]{64}',pin),'SHA')
    print(json.dumps(audit(pin),sort_keys=True))
