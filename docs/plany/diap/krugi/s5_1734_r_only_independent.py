"""Closed fixed1734 independent evaluator. No historical CLI is enabled yet.

Only canonical normalizer/descriptor metadata and bounded raw ETL may be
shared. Signals, relative row, selection, execution, growth and book own.
"""


def evaluate_synthetic_or_selected(market,description,index_bars,normalizer,dividends):
    import s5_1734_r_only_features as F
    import s5_1734_r_only_engine as E
    import s5_1734_r_only_money as M
    market=dict(market,bary={t:M.attach_dividends(b,dividends[dividends.ticker==t]) for t,b in market['bary'].items()})
    op=normalizer(description)
    if op['razmer']!=.74 or len(op.get('portfel',[]))!=20:
        raise ValueError('Only fixed1734 .74/K20 accepted')
    relative,relative_trace=F.relative_rows(market)
    children=[];paths=[]
    for override in op['portfel']:
        merged={k:v for k,v in op.items() if k not in ('portfel','razmer')}
        merged.update(override);child_op=normalizer(merged)
        answer=E.child(market,child_op,index_bars,relative if child_op.get('ryad_signala') else None)
        children.append(dict(description=child_op,answer=answer));paths.append(answer['positions'])
    result=M.weighted_children(market['bary'],paths,.74)
    result.update(children=children,relative_trace=relative_trace,raw_potential_sob=None,raw_sob_status='unavailable_public_API')
    result['irao_direct_trace']=M.irao_trace(market,result)
    return result


if __name__=='__main__':
    raise SystemExit('DENIED: independent R22 has no execution permission or historical CLI in this pure leaf')
