"""Independent annual839 attribution; all arrays supplied after future quality release."""
import numpy as np
import pandas as pd
from .deep_check_math import contrast,profile_contrast,concentration
from .deep_check_parameters import components
from .deep_check_blocks import append
REFS=('XP','T0','C_J','L_J','D','R','F835','V837','N838','A838','K838','C','I','K')


def outer_tables(a,y,refs,targets,ok,w,key,tables):
    parent=refs['L_J'];rho=np.ones_like(y);rho[ok]=y[ok]/parent[ok]
    for candidate,control in [('I','C')]+[('S',r) for r in REFS]:
        pair=candidate+'_minus_'+control
        value,cells=contrast(y,refs[control],refs[candidate],w,ok)
        gains=cells.sum(0)
        append(tables,'direction_cost',key,pair=pair,positive_names=int((gains>0).sum()),**value)
        for i,name in enumerate(a['names']):
            append(tables,'name_gain',key,pair=pair,ticker=str(name),gain=float(gains[i]),assessed_rows=int(ok[:,i].sum()),positive=int(gains[i]>0))
        for grouping,groups in [('s',np.broadcast_to(a['query_s'][:,None],y.shape)),('v',targets)]:
            total=dict(ordinary=0.,profile=0.,scale=0.)
            for group in np.unique(groups[ok]):
                values=profile_contrast(y,refs[control],refs[candidate],w,ok&(groups==group))
                append(tables,'profile_days',key,pair=pair,grouping=grouping,group=str(group),**values)
                for field in total:total[field]+=values[field]
            append(tables,'profile_totals',key,pair=pair,grouping=grouping,**total)
        if candidate!='S':continue
        append(tables,'concentration',key,control=control,**concentration(cells))
        daily=cells.sum(1)
        for vintage in np.unique(a['query_source_vintage']):
            take=a['query_source_vintage']==vintage
            append(tables,'source_state',key,control=control,vintage=str(vintage),issued_origins=int(take.sum()),assessed_rows=int(ok[take].sum()),gain=float(cells[take].sum()))
        # Match the registered stable tabular tie convention, without selecting event windows.
        frame=pd.DataFrame(dict(position=np.arange(len(daily)),gain=daily))
        for tail,ascending in [('best',False),('worst',True)]:
            for rank,row in enumerate(frame.sort_values('gain',ascending=ascending).head(5).itertuples(),1):
                t=int(row.position);known=targets[t][~np.isnat(targets[t])]
                values,count=np.unique(known,return_counts=True);best=int(count.argmax()) if len(count) else None
                append(tables,'daily_extremes',key,control=control,tail=tail,rank=rank,date=str(a['query_s'][t]),gain=float(row.gain),
                    source_vintage=str(a['query_source_vintage'][t]),target_mode=str(values[best]) if best is not None else '',
                    target_mode_names=int(count[best]) if best is not None else 0,target_unique_dates=len(values),target_known_names=len(known))
                for i,name in enumerate(a['names']):
                    append(tables,'target_extremes',key,control=control,tail=tail,rank=rank,origin=str(a['query_s'][t]),
                        ticker=str(name),target=str(targets[t,i]),target_known=int(not np.isnat(targets[t,i])))
    for rule in ('I','S','K'):
        fields=components(a,rule);b=np.log(refs[rule]/parent)
        fields['cap']=b-sum(fields.values())
        gains={k+'_linear_gain':float(np.sum(w[ok]*(rho[ok]-1)*v[ok])) for k,v in fields.items()}
        value,_=contrast(y,parent,refs[rule],w,ok)
        np.testing.assert_allclose(sum(gains.values()),value['linear_gain'],atol=1.e-11,rtol=0)
        append(tables,'component_gain',key,rule=rule,**gains,**value)
    row={r:float(np.sum(w[ok]*(y[ok]/refs[r][ok]-np.log(y[ok]/refs[r][ok])-1))) for r in ('S','L_J','C','I','K','V837','F835')}
    append(tables,'summary',key,**row)
