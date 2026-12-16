"""Own-LJ annual/quarter driver. Reader and final candidate adapters are external."""
import numpy as np
import pandas as pd
from .own_lj_prod_bank import TeacherBank
from .own_lj_prod_model import FrozenLJ


def schedule(branch):
    if branch=='full':last_teacher,validation,last_outer=2015,2016,2025
    elif branch=='T2019':last_teacher,validation,last_outer=2017,2018,2019
    else:raise ValueError('branch')
    quarters=list(pd.period_range('2015Q1',f'{last_teacher}Q4',freq='Q'))
    return [(str(q),'teacher') for q in quarters]+[(str(validation),'validation')]+[
        (str(y),'outer') for y in range(validation+1,last_outer+1)]


def run_backbone(branch,names,provider,sink,blocks=None):
    """Produce own L_J only; this does not implement a qualified final learner.

    provider.past(s): raw observations strictly before s; provider.origins(q):
    exogenous query calendar; provider.receipts(q, requests, receipt_cut):
    actually available Y/v/received_at, keyed by (h,origin). No losses.
    """
    bank=TeacherBank(branch,names)
    plan=schedule(branch)
    if blocks is not None:
        # Pure synthetic callers can explicitly shorten the same prefix.
        if list(blocks)!=plan[:len(blocks)]:raise ValueError('schedule prefix')
        plan=list(blocks)
    journal=[]
    for block,phase in plan:
        period=pd.Period(block,freq='Q' if 'Q' in block else 'Y')
        cut=np.datetime64(period.start_time,'D')
        model=FrozenLJ(branch,provider.past(cut),bank,cut)
        quarters=[period] if 'Q' in block else list(pd.period_range(
            f'{period.year}Q1',f'{period.year}Q4',freq='Q'))
        for quarter in quarters:
            origins=np.asarray(provider.origins(str(quarter)),dtype='datetime64[D]')
            if origins.ndim!=1 or (np.diff(origins)<=np.timedelta64(0,'D')).any():raise ValueError('calendar')
            start,end=np.datetime64(quarter.start_time,'D'),np.datetime64(quarter.end_time,'D')
            if ((origins<start)|(origins>end)).any():raise ValueError('query outside block')
            requests=[]
            for origin in origins:
                for issued in model.issue(provider.past(origin),origin,block):
                    key=bank.record(issued)
                    requests.append(dict(key=key,h=key[0],origin=key[1],names=list(names)))
                    sink(issued,phase)  # Sink receives forecasts before any corresponding labels.
            receipt_cut=end+np.timedelta64(1,'D')
            receipts=provider.receipts(str(quarter),requests,receipt_cut)
            bank.close_quarter(str(quarter),receipts,receipt_cut)
        journal.append(dict(block=block,phase=phase,model_cut=str(cut),
                            state_parameter_cut=str(model.state.cut)))
    return bank,journal
