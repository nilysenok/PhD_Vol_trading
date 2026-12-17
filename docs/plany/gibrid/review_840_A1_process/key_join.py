"""Independent fake key projection comparison; RV quality never chooses keys."""
from hashlib import sha256
import pandas as pd
from models_v2.gl3v.gibrid import a1_native840 as N


def run():
    frame=pd.DataFrame([dict(date=pd.Timestamp(d),ticker=name,rv=0) for d in ('2014-06-09','2014-06-10') for name in N.NAMES])
    lines=sorted((str(x.date.date()),x.ticker) for x in frame.itertuples(index=False))
    sha=sha256(''.join(d+','+n+'\n' for d,n in lines).encode()).hexdigest()
    permit=dict(keys_prefixes={'full':dict(rows=len(lines),keys_sha256=sha)})
    N.compare_frame_keys(frame,'full',permit)
    changed=frame.copy();changed['rv']=float('nan');N.compare_frame_keys(changed,'full',permit)
    for wrong in (frame.iloc[:-1],pd.concat([frame,frame.iloc[:1]],ignore_index=True)):
        try:N.compare_frame_keys(wrong,'full',permit)
        except ValueError:pass
        else:raise AssertionError('key loss/duplication admitted')
    return dict(passed=True,signed_key_hash_count_checked=True,RV_quality_not_key_selector=True,
        key_loss_and_duplication_rejected=True,actual_source_or_target_reads=0)


if __name__=='__main__':print(run())
