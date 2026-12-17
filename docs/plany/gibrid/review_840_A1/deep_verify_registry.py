"""Independent cross-block event/transfer checks; no cross-h pooled score."""
from collections import defaultdict
from .deep_verify_losses import close


def collect(store,contrast,branch,names,s,v,ok,gain):
    for t,i in zip(*ok.nonzero()):
        key=(branch,str(names[i]),str(v[t,i]))
        store[contrast][key][int(store['h'])].append((str(s[t,i]),float(gain[t,i])))



def episodes(rows,expected):
    seen=set()
    for row in rows:
        key=(row['branch'],row['name'],row['target_date']);assert key not in seen;seen.add(key)
        assert row['unique_event_count']==1 and 'total_gain' not in row
        own=expected[key]
        assert row['horizons']==sorted(own) and set(row['by_h'])=={str(h) for h in own}
        for h,items in row['by_h'].items():
            assert len(items)==len(own[int(h)])
            for item,(origin,gain) in zip(items,own[int(h)]):
                assert item['origin']==origin;close(item['gain'],gain)
    assert seen==set(expected)
    return len(seen)


def records(out,branch,names,s,v,ok,gain,h):
    rows=out['event_records'];indices=list(zip(*ok.nonzero()));assert len(rows)==len(indices)
    expected=defaultdict(lambda:defaultdict(list))
    for row,(t,i) in zip(rows,indices):
        key=(branch,str(names[i]),str(v[t,i]));origin=str(s[t,i])
        assert (row['branch'],row['name'],row['target_date'],row['origin'],row['h'])==(*key,origin,h)
        close(row['gain'],gain[t,i]);expected[key][h].append((origin,float(gain[t,i])))
    return episodes(out['episodes'],expected)


def verify(summary,events,transfers,concentrations):
    assert summary['blocks']==54 and summary['cross_h_loss_pooled'] is False
    assert summary['cross_h_independence_claimed'] is False
    assert all(summary[k]==0 for k in ('fits','new_forecasts'))
    assert summary['source_model_admission'] is False and summary['final_admission'] is False
    assert len(summary['transfer'])==len(transfers)
    for actual,own in zip(summary['transfer'],transfers):
        for k in ('branch','block','h','contrast','grouping'):assert actual[k]==own[k]
        for k in ('ordinary','profile','scale','linear_gain','convex_cost'):close(actual[k],own[k])
    assert summary['concentration']==concentrations
    assert set(summary['target_episodes'])=={'SH','SK','CLJ'}
    count=0
    for contrast,rows in summary['target_episodes'].items():
        count+=episodes(rows,events[contrast])
    return count


def empty():return {label:defaultdict(lambda:defaultdict(list)) for label in ('SH','SK','CLJ')}
