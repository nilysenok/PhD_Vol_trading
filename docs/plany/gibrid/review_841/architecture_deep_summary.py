"""Independent cross-h identity carriers without pooled losses or H moments."""
def combine(blocks):
    targets={};updates={};moments=[]
    for key,block in sorted(blocks.items()):
        moments.append(dict(key=key,projection=block['rich_projection'],heldout=block['rich_heldout']))
        for contrast,record in block['contrasts'].items():
            target=targets.setdefault(contrast,{})
            for row in record['target_event_records']:
                identity=(row['branch'],row['name'],row['target_date'])
                event=target.setdefault(identity,dict(branch=identity[0],name=identity[1],target_date=identity[2],by_h={}))
                event['by_h'].setdefault(int(row['h']),[]).append(dict(origin=row['origin'],gain=row['gain']))
            for row in record['source_update_records']:
                identity=(row['branch'],row['source_id']);event=updates.setdefault(identity,dict(branch=identity[0],source_id=identity[1],by_h={}))
                origins=event['by_h'].setdefault(int(row['h']),{})
                if row['origin'] in origins:assert origins[row['origin']]==row['names']
                origins[row['origin']]=row['names']
    result={name:[dict(**event,unique_event_count=1,horizons=sorted(event['by_h'])) for _,event in sorted(events.items())] for name,events in targets.items()}
    return dict(target_episodes=result,source_update_episodes=[dict(**event,unique_source_update_count=1) for _,event in sorted(updates.items())],H_by_cut=moments,H_vectors_pooled=False,cross_h_loss_pooled=False,independence_claimed=False,new_candidates=0,admission_gate_changed=False)
