"""Cross-h identity registries; no pooled horizon loss or pooled H-basis moment."""
from .losses import episode_registry


def combine(blocks):
    targets={};updates={};moments=[]
    for key,block in sorted(blocks.items()):
        moments.append(dict(key=key,projection=block['rich_projection'],heldout=block['rich_heldout']))
        for contrast,record in block['contrasts'].items():
            targets.setdefault(contrast,[]).extend(record['target_event_records'])
            for row in record['source_update_records']:
                identity=(row['branch'],row['source_id'])
                event=updates.setdefault(identity,dict(branch=row['branch'],source_id=row['source_id'],by_h={}))
                h=event['by_h'].setdefault(int(row['h']),{})
                if row['origin'] in h and h[row['origin']]!=row['names']:
                    raise ValueError('841_DEEP_SOURCE_CARRIER_DISAGREES_BETWEEN_CONTRASTS')
                h[row['origin']]=row['names']
    return dict(target_episodes={name:episode_registry(rows) for name,rows in targets.items()},
        source_update_episodes=[dict(**row,unique_source_update_count=1) for _,row in sorted(updates.items())],
        H_by_cut=moments,H_vectors_pooled=False,cross_h_loss_pooled=False,
        independence_claimed=False,new_candidates=0,admission_gate_changed=False)
