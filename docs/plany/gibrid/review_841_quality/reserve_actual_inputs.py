"""Independent whitelisted frozen24 loader; actual permission is checked upstream."""
from io import BytesIO
from hashlib import sha256
import numpy as np
from .reserve_reference import RULES

def packet(path,expected,fields):
    body=path.read_bytes()
    if sha256(body).hexdigest()!=expected:raise ValueError('loaded artifact SHA before NPZ decoder')
    with np.load(BytesIO(body),allow_pickle=False) as data:return {k:data[k].copy() for k in fields}

def load(root,key,refs,head,native,old_exposure):
    tag,block,text=key.split('_');h=int(text)
    get=lambda row,fields:packet(root/row['path'],row['sha256'],fields)
    old=get(refs['legacy'],['s','names','y',*RULES[:7]])
    current_native=get(native,['tag','block','h','s','names','Y','L_J','v','end'])
    s,y,names=old['s'],old['y'],old['names']
    assert (str(current_native['tag']),str(current_native['block']),int(current_native['h']))==(tag,block,h)
    for a,b in [(current_native['s'],s),(current_native['names'],names),(current_native['Y'],y),(current_native['L_J'],old['L_J'])]:np.testing.assert_array_equal(a,b)
    positive=y>0;assert (s[:,None]<current_native['v'])[positive].all() and (current_native['v']<=current_native['end'])[positive].all()
    forecast={r:old[r] for r in RULES[:7]};arrays={}
    for number in ('835','837','838','839'):
        fields=['query_s','names','query_LJ','forecasts']+(['target_anchor'] if number=='835' else [])
        value=get(refs[number],fields);arrays[number]=value['forecasts']
        for a,b in [(value['query_s'],s),(value['names'],names),(value['query_LJ'],old['L_J'])]:np.testing.assert_array_equal(a,b)
        if number=='835':assert str(value['target_anchor'])==f'L_J_h{h}'
    np.testing.assert_array_equal(arrays['839'][0],arrays['838'][2])
    for rule,no,j in [('F835','835',1),('V837','837',2),('N838','838',0),('A838','838',1),('K838','838',3),('V838','838',2),('I839','839',1),('K839','839',3),('S839','839',2)]:forecast[rule]=arrays[no][j]
    for no,rules in [('840',RULES[16:20]),('841',RULES[20:])]:
        row=refs['840'] if no=='840' else dict(path='early_841_heads/'+head['file'],sha256=head['sha256'])
        value=get(row,['s','names','query_LJ','h','tag','block','end','rules','forecasts'])
        assert (str(value['tag']),str(value['block']),int(value['h']))==(tag,block,h)
        for a,b in [(value['s'],s),(value['names'],names),(value['query_LJ'],old['L_J']),(value['end'],current_native['end']),(value['rules'],rules)]:np.testing.assert_array_equal(a,b)
        forecast.update(zip(rules,value['forecasts']))
    value_hash=lambda value:sha256(np.ascontiguousarray(value,dtype='<f8').tobytes()).hexdigest()
    assert old_exposure['labels_sha256']==value_hash(y) and old_exposure['rules']==list(RULES[:20])
    assert old_exposure['forecasts_sha256']=={r:value_hash(forecast[r]) for r in RULES[:20]}
    assert tuple(forecast)==RULES and len(names)==17
    return names,s,y,forecast
