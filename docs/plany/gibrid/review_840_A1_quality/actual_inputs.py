"""Literal frozen-array loader for the later authorized quality replay."""
from hashlib import sha256
import numpy as np
from .reference import RULES

def load(root,key,refs,head):
    tag,block,text=key.split('_');h=int(text)
    def packet(path,fields):
        with np.load(path,allow_pickle=False) as data:return {k:data[k].copy() for k in fields if k in data.files}
    old=packet(root/refs['legacy']['path'],['s','names','y',*RULES[:7]]);native=packet(root/'civil_provider_dev/data'/(key+'.npz'),['h','tag','block','s','names','Y','L_J','v','end'])
    y,s,names=old['y'],old['s'],old['names']
    assert (str(native['tag']),str(native['block']),int(native['h']))==(tag,block,h)
    for a,b in [(native['s'],s),(native['names'],names),(native['Y'],y),(native['L_J'],old['L_J'])]:np.testing.assert_array_equal(a,b)
    positive=y>0;assert ((s[:,None]<native['v'])[positive]).all() and (native['v'][positive]<=native['end']).all()
    arrays={}
    for number in ('835','837','838','839'):
        data=packet(root/refs[number]['path'],['forecasts','query_s','names','query_LJ','h','target_anchor']);arrays[number]=data['forecasts']
        for a,b in [(data['query_s'],s),(data['names'],names),(data['query_LJ'],old['L_J'])]:np.testing.assert_array_equal(a,b)
        if 'h' in data:assert int(data['h'])==h
        if number=='835':assert str(data['target_anchor'])==f'L_J_h{h}'
    np.testing.assert_array_equal(arrays['839'][0],arrays['838'][2])
    current=packet(root/'early_840_A1'/head['file'],['h','tag','block','s','names','query_LJ','rules','forecasts'])
    assert (str(current['tag']),str(current['block']),int(current['h']))==(tag,block,h)
    for a,b in [(current['s'],s),(current['names'],names),(current['query_LJ'],old['L_J']), (current['rules'],['C840','H840','S840','K840'])]:np.testing.assert_array_equal(a,b)
    forecast={r:old[r] for r in RULES[:7]}
    for r,no,index in [('F835','835',1),('V837','837',2),('N838','838',0),('A838','838',1),('K838','838',3),('V838','838',2),('I839','839',1),('K839','839',3),('S839','839',2)]:forecast[r]=arrays[no][index]
    forecast.update(zip(RULES[-4:],current['forecasts']))
    assert tuple(forecast)==RULES and len(names)==17
    return names,s,y,forecast
