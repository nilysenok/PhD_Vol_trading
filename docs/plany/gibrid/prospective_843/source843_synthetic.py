"""Draft bridge routing fake only, no source/fit/forecast archive reads."""
import tempfile
from pathlib import Path
from unittest.mock import patch
import numpy as np
from models_v2.gl3v.gibrid.dynamic_joint_late import source843 as b
from models_v2.gl3v.gibrid.dynamic_joint_a.adapter842.keys import NAMES,schedule
from models_v2.gl3v.gibrid.dynamic_joint_a.run842_fit import digest


def check():
    with patch('models_v2.gl3v.gibrid.dynamic_joint_a.run842_forecast_polish.preflight',side_effect=AssertionError('EARLY_IO')):
        try:b.load_context()
        except PermissionError:pass
        else:raise AssertionError('DEFAULT_DENY')
    try:b.supplied_block(None,'full','2016')
    except PermissionError:pass
    else:raise AssertionError('BLOCK_DEFAULT_DENY')
    with tempfile.TemporaryDirectory() as td:
        root=Path(td);(root/'civil').mkdir();(root/'native').mkdir();info=schedule()['full_2016_1']
        axis=np.arange(info['cut'],info['end']+np.timedelta64(1,'D'));prefix='f'*64
        forecasts=np.ones((2,len(axis),17,3));receipt=dict(civil_files={},files={})
        path=root/'civil/full_2016.npz'
        np.savez(path,names=NAMES,s=axis,rules=['DYN842_D','DYN842_J'],forecasts=forecasts,state_mean=np.zeros((len(axis),2,18)),state_covariance=np.broadcast_to(np.eye(18),(len(axis),2,18,18)),fitted=True,prefix_key=prefix,cut=info['cut'],end=info['end'])
        receipt['civil_files'][path.name]=digest(path)
        for hi,h in enumerate((1,5,22)):
            key=f'full_2016_{h}';path=root/'native'/(key+'.npz');s=axis[:3]
            np.savez(path,names=NAMES,s=s,forecasts=forecasts[:,:3,:,hi],prefix_key=prefix,h=h)
            receipt['files'][key]=dict(file='native/'+path.name,sha256=digest(path))
        fit=dict(result=dict(selected_theta=np.zeros(222),location=np.zeros(17)),prefix=dict(pi=np.ones((17,7))))
        ctx=b.Context(dict(source_endpoints=dict(full='2016-12-31'),tail={}),dict(scopes=[dict(tag='full',block='2016',prefix_key=prefix)]),{prefix:fit},receipt,root,{})
        seen=[]
        class Frame:
            def marks(self,day,strict):seen.append(day);assert strict;return ()
        def issue(*args):
            assert args[3]+1==args[4] and args[5]==()
            return dict(forecasts=np.full((17,3),2.),log_error_bound=np.full((17,3),-40.),log_relative_error_bound=np.full((17,3),-40.),days_used=22)
        with patch('models_v2.gl3v.gibrid.dynamic_joint_a.adapter842.readers.source',return_value=Frame()),patch('models_v2.gl3v.gibrid.dynamic_joint_late.adapter.issue',side_effect=issue):
            out=b.supplied_block(ctx,'full','2016',True)
        assert seen==axis.astype(int).tolist() and (out['held']==1).all() and (out['late']==2).all()
        for item in out['native'].values():assert item['late'].shape==(3,17) and (item['held']==1).all() and (item['late']==2).all()
    print('PASS843 fake bridge current-day-only requests, saved-J/state/pi routing,nativeheldprojection,defaultdeny; actual0')


if __name__=='__main__':check()
