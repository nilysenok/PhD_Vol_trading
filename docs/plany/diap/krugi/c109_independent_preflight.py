"""Complete small model-schema interoperability; generated rows, no markets."""
import json
import numpy as np
import pandas as pd
import pytest
from c109_independent_fixtures import selected_samples
from c109_independent_tables import model_tables,typed,canonical
from c109_independent_saved_models import verify_models
from c109_saved_models import verify_schedule


def required(model,n):
    common={'kind','n','train_predictions'}
    fields=({'f0','trees','trace','stages','min_leaf','weight_sum'} if model['kind']=='weighted_tree'
            else {'lam','coefficients','matrix','rhs'})
    assert common|fields<=set(model)
    assert len(model['train_predictions'])==n
    assert all(type(v) is int for v in model['train_predictions'])
    if model['kind']=='weighted_tree':
        assert len(model['trees'])==32 and model['stages']==32 and model['min_leaf']==100
        for node in model['trace']:
            base={'stage','path','count','weight_sum','residual_sum','membership_sha256'}
            extra={'leaf'} if 'leaf' in node else {'feature','boundary','gain_numerator','gain_denominator'}
            assert set(node)==base|extra
    else:
        assert len(model['coefficients'])==9 and model['lam']==4
        assert ('lower' in model)==('diagonal' in model)


def _samples(name,scenario):
    frame=selected_samples(name,1700)
    bit=np.arange(len(frame))%2
    frame['x0']=np.where(bit,1.,-1.)
    frame['y_exc']=np.where(bit,.003,.001)
    frame['U']=pd.array(np.where(bit,1,-1),dtype='Int64')
    if scenario=='valid':
        frame.loc[850:,'signal_time']=pd.date_range('2016-06-01',periods=850,freq='min')
        frame.loc[850:,'label_end']=pd.Timestamp('2016-12-30')
        return frame,[2015,2017],pd.DatetimeIndex(['2017-01-05'])
    frame.loc[850:,'signal_time']=pd.date_range('2015-02-01',periods=850,freq='min')
    frame.loc[850:,'label_end']=pd.Timestamp('2015-06-29')
    if scenario=='invalid':
        frame.loc[0,'x0']=np.nan
    return frame,[2015,2016],pd.DatetimeIndex(['2015-01-05','2015-07-02'])


def schema_preflight(tmp_path,scenario):
    import c109_training as author_training
    import c109_persistence as author_tables
    import c109_independent_training as own_training
    for name in ('S5-1','S5-2','S5-3','S6-1','S6-2','S6-3'):
        samples,years,times=_samples(name,scenario)
        for role,trainer in (('own',own_training),('author',author_training)):
            schedule=trainer.train_schedule(samples,name,years,observed_times=times)
            tables=(model_tables(schedule,samples) if role=='own'
                    else author_tables.model_tables(samples,schedule))
            for bundle in schedule:
                for model in bundle['models'].values():
                    if model is not None:
                        required(model,bundle['n'])
            folder=tmp_path/(name+'_'+role);folder.mkdir()
            for key,frame in tables.items():
                typed(frame).to_parquet(folder/(key+'.parquet'),index=False)
            tables={p.stem:pd.read_parquet(p) for p in folder.iterdir()}
            tables.update(paper_campaigns=samples,positions=pd.DataFrame(dict(vremya=times)))
            own=verify_models(tables,name,years)
            other=verify_schedule(tables,name,years,own_training.parameter_for(name))
            key=lambda b:(b['fit_cutoff'],b['group'])
            assert {key(b):b['model_id'] for b in own}=={key(b):b['model_id'] for b in other}
            assert any(b['reason']=='not_requested' for b in own)
            if scenario=='valid':
                assert any(b['valid'] for b in own)
            elif scenario=='cold':
                assert any(b['reason']=='cold_train' for b in own)
                assert any(b['fit_cutoff'].month==7 and b['valid'] for b in own)
            else:
                assert any(b['reason']=='invalid_selected' for b in own)


def huge_arithmetic():
    import c109_independent_fit as fit
    from c109_saved_arithmetic import verify_tree
    from c109_independent_saved_models import verify_tree as own_verify
    x=[[0]*8]*100+[[7]*8]*100;y=[-10**30]*100+[10**30]*100;w=[2**80]*200
    model=fit.fit_integer(x,y,weights=w);required(model,len(y))
    bundle=dict(model_id='unit',head='return')
    import c109_persistence as publisher
    flat=publisher.persisted(pd.DataFrame(publisher.trace_rows(model,bundle,'return')))
    model=json.loads(canonical(model))
    verify_tree(model,np.array(x),y,w,flat)
    own_verify(model,x,y,w,flat)
    assert model['weight_sum']>2**63
    del model['train_predictions']
    with pytest.raises((ValueError,KeyError)):
        own_verify(model,x,y,w,flat)
