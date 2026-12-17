"""Independent841 caller/whitelist/lazy/support/certificate fixtures; no data."""
import json
from pathlib import Path
import subprocess
from unittest.mock import patch
import numpy as np
from models_v2.gl3v.gibrid import options_head_io841 as io,options_head_issue841 as issue
from models_v2.gl3v.gibrid.options_fit841 import fit
from .REVIEW_HEAD_RESPONSES import check as responses,rejected

R=Path(__file__).resolve().parents[4]


def entry():
    program="""import builtins,json,tempfile
from pathlib import Path
original=builtins.__import__
def deny(name,*a,**k):
 if any(s in name for s in ('numpy','pandas','pyarrow','options_head_io841','options_fit841','options_head_issue841')):raise AssertionError('BEFORE_HEAD_GRANT:'+name)
 return original(name,*a,**k)
builtins.__import__=deny
from models_v2.gl3v.gibrid import options_fit_call841 as c,options_head_guard841 as g
with tempfile.TemporaryDirectory() as t:
 g.AUTH=Path(t)/'false.json';g.AUTH.write_text(json.dumps({'scope':g.SCOPE,'read_allowed':False,'head_fit_allowed':False,'past_selected_Y_allowed':False}))
 c.OUT=Path(t)/'forbidden'
 try:c.run()
 except ValueError as e:assert str(e)=='OPTIONS841_HEAD_FIT_NOT_GRANTED'
 else:raise AssertionError('HEAD_PURPOSE_BYPASS')
 assert not c.OUT.exists()
"""
    subprocess.run(['python3','-W','error','-c',program],cwd=R,check=True,capture_output=True)


def whitelist():
    class Archive:
        def __init__(self,poison):self.files=['names',poison];self.decoded=[]
        def __enter__(self):return self
        def __exit__(self,*_):return False
        def __getitem__(self,k):self.decoded.append(k);raise AssertionError('FORBIDDEN_DECODE')
    for poison in ('Y','r','rho','beta','forecasts','geometry_Y','civil_source_beta'):
        data=Archive(poison)
        with patch.object(io,'opaque',return_value='same'),patch.object(io.np,'load',return_value=data):
            rejected(lambda:io.load(Path('invented.npz'),'same','full_2015Q1_1'));assert not data.decoded
    assert len(io.GEOMETRY)==16 and len(io.SOURCE)==11


def policy_and_certificate():
    def poison():raise AssertionError('RESPONSE_EVALUATED')
    rejected(lambda:fit({'policy':'COLD_LJ','active':np.arange(8)},poison))
    cold=fit({'policy':'COLD_LJ','active':np.arange(8)},poison,global_precontrol_passed=True)
    assert not any(cold['fitted'].values())
    f=np.ones((4,30,17));f[2]=np.exp(.1);f[1,:,9:]=f[2,:,9:];f[3,:,:8]=f[2,:,:8]
    ready=np.ones((30,17),bool);arrays=dict(active=np.arange(17))
    counts,passed=issue.support(arrays,dict(forecasts=f,query_ready=ready))
    assert not passed and ((counts>=22).all(axis=1)).sum()==1
    f[1]=1;f[3]=1;assert issue.support(arrays,dict(forecasts=f,query_ready=ready))[1]
    fitted=dict(policy='A_ONLY',fitted={'A':True,'L':False,'S':False},parameters={'A':dict(
        beta_decimal=np.array(['1.000000000000000000000000000000001E-2']),
        certificate={'gradient_decimal':np.array(['0E+0']),'warmstart':{'authoritative':False}})})
    encoded=io.serialized(fitted);assert not bool(encoded['fitted_L']) and 'L_certificate_json' not in encoded
    assert encoded['A_beta_decimal'][0]==fitted['parameters']['A']['beta_decimal'][0]
    assert json.loads(str(encoded['A_certificate_json']))['gradient_decimal']==['0E+0']
    fitted['parameters']['A']['certificate']['bad']=float('nan');rejected(lambda:io.serialized(fitted))


if __name__=='__main__':
    entry();whitelist();policy_and_certificate();h=responses()
    print(json.dumps(dict(passed=True,distinct_h_response_sentinels=h,poison_fields_rejected=7,
        same9_support_checked=True,canonical_certificate_roundtrip=True,actual_source_reads=0,
        actual_input_reads=0,actual_Y_reads=0,head_fits=0),sort_keys=True))
