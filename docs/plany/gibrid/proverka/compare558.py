from pathlib import Path
import pandas as pd,numpy as np
root=Path(__file__).resolve().parents[1]
src=root/'early_558';dst=root/'proverka/early_558'
def read(p):return pd.read_csv(p,float_precision='round_trip')
def table(f,keys):return f.set_index(keys,verify_integrity=True).sort_index()
def compare(name,keys,a,b):
    a=table(a,keys);b=table(b,keys)
    pd.testing.assert_index_equal(a.index,b.index)
    assert set(a.columns)==set(b.columns)
    worst=0.
    for col in a.columns:
        if col in ['weak','observed','limited_r1','limited_ratio','ok','n','n1','n2','zeros','names','days1','days2','available','changed','missing','limited']:
            np.testing.assert_array_equal(a[col],b[col])
        else:
            d=abs(a[col]-b[col]);worst=max(worst,d.max())
            np.testing.assert_allclose(a[col],b[col],rtol=1.e-12,atol=1.e-14,equal_nan=True,err_msg=col)
    print('PASS',name,len(a),'max',worst)
    return a,b

def certificate(a,b):
    z=a.n.ge(22);aa=a.loc[z];bb=b.loc[z]
    prior=22/12
    bound=1.98*(aa.c+aa.d*(aa.index.get_level_values('model')=='T'))
    grad=bb.beta*(aa.H+prior)-aa.G-prior*aa.parent
    residual=bb.beta-(bb.beta-grad).clip(-bound,bound)
    assert abs(residual).max()<=1.e-9
    print('KKT',len(aa),'max projection',abs(residual).max(),'max beta',abs(aa.beta-bb.beta).max(),'limited',aa.limited.sum())
    print('Training n',aa.n.min(),aa.n.max())
    print('Slope constraints by model',aa.groupby(level=['model','h']).limited.sum())
    return residual

def measurement(out,other):
    a=read(out/'scales.csv').drop(columns='end').drop_duplicates().rename(columns={'std':'sd'})
    a['ok']=a.n.ge(22)&a.sd.gt(0)
    compare('scales',['ticker','k'],a,read(other/'scales.csv'))
    z=read(out/'calibration.csv').drop(columns='end').drop_duplicates().rename(columns={'dates1':'days1','dates2':'days2'})
    z['observed']=z.lam.eq(1.)
    z['limited_r1']=~z.r1.between(0,z.n1/(1+z.n1))
    z['limited_ratio']=~(z.r2/z.r1).between(z.r1,z.n1/(1+z.n1))
    compare('calibration',['k'],z,read(other/'calibration.csv'))
def main():
    key=['branch','block','h','k']
    a=read(dst/'validation.csv')
    b=read(src/'validation.csv').merge(read(src/'unbounded.csv').rename(columns={'loss':'unbounded'}),on=key,validate='one_to_one')
    v,w=compare('validation + unbounded',key,a,b)
    y=table(read(root/'proverka/early_557/validation.csv'),key)
    np.testing.assert_allclose(v.control,y.control,atol=1.e-14,rtol=1.e-12)
    for col in ['control','v0','diagonal','unbounded']:
        assert ((v.model<v[col])==(w.model<w[col])).all(),col
    compare('diagnostics',['branch','h','ticker','k'],read(dst/'diagnostics.csv'),read(src/'diagnostics.csv'))
    compare('decomposition',['branch','h','rule'],read(dst/'decomposition.csv'),read(src/'decomposition.csv'))
    measurement(dst,src)
    a,b=compare('coefficients',['cut','h','ticker','k','model'],read(dst/'coef.csv').drop_duplicates(),read(src/'COEF.csv'))
    assert len(a)==13*17*3*9
    cert=certificate(a,b)
    cert.rename('projected').to_csv(dst/'KKT.csv')
if __name__=='__main__':main()
