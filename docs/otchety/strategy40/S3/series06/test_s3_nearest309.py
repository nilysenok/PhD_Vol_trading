from nearest309 import nearest,describe,pd,np
from over309 import packed


def test_index():
    a=packed(np.arange(32)<8)
    b=packed(np.arange(32)<1)
    null=packed(np.zeros(32,bool))
    data=dict(a=(a,a,null,np.array([1.,-1.])),b=(a,b,null,np.array([1.,-1.])),c=(b,b,null,np.array([-1.,1.])))
    k=pd.DataFrame(index=['c','b','a'])
    result=nearest(describe(data),k)
    assert result.index.equals(k.index)
    assert result.loc['a','nearest_buy']=='b'
    assert result.loc['c','nearest_sell']=='b'
    assert result.loc['c','nearest_buy']=='a'
    assert result.loc['b','nearest_profit']=='a'
    assert result.loc['b','same_loss']==1
    assert 'nearest_hour' not in result
