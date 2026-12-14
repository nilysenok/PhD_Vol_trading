import unittest
import krug526 as m
from krug526 import np,pd
from test_krug522 import sample


def panel():
    x=sample()
    for k in m.K:
        x[f'N{k}']=x.O
        x[f'R{k}']=x.I
    return x


def forward(x,cut):
    model=m.fit(m.pairs(x),cut)
    query=pd.DataFrame(dict(ticker='AFLT',date=cut,h=[1,5,22]))
    return m.predict(m.states(x,query),model)


class Tests(unittest.TestCase):
    def test_move(self):
        for c,out in [([1],[0]*6),([1,1,1],[0]*6),([2,4],[0,1,0,1,0,1]),
                      ([2,4,2,4],[3,0,2,1,0,3]),([1,2,2,1],[0,2,0,2,1,1]),
                      ([1,2,4],[0,2,0,2,0,2])]:
            eq=m.fragments(np.array(c,float),0)
            np.testing.assert_allclose(eq,np.log(2)**2*np.array(out))
            np.testing.assert_array_equal(eq,m.fragments(np.array(c,float)*16,0))

    def test_midnight(self):
        t=pd.to_datetime(['2014-06-05 13:20','2014-06-05 14:00','2014-06-07 10:00',
                          '2014-06-07 15:10','2014-06-09 12:00'])
        bars=pd.DataFrame(dict(timestamp=t,open=1.,close=[1.,2.,1.,2.,1.]))
        out=m.split_days(bars)
        np.testing.assert_array_equal(out[['N5','N22','N63']],0.)
        prefix=m.split_days(bars.iloc[:-1])
        bars.loc[4,'close']=999
        pd.testing.assert_frame_equal(prefix,m.split_days(bars).iloc[:-1])
        np.testing.assert_allclose(out.rv,np.log(2)**2*np.array([1,2,1]))

    def test_common(self):
        x=panel()
        for k in m.K:
            x[f'N{k}']=x.rv/4
            x[f'R{k}']=x.rv*.75
        v,c,_,d,s=forward(x,x.date.iloc[95])
        self.assertFalse(s.any())
        np.testing.assert_allclose(v,d,rtol=1e-14)
        np.testing.assert_allclose(v,np.repeat(c[:,None],3,1),rtol=1e-14)

    def test_zero(self):
        x=panel()
        for k in m.K:
            x[f'N{k}']=0.
            x[f'R{k}']=x.rv
        v,c,_,d,s=forward(x,x.date.iloc[22])
        np.testing.assert_allclose(v,d)
        self.assertTrue((v>0).all())

    def test_cut(self):
        x=panel()
        cut=x.date.iloc[93]
        a=forward(x,cut)[0]
        np.testing.assert_array_equal(a,forward(x[x.date<cut],cut)[0])
        x.loc[x.date.ge(cut),['rv',*m.PARTS]]*=243.
        np.testing.assert_array_equal(a,forward(x,cut)[0])

    def test_control(self):
        x=panel()
        y=sample()
        import krug522 as p
        cut=x.date.iloc[82]
        query=pd.DataFrame(dict(ticker='AFLT',date=cut,h=[1,5,22]))
        a=p.predict(p.states(y,query),p.fit(p.pairs(y),cut))[1]
        np.testing.assert_allclose(a,forward(x,cut)[1],rtol=1e-14)
        z=m.pairs(x)
        for h in m.H:
            np.testing.assert_array_equal(z.loc[z.h.eq(h),'tp'],x.date.iloc[h:])


if __name__=='__main__':unittest.main(verbosity=2)
