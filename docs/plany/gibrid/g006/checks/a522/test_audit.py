import unittest
from audit import bars,stats,pd,np,COLS


def sample():
    t=pd.to_datetime(['2014-06-02 18:50','2014-06-04 09:59','2014-06-04 10:00',
                      '2014-06-04 12:00','2014-06-04 16:00','2014-06-04 18:50','2014-06-04 18:51',
                      '2014-06-05 00:00'])
    return pd.DataFrame(dict(timestamp=t,open=[1,4,2,4,8,16,32,64],close=[1,2,4,8,16,32,64,128]))


class Tests(unittest.TestCase):
    def test_calendar(self):
        z=bars(sample())
        self.assertEqual(len(z),2)
        self.assertEqual(str(z.index[0].date()),'2014-06-04')
        np.testing.assert_allclose(z[['rv','first','inner','am','mid','pm','extra_window']],np.log(2)**2*np.array([[6,1,5,1,1,2,2],[1,1,0,0,0,0,1]]))
        self.assertEqual(z.cross.sum(),0)
        self.assertEqual(z.no_cross.sum(),1)
        p=z[COLS].copy()
        p.loc[p.index[0],'pm']=np.nan
        p.loc[pd.Timestamp('2014-06-02')]=0.
        c,_=stats(p.sort_index().iloc[:-1],z)
        self.assertEqual([c[k] for k in ('absent','extra','err_rv','err_pm','first_gap')],[1,1,0,1,1])

    def test_guard(self):
        q=sample()
        for bad in (pd.concat([q,q.iloc[-1:]]),q.iloc[::-1],q.assign(open=0),q.assign(close=np.inf)):
            with self.assertRaises(AssertionError):bars(bad)

    def test_prefix(self):
        q=sample()
        p=bars(q.iloc[:-1])
        pd.testing.assert_frame_equal(p,bars(q).iloc[:-1])
        q.loc[7,'close']=999
        pd.testing.assert_frame_equal(p,bars(q).iloc[:-1])
        q[['open','close']]*=1024
        pd.testing.assert_frame_equal(p,bars(q).iloc[:-1])

    def test_no_predecessor(self):
        q=sample()
        self.assertEqual(len(bars(q.iloc[:1])),0)
        p=bars(q.iloc[1:])
        self.assertEqual(p['first'].iloc[0],0.)
        self.assertAlmostEqual(p.rv.iloc[0],5*np.log(2)**2)


if __name__=='__main__':unittest.main(verbosity=2)
