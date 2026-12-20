"""Artificial summaries and static plans. No reading of realised outcomes."""
from decimal import Decimal as D
import unittest
from unittest.mock import patch
import audit_information as a


class TestScreen(unittest.TestCase):
    def setUp(self):
        self.row = dict(n=1,orders_changed=1,fills_changed=1,both=0,
                        base_net=D('-1.1'),new_net=D('0'),net_delta=D('1.1'),
                        added_net=D('0'),dropped_net=D('-1.1'),gross_delta=D('1'),fee_delta=D('-.1'),
                        joint_losses=0,base_mse=D(1),new_mse=D(4))
        self.total = {k:v if 'mse' in k else 3*v for k,v in self.row.items()}

    def test_partition(self):
        a.aggregate([self.row]*3,self.total)
        for k in self.total:
            altered = self.total.copy()
            altered[k]+=1
            with self.assertRaises(ValueError):
                a.aggregate([self.row]*3,altered)

    def test_additive_but_wrong_sign(self):
        self.row['net_delta'] = -self.row['net_delta']
        with self.assertRaises(ValueError):
            a.aggregate([self.row],self.row)

    def test_assigned(self):
        out=[]
        a.plans(lambda name,pin=None:(a.HERE/name).read_bytes(),lambda _,**x:out.append(x))
        self.assertEqual([x['questions'] for x in out],[40,40])

    def test_screen(self):
        view, obs=[],[]
        for target,cash in [('AT',1),('BT',2),('CT',4),('X',1),('J',3),('JX',2)]:
            main=len(view)<3
            role,env,family,metric=('run','base','primary','difference') if main else (
                'screen','t','additional','net')
            uid=f'S2.10.418.v1.{role}.{env}.{target}.{metric}'
            view.append(dict(id=uid,family=family,role=role,environment=env,target=target,metric=metric))
            obs.append(dict(id=uid,family=family,before_2019=str(cash),since_2019=str(cash),
                            p_raw='',p_upper='1',joint_sign='positive'))
        with patch.dict(a.VIEWS,{418:('mock',6,3)}):
            self.assertEqual(len(a.distribution(418,view,obs)),3)
            for k,v in [('since_2019','1'),('joint_sign','failed'),('p_upper','.5'),
                        ('before_2019','NaN'),('family','primary'),('id','not found')]:
                bad=obs[:-1]+[{**obs[-1],k:v}]
                with self.assertRaises(ValueError):
                    a.distribution(418,view,bad)


if __name__=='__main__':
    unittest.main()
