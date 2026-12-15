"""Independent artificial cases. Never open a source/forecast archive."""
import copy
from fractions import Fraction as F
import math
import unittest
from mpmath import iv
from portable import I,pack,unpack,bounds,Stop,round_certificate,verify_round,normalized,digest
import rank
import models
import training
import signals
from fixture import day,records
from exporter import calculate
from certificates import project,geometry,cold_geometry
from integrity import verify_registry


class NumTests(unittest.TestCase):
    def setUp(self):
        iv.dps=96

    def inputs(self):
        return ([F(100+i,1000) for i in range(17)],
                [F(200+3*i+i*i,1000) for i in range(17)],
                [F(i*i+1,1000) for i in range(17)])

    def test_fraction_roundtrip(self):
        value=I(F(1,7))
        self.assertEqual(pack(unpack(pack(value))),pack(value))

    def test_nonfinite_stops(self):
        for value in [iv.mpf('inf'),iv.mpf('nan')]:
            with self.assertRaises(Stop):
                pack(value)

    def test_tie_even_and_proof(self):
        left=1.;right=math.nextafter(left,math.inf)
        midpoint=(F.from_float(left)+F.from_float(right))/2
        radius=F(1,2**100)
        interval=I(midpoint-radius)+iv.mpf([0,1])*I(2*radius)
        with self.assertRaises(Stop):
            round_certificate(interval)
        result=round_certificate(interval,midpoint)
        self.assertEqual(result['saved'],left.hex());verify_round(result)
        bad=copy.deepcopy(result);bad['proof']['equality']='1/1'
        with self.assertRaises(Stop):
            verify_round(bad)

    def test_tie_upper_even(self):
        left=math.nextafter(1.,math.inf);right=math.nextafter(left,math.inf)
        midpoint=(F.from_float(left)+F.from_float(right))/2
        result=round_certificate(I(midpoint-F(1,2**100))+iv.mpf([0,1])*I(F(1,2**99)),midpoint)
        self.assertEqual(result['saved'],right.hex())

    def test_gcd_without_factorization(self):
        result=rank.coprime_logs([F(4),F(8),F(16),F((2**127-1)*35,7)])
        self.assertIn('2',result['bases'])
        self.assertTrue(result['gcd_splits'])

    def test_rank_empty(self):
        q,a,p=rank.build([1.]*17,[1.]*17,[1.]*17)
        self.assertEqual(p['proof_status'],'empty');self.assertEqual(p['rank'],0)
        self.assertEqual(q,[]);self.assertEqual(a,[])

    def test_rank_exact_dependency(self):
        b=[F(11+i,100) for i in range(17)]
        p=rank.build(b,[2*v for v in b],b)[2]
        self.assertEqual(p['proof_status'],'exact_dependency')
        self.assertEqual(p['log_residual_norm'],pack(I(0)))
        rank.verify(p,b,[2*v for v in b],b)

    def test_rank_positive_and_corruption(self):
        b,x,mu=self.inputs();p=rank.build(b,x,mu)[2]
        self.assertEqual(p['proof_status'],'positive_interval')
        bad=copy.deepcopy(p);bad['rank']-=1
        with self.assertRaises(Stop):
            rank.verify(bad,b,x,mu)

    def test_coarse_cold_null(self):
        result,internal=models.coarse([])
        self.assertTrue(result['cold']);self.assertIsNone(internal)
        for key in ['M','rhs','center','beta','qbar','residual','precision']:
            self.assertIsNone(result[key])
        self.assertEqual(bounds(models.predict(None,{'B':.125})),(F(1,8),F(1,8)))

    def test_loading_empty_and_insufficient(self):
        empty,_=models.loading([],'S')
        self.assertIsNone(empty['beta']);self.assertEqual(empty['effective_beta'],pack(I(0)))
        short,_=models.loading(records('AFLT')[:3],'S')
        self.assertFalse(short['ready']);self.assertIsNotNone(short['beta'])
        self.assertEqual(short['cold_reason'],'insufficient_distinct')

    def test_coarse_constant_coordinate(self):
        result,_=models.coarse(records('AFLT'))
        self.assertEqual(result['center'][0],pack(I(1)))
        self.assertEqual(result['beta'][0],pack(I(0)))
        self.assertEqual(result['residual'][0],pack(I(0)))

    def test_training_empty_and_duplicate(self):
        args=('E2016','2015Q2','2015-04-01','AFLT','coarse',{'2015Q1':('2015-01-01','2015-04-01')})
        empty=training.export([],*args)
        self.assertEqual(empty['distinct'],0)
        self.assertTrue(all(empty[k] is None for k in ['min_s','max_s','min_v','max_v','max_received']))
        sample=records('AFLT')[:1]
        repeated=training.export(sample*2,*args)
        self.assertEqual((repeated['n'],repeated['distinct']),(2,1))
        bad=copy.deepcopy(sample);bad[0]['v']='2015-04-01'
        with self.assertRaises(Stop):
            training.export(bad,*args)

    def test_wrong_clock_and_real_input_rejected(self):
        for field,value in [('raw_source_cut','2015-03-31'),('source_cut','2015-04-01'),('artificial',False)]:
            frame=day('dependent');frame[field]=value
            with self.assertRaises(Stop):
                calculate(frame,96)

    def test_cold_geometric_nulls(self):
        result=cold_geometry()
        self.assertTrue(all(result[k] is None for k in ['zero_D','zero_U','unresolved_signs','cosine','norm_D_squared']))

    def test_exact_zero_direction_and_ready_zero_norm(self):
        b,x,mu=self.inputs();q,a,p=rank.build(b,x,mu)
        values=[I(F(1,2))]*17
        cert,d=project(q,a,p,values,values,[F(1,2)]*17)
        self.assertEqual(cert['zero_witness']['kind'],'exact_rational_span')
        result=geometry(d,d,cert['zero_witness'],cert['zero_witness'])
        self.assertIsNone(result['cosine']);self.assertEqual(result['zero_D'],17)

    def test_no_silent_sign_guess(self):
        from certificates import sign
        with self.assertRaises(Stop):
            sign(iv.mpf([-1,1]))
        with self.assertRaises(Stop):
            sign(I(0))

    def test_sha_and_key_corruption(self):
        source={('artificial','coefficient',0):{'beta':['1/2']}}
        pins={key:digest(value) for key,value in source.items()}
        self.assertEqual(len(verify_registry(pins,source)),1)
        bad=copy.deepcopy(source);bad[next(iter(bad))]['beta']=['1/3']
        with self.assertRaises(Stop):
            verify_registry(pins,bad)
        with self.assertRaises(Stop):
            verify_registry(pins,{})

    def test_rotation_and_complement_not_rounded_subtraction(self):
        frame=day('dependent')
        loads={c:[(I(0),I(F(j+1,100))) for j in range(17)] for c in ['S','M','F']}
        z=signals.builders(frame['B'],frame['X'],frame['B'],frame['errors'],frame['market'],loads)
        self.assertEqual(list(map(pack,z['DC'][1])),list(map(pack,z['D'][0][-1:]+z['D'][0][:-1])))
        probability=F(1,2)+F(3,2**56)
        saved=float(probability);complement=float(1-probability)
        self.assertNotEqual(complement,1-saved)

    def test_registered_residual_stop(self):
        with self.assertRaises(Stop):
            normalized([I(1)],I(2))

    def test_lossless_proof_codec_and_mutation(self):
        import proof_codec
        b,x,mu=self.inputs();full=rank.build(b,x,mu)[2]
        packed=proof_codec.encode(full)
        self.assertEqual(full,proof_codec.decode(packed,b,x,mu))
        bad=copy.deepcopy(packed);bad['full_proof_sha256']='0'*64
        with self.assertRaises(Stop):
            proof_codec.decode(bad,b,x,mu)

    def test_corrupted_rotation_rejected(self):
        from validate import rotation
        raw=list(range(17));rotated=raw[-1:]+raw[:-1]
        rotation(raw,rotated,'DC')
        with self.assertRaises(Stop):
            rotation(raw,raw,'DC')

    def test_partial_loading_support_stays_cold(self):
        frame=day('positive')
        frame['loading_records']={name:rows[:3] for name,rows in frame['records'].items()}
        result=calculate(frame,96)
        self.assertTrue(result['daily'][0]['ready_D'])
        self.assertFalse(result['daily'][0]['ready_S'])
        self.assertEqual(len(result['certificates']),7)
        self.assertEqual(result['daily'][0]['policy_status']['SN']['status'],'cold')
        self.assertTrue(all(r['loadings']['S']['beta'] is not None for r in result['models']))

    def test_invalid_inputs_and_targets_stop(self):
        b,x,mu=self.inputs();b[0]=0
        with self.assertRaises(Stop):
            rank.build(b,x,mu)
        sample=records('AFLT')[:1];sample[0]['Y']=-1.
        with self.assertRaises(Stop):
            training.export(sample,'E2016','2015Q2','2015-04-01','AFLT','coarse',{'2015Q1':('2015-01-01','2015-04-01')})

    def test_registered_refinement_limit(self):
        from unittest.mock import patch
        import exporter
        seen=[]
        def unresolved(frame,precision):
            seen.append(precision)
            raise Stop('artificial unresolved equality')
        with patch.object(exporter,'calculate',unresolved):
            with self.assertRaises(Stop):
                exporter.refine(day('cold'))
        self.assertEqual(seen,[96,192,384,768])

    def test_solver_stop_participates_in_refinement(self):
        from unittest.mock import patch
        with patch.object(models.fit,'cholesky_solve',side_effect=models.fit.NumericalStop('artificial pivot')):
            with self.assertRaises(Stop):
                models.coarse(records('AFLT'))


if __name__=='__main__':
    unittest.main()
