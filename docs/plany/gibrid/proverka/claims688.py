from review688 import *
import hashlib
eq=np.testing.assert_array_equal
eq(u[['SR','VR','AR']].round(),[[3897,3887,4014],[4409,4111,4357],[9742,8989,9238],[-9967,-9853,-9905],[-16514,-16345,-16513],[-19772,-19829,-19681]])
dec=sheet('decision')
eq(dec.pivot(index=['branch','h'],columns='signal',values='names').loc[['full','T2019'],['S','V','A']],[[13,13,13],[14,14,14],[14,14,14],[2,2,3],[2,2,2],[2,2,2]])
assert (dec.outer.sum(),dec.wins.sum(),dec.passed.sum())==(0,3,0)
assert '11 passed' in (P/'deep_688/tests_688.txt').read_text()
assert sheet('ledger').n.sum()==1641168 and sheet('ledger').days.sum()*17==1848240
assert sheet('counts').capped.sum()==0 and sheet('counts').observed.sum()==1463190
assert (sheet('counts').query('h==22 and block in ["2016","2018"] and rule in ["SR","VR","AR"]').different==sheet('counts').query('h==22 and block in ["2016","2018"] and rule in ["SR","VR","AR"]').observed).all()
assert a.up.sum()==0
eq((l[['rmse','mae']]*1.e4).round(4),[[4.8334,3.0262],[4.6404,2.5830],[4.6413,2.5776],[4.6396,2.5769],[7.9516,2.6691],[7.9524,2.4730],[7.9530,2.4776],[7.9523,2.4741]])
eq((d[['level','sorting','cost','within_date','between_date']]*1.e6).round(),[[35191,193,25642,292,-98],[36109,-324,26796,-201,-123],[36249,99,27110,232,-133],[-9353,7,10426,121,-114],[-9169,-748,9912,-590,-158],[-9327,13,10367,72,-60]])
print(hashlib.sha256((P/'deep_688/ANALIZ.md').read_bytes()).hexdigest())
print('all PASS')
