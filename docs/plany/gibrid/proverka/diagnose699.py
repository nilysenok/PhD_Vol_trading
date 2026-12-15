from review699 import *
terms=pd.DataFrame({'SG-SRold':u.SG-u.SE,'SG-L':u.SG-u.SL,'L-SRold':u.SL-u.SE,'S-SG':u.SR-u.SG,'S-V':u.SR-u.VR,'V-A':u.VR-u.AR,'S-SC':u.SR-u.SC,'V-VC':u.VR-u.VC,'A-AC':u.AR-u.AC})
np.testing.assert_allclose(terms['SG-SRold'],terms['SG-L']+terms['L-SRold'],rtol=0,atol=1.e-10)
print(terms.to_string(float_format='%.8f'))
print(ext('audit').to_string(index=False,float_format='%.10f'))
print('PASS')
