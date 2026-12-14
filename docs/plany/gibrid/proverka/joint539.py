from deep_round_audit import DOC, np, pd
score=pd.read_csv(DOC/'krug_539/REZ.csv').query("h==22 and period=='T2019'").set_index('pravilo')
summary=pd.read_csv(DOC/'deep_539/SUMMARY.csv').query("h==22 and period=='T2019'").set_index('rule')
j=pd.read_csv(DOC/'deep_539/JOINT.csv').query("h==22 and period=='T2019' and k==5").iloc[0]
base=score.m17-summary.dq
print(base)
np.testing.assert_allclose(base,base.iloc[0],rtol=0,atol=1e-14)
cost=base.loc['H539_P5']-j.oracle
print('JOINT P5 loss reduction, lower bound:',j.oracle,cost)
assert round(j.oracle,6)==.028812 and round(cost,6)==.362639
