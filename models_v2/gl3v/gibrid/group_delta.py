"""Contrasts of registered contributions on common partitions, K525–533 §23."""
import sys
import pandas as pd
import numpy as np
from .round_report import ROOT,save

REF = {522:'H517_P22',523:'H522_P5',524:'H522_P5',
       525:'H517_P22',526:'H522_P5',527:'H525_P22',529:'H528_P22',530:'H528_P22',
       531:'H530_P22',
       532:'H530_P22',
       533:'H530_P22',
       534:'H530_P22',
       535:'H530_P22',
       536:'H530_P22',
       537:'H530_P22',
       538:'H530_P22',
       539:'H530_P22',
       540:'H530_P22',
       541:'H530_P22',
       542:'H530_P22',
       543:'H541_P5',
       544:'H543_P63',
       545:'H544_P22',
       546:'H545_P22',
       547:'H546_P22',
       548:'H547_P63',
       549:'H548_P63',
       550:'H549_P5',
       551:'H550_P5',
       552:'H551_P63',
       553:'H552_P63',
       554:'H553_P22',
       555:'H554_P63',
       556:'H555_P22',
       557:'H556_P22',
       558:'H557_P22',
       559:'H558_P22',
       560:'H559_P22',
       561:'H560_P22',
       562:'H561_P22',
       563:'H562_P22',
       564:'H563_P22',
       565:'H564_P22',
       566:'H565_P22',
       567:'H566_P22',
       568:'H567_P22',
       569:'H568_P22',
       570:'H569_P22',
       571:'H570_P22',
       572:'H571_P22',
       573:'H572_P22',
       574:'H573_P22',
       575:'H574_P22',
       576:'H575_P22',
       577:'H576_P22',
       578:'H577_P22',
       579:'H578_P22',
       580:'H579_P22',
       581:'H580_P22',
       582:'H581_P22',
       583:'H582_P22',
       584:'H583_P22',
       585:'H584_P22',
       586:'H585_P22',
       587:'H586_P22',
       588:'H587_P22',
       589:'H588_P22',
       590:'H589_P22'}
AXES = {'year','month','ticker','shock','state'}
KEYS = ['period','h','axis','key']
VALUES = ['dq','dmse','dmae']


def groups(n):
    table = pd.read_csv(ROOT/f'deep_{n}/GROUPS.csv',dtype={'key':str},float_precision='round_trip')
    assert set(table.axis)==AXES|{'direction'}
    return table.loc[table.axis.isin(AXES)]


def contrast(n,ref):
    a = groups(n)
    b = groups(int(ref[1:].split('_')[0]))
    b = b[b.rule.eq(ref)].set_index(KEYS)
    rows = []
    for rule,x in a.groupby('rule'):
        x = x.set_index(KEYS)
        pd.testing.assert_series_equal(x.n.sort_index(),b.n.sort_index())
        z = (x[VALUES]-b[VALUES]).assign(rule=rule,ref=ref).reset_index()
        for _,q in z.groupby(['period','h']):
            total = q.groupby('axis')[VALUES].sum()
            assert set(total.index)==AXES
            np.testing.assert_allclose(total.to_numpy()-total.to_numpy()[0],0.,atol=1.e-13)
        rows.append(z)
    return pd.concat(rows)[['period','h','rule','axis','key','ref']+VALUES]


if __name__=='__main__':
    for n,ref in REF.items():
        table = contrast(n,ref)
        save(ROOT/f'deep_{n}/DELTA_GROUPS.csv',table.to_csv(index=False),'--check' in sys.argv)
        print(n,ref,len(table))
