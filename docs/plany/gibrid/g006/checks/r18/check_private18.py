"""Explicit cross-chain residual signs/zeros, supplementary registered fields."""
from fractions import Fraction as Q
from compare_tools18 import *
from read_own18 import queries
from timeline import blocks


def run():
    admit();author={(r['branch'],r['block'],r['ticker'],r['s']):r for r in csvrows('forecasts')}
    for branch,y in [('E2016',2016),('E2018',2018)]:
        for bl,c,e in blocks(y):
            for r in queries(branch,bl):
                key=branch,bl,r['ticker'],r['s'];o=r['answer'];a=author[key];eta=o['eta']
                if eta is None:
                    equal(None,flag(a['eta_zero']),key,'eta_zero');equal('',a['eta_sign'],key,'eta_sign')
                else:
                    equal(eta==0,flag(a['eta_zero']),key,'eta_zero')
                    equal((eta>0)-(eta<0),int(a['eta_sign']),key,'strict_eta_sign')
                count('rows')
    finish('COMPARE_PRIVATE_RESIDUALS',dict(stage='all_residual_zero_and_sign_fields'))

if __name__=='__main__':run()
