"""One study and one release budget for the entire cohort."""
from r05_adapter import require
MIB=2**20


def study_limit(prior,amount):
    require(type(prior) is int and prior>=0 and type(amount) is int and amount>0
            and prior+amount<=48*MIB,'study quota')
    return prior+amount


def total_previous(records):
    used=0
    for end in records:
        require(end['event']=='SUCCESS' and end['calls']==0,'unfinished sibling')
        used=study_limit(used,end['charged'])
        require(used==end['total'],'cumulative study bytes')
    return used


def release_limit(studies,prior,current,cohort):
    require(cohort in (1,3) and len(studies)==cohort,'incomplete studies')
    used=total_previous(studies)
    require(type(prior) is int and prior>=0 and type(current) is int and current>0 and
            prior+current<=16*MIB and used+prior+current<=64*MIB,'release quota')
    return used+prior+current
