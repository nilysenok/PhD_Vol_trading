"""Pure semantic metadata checks. Missing source ranges are never inferred."""
from datetime import date
from hashlib import sha256

CONFIGS=('QUALIFICATION.json','SOURCE_ALLOWLIST.json','HYBRID_COMPATIBILITY.json','FINAL_READ_AUTH.json')


def metadata_hashes(directory):
    return {name:sha256((directory/name).read_bytes()).hexdigest() for name in CONFIGS}


def span(value):
    if not isinstance(value,dict) or not value.get('axis'):
        raise ValueError('explicit source range axis required')
    try:start,end=date.fromisoformat(value['start']),date.fromisoformat(value['end'])
    except (KeyError,TypeError,ValueError) as exc:raise ValueError('explicit source range required') from exc
    if start>end:raise ValueError('reversed source range')
    return value['axis'],start,end


def source_admission(name,item,contract,admission):
    if not isinstance(contract,dict) or not contract.get('scope'):
        raise ValueError('explicit requested source scope required')
    if item.get('required_scope')!=contract['scope'] or item.get('required_range')!=contract.get('range'):
        raise ValueError('source requested contract differs')
    axis,start,end=span(contract.get('range'))
    admitted_axis,lo,hi=span(admission.get('admitted_range'))
    if admission.get('admission_scope')!='OWN_LJ_FINAL_SOURCE_ADMISSION':
        raise ValueError('DEV source is not final admission')
    if admission.get('source')!=name or admission.get('admission_passed') is not True:
        raise ValueError('independent source admission '+name)
    if admission.get('admitted_scope')!=contract['scope'] or admitted_axis!=axis or lo>start or hi<end:
        raise ValueError('independent source range/scope insufficient')
    if name=='weekly_NFCI_ANFCI':
        if admission.get('future_elapsed_contract_admitted') is not True:
            raise ValueError('independent future elapsed contract missing')
        if not contract.get('feature_contract_sha256') or admission.get('feature_contract_sha256')!=contract['feature_contract_sha256']:
            raise ValueError('future feature contract differs')
