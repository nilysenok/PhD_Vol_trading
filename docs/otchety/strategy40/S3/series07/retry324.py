"""Never drop the two consecutive external preview reserves, including the early stop."""
import subprocess
from flow7 import HERE,digest,admit7 as a

PINS={
    'views324_01.json':'5c38f0cc62940d1c1e913e9ff9b00f6eb048ea92479b53f5e6c21c244c35e209',
    'views324_02.json':'301aeaade08d641a7545c7ab3866c7192267ceda412f793ebc334000f0569d82',
    'log324_01_STOP.jsonl':'c852f897acd487c2024f1913500563348faf78378418a51df8ee1ad53e2ae6e8'
}


def check():
    for key,pin in PINS.items():
        assert digest(HERE/key)==pin
    assert a.count(324)==564


def pin(n,pins):
    assert n>=324
    check()
    names=[*PINS,'ALLOW324.md','ALLOW324B.md']
    for args in (['ls-files','--error-unmatch','--'],['diff','--exit-code','HEAD','--']):
        subprocess.run(['git',*args,*names],cwd=HERE,check=True,stdout=subprocess.DEVNULL)
    for name in names:
        pins[name]=digest(HERE/name)
    return pins
