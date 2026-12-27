"""Проверка двух конкурирующих путей AB и BA с возвратом к униграмме."""
import math
from types import SimpleNamespace
import unittest
import numpy as np
from ruasr2.decoder import Decoder
from ruasr2.openfst import match
from .language import build, scaled
from .scale_run import GRID


def check():
    worst = 0.
    for order in (2,3):
        start,lm = build([1,2],[[1,2],[1,1]],order,3.)
        # BA: B не встречается после BOS, A не встречается после B.
        p_ba = (2/15)*(1/3)*(1/3)
        p_ab = (2/3)*(5/18)*(1/2) if order==2 else (2/3)*(11/30)*(5/8)
        for tenth in GRID:
            scale = tenth/10
            current = scaled(lm,scale,0.)
            assert match(current,start,99)[0]==-1
            for words,p in [((1,2),p_ab),((2,1),p_ba)]:
                state = start
                cost = 0.
                for word in words:
                    state,delta = match(current,state,word)
                    cost += delta
                cost += float(current[-1][state])
                worst = max(worst,abs(cost+scale*math.log(p)))
            # Стоимость H равна 0,7 и 1,1. Акустические суммы 0,4 и 0,1.
            for pushed in (False,True):
                phi = np.array([0.,.6,1.4,.3,1.2])*scale*pushed
                arcs = np.array([[1,1,0,1],[2,2,0,2],[2,2,0,3],[1,1,0,4]],"i")
                weights = np.array([.2,.3,.5,.8])+phi[arcs[:,3]]-phi[[0,0,1,2]]
                m = SimpleNamespace(cfg={"beam":50,"max-active":10,"min-active":0},
                    pdf=np.array([-1,0,1],"i"),silent=np.zeros(3,bool),
                    arcs=arcs,offsets=np.array([0,2,3,4,4,4],"i"),start=start*5,
                    weights=weights.astype("f"),lm=current,
                    final=(np.array([np.inf]*3+[0.,0.])-phi).astype("f"))
                dec = Decoder(m)
                dec.step(np.array([.3,.1],"f"))
                dec.step(np.array([0.,.1],"f"))
                scores = dict(zip(dec.states[:dec.n]%5,dec.final_costs()))
                expected = -.7 + scale*math.log(p_ba/p_ab)
                worst = max(worst,abs(float(scores[3]-scores[4])-expected))
    return worst


class ScaleTest(unittest.TestCase):
    def test_scale(self):
        self.assertLess(check(),2e-6)


if __name__=="__main__":
    error = check()
    print(error)
    assert error<2e-6
