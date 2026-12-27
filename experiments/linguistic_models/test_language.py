"""Проверки на искусственном словаре без локальных данных."""
import math
import unittest
from itertools import product
from types import SimpleNamespace
import numpy as np
from ruasr2.decoder import Decoder
from ruasr2.openfst import match
from .language import build, scaled, validate


class LanguageTests(unittest.TestCase):
    def test_manual(self):
        validate()

    def test_histories(self):
        train = [[1,2,3,1],[2,1,1],[3,2],[1,1,1]]
        for order in range(4):
            start,lm = build([1,2,3,4],train,order,3.)
            for sent in product(range(1,5),repeat=4):
                history = [0]
                state = start
                for word in (*sent,-1):
                    prob = .2
                    for n in range(order):
                        if n>len(history):
                            break
                        ctx = history[len(history)-n:]
                        cont = []
                        for line in train:
                            line = [0,*line,-1]
                            cont.extend(line[i] for i in range(max(n,1),len(line))
                                        if line[i-n:i]==ctx)
                        prob = (cont.count(word)+3*prob)/(len(cont)+3)
                    if word==-1:
                        cost = float(lm[-1][state])
                    else:
                        state,cost = match(lm,state,word)
                    self.assertAlmostEqual(math.exp(-cost),prob,places=6)
                    history.append(word)
            self.assertEqual(match(lm,start,99)[0],-1)

    def test_decoder_paths(self):
        # Два пути AB и AA с одинаковой акустикой. Decoder вычитает
        # общую константу каждого кадра, сравниваем разность стоимостей.
        start,lm = build([1,2],[[1,2],[1,1]],3,3.)
        for phi in [np.zeros(4),np.array([0.,2.,-1.,3.])]:
            arcs = np.array([[1,1,0,1],[1,2,0,2],[1,1,0,3]],'i')
            m = SimpleNamespace(cfg={'beam':30,'max-active':10,'min-active':0},
                pdf=np.array([-1,0],'i'),silent=np.array([False,False]),
                arcs=arcs,offsets=np.array([0,1,3,3,3],'i'),start=start*4,
                weights=np.array([phi[1],phi[2]-phi[1],phi[3]-phi[1]],'f'),
                final=np.array([np.inf,np.inf,-phi[2],-phi[3]],'f'),
                lm=scaled(lm,1.5,.4))
            d = Decoder(m)
            for _ in range(2):
                d.step(np.zeros(1,'f'))
            costs = dict(zip(d.states[:d.n]%4,d.final_costs()))
            # P(A|BOS,A)=13/30, P(EOS|AA)=1/2
            expected = 1.5*math.log((13/30*.5)/(11/30*.625))
            self.assertAlmostEqual(costs[2]-costs[3],expected,places=6)
