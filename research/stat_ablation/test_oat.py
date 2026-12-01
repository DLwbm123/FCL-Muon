import math
import unittest

import torch

from .oat import finalize, fit_grid, lda, local_sums, mahalanobis_min, select_bandwidth
from .statistics import local_packet, merge, projection
from .oat_oracle import dense_packets, oracle
from types import SimpleNamespace


class OATTests(unittest.TestCase):
    def setUp(self):
        self.rng = torch.Generator().manual_seed(417)
        self.z0 = self.rand(320,8)
        self.r = projection(8,3)
        self.z = self.z0 + self.z0 @ self.r @ self.rand(3,8) + self.rand(1,8)
        self.means = self.rand(4,8)
        self.model = lda(self.means,torch.eye(8,dtype=torch.float64),10)
        self.bands = (math.inf,8.,2.,.5,.125)

    def rand(self,*size):
        return torch.randn(*size,dtype=torch.float64,generator=self.rng)

    def test_scale_invariance(self):
        p = local_sums(self.z0,self.z,self.r,self.model,self.bands)[8.]
        scaled = {k: x*(7.3**2 if k=="S0_2" else 7.3) for k,x in p.items()}
        a, b = finalize(p,self.r), finalize(scaled,self.r)
        for x,y in zip(a[:2],b[:2],strict=True):
            torch.testing.assert_close(x,y,rtol=1e-11,atol=1e-11)
        self.assertAlmostEqual(a[2],b[2],places=10)

    def test_likelihood_distance(self):
        d = self.z0[:,None,:]-self.means[None,:,:]
        expected = ((d @ self.model[0])*d).sum(-1).amin(1)
        torch.testing.assert_close(mahalanobis_min(self.z0,*self.model),expected,rtol=1e-13,atol=1e-11)

    def test_federated_sums_and_ess(self):
        packets = [local_sums(a,b,self.r,self.model,self.bands)
                   for a,b in zip(self.z0.chunk(5),self.z.chunk(5),strict=True)]
        split = fit_grid(packets,self.r)
        pooled = fit_grid([local_sums(self.z0,self.z,self.r,self.model,self.bands)],self.r)
        for band in split:
            for x,y in zip(split[band][:2],pooled[band][:2],strict=True):
                torch.testing.assert_close(x,y,rtol=1e-10,atol=1e-11)
            self.assertAlmostEqual(split[band][2],pooled[band][2],places=10)
        self.assertAlmostEqual(split[math.inf][2],len(self.z0))
        weights = torch.exp(-(mahalanobis_min(self.z0,*self.model)-8)/16)
        self.assertAlmostEqual(split[8.][2],float(weights.sum().square()/weights.square().sum()))
        self.assertEqual(select_bandwidth(split,3),min(k for k,v in split.items() if v[2]>=30))

    def test_infinite_bandwidth_matches_unrounded_transport(self):
        h = self.z0 @ self.r
        delta = self.z-self.z0
        hc, dc = h-h.mean(0), delta-delta.mean(0)
        packet = dict(n=torch.tensor(float(len(h)),dtype=torch.float64),hm=h.mean(0),dm=delta.mean(0),
                      hh=hc.T @ hc,dh=dc.T @ hc,counts=torch.tensor([len(h)],dtype=torch.float64),
                      means=self.z.mean(0)[None,:],scatter=torch.eye(8,dtype=torch.float64))
        _,_,_,_,legacy = merge([packet],None,self.r,return_map=True)
        result = fit_grid([local_sums(self.z0,self.z,self.r,self.model,(math.inf,))],self.r)[math.inf]
        for a,b in zip(legacy,result[:2],strict=True):
            torch.testing.assert_close(a,b,rtol=1e-11,atol=1e-11)

    def test_scatter_control_changes_only_scatter(self):
        labels=torch.arange(len(self.z))%4
        clients=list(zip(self.z.chunk(2),labels.chunk(2),strict=True))
        packets=[local_packet(x,x,y,4,self.r,rank=2)[0] for x,y in clients]
        plain=dense_packets(packets,clients,0,4)
        for low,dense in zip(packets,plain,strict=True):
            self.assertTrue(all(torch.equal(dense[k],v) for k,v in low.items() if k!="scatter"))
            self.assertFalse(torch.equal(dense["scatter"],low["scatter"]))
        pilot=SimpleNamespace(cfg={"cpt":4,"head_rank":2},R=self.r)
        _,_,heads=oracle(pilot,[clients],matched_dense=True)
        _,w,b,_=merge(plain,None,self.r)
        torch.testing.assert_close(w,heads["oracle"][0],rtol=0,atol=0)
        torch.testing.assert_close(b,heads["oracle"][1],rtol=0,atol=0)

    def test_mixture_shift_reduces_old_mean_error_under_ess_gate(self):
        a,b = .1*self.rand(1200,8), .1*self.rand(22800,8)
        b[:,0]+=4
        z0 = torch.cat((a,b))
        z=z0.clone()
        z[:len(a),1]+=1
        z[len(a):,1]+=5
        old = torch.zeros(1,8,dtype=torch.float64)
        model = lda(old,torch.eye(8,dtype=torch.float64),1,ridge=0)
        grid = fit_grid([local_sums(z0,z,self.r,model,self.bands)],self.r)
        errors = [float((offset-z[:len(a)].mean(0)).norm())
                  for t,offset,ess in grid.values() if ess>=30]
        self.assertTrue(all(a>b for a,b in zip(errors[:2],errors[1:3],strict=True)),errors)
