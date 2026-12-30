"""One task-start teacher per period. The optimizer and its step logic are unchanged."""
import copy
import torch
import torch.nn.functional as F


def objective(z, teacher, rows, y, scale=16.0):
    assert not teacher.requires_grad and z.shape == teacher.shape and z.ndim == 2
    logits = scale * F.linear(z, F.normalize(rows, dim=1))
    ce = F.cross_entropy(logits, y)
    distance = (z - teacher).square().sum(dim=1).mean()
    loss = ce + distance
    if not torch.isfinite(loss):
        raise FloatingPointError('nonfinite objective')
    return loss, ce, distance


class TeacherMixin:
    def begin(self):
        assert self.s['task'] >= 1 and self.cfg['head_protocol'] == 'unified'
        assert self.cfg['cosine_scale'] == 16 and self.cfg['cpt'] == 20
        assert self.cfg['rounds'] == 5
        assert all(not b.count_nonzero() for b in self.model.b_parameters())
        assert all(not a.collect for a in self.model.adapters.values())
        self.teacher = copy.deepcopy(self.model.backbone).requires_grad_(False).eval()
        self.fingerprint = [v._version for v in self.teacher.parameters()]
        assert all(s.data_ptr() != t.data_ptr() and torch.equal(s, t)
                   for s,t in zip(self.model.backbone.parameters(), self.teacher.parameters(), strict=True))
        self.totals = torch.zeros(5, 2, device=self.device, dtype=torch.float64)
        self.seen = [0] * 5
        self.batches = [0] * 5

    def backward_loss(self, x, y):
        assert self.s['task'] >= 1 and not self.teacher.training
        j = self.s['round']
        with torch.no_grad():
            ref = F.normalize(self.teacher.forward_features(x)[:, 0], dim=1)
        z = F.normalize(self.model.backbone.forward_features(x)[:, 0], dim=1)
        loss, ce, distance = objective(z, ref, self.model.rows[-1], y - 20 * self.s['task'])
        if not sum(self.seen):
            self.first = distance.item()
            assert self.first <= 1e-8, ('teacher initialization',self.first)
        loss.backward()
        self.totals[j] += torch.stack([ce.detach(),distance.detach()]).double() * len(y)
        self.seen[j] += len(y)
        self.batches[j] += 1
        return loss

    def finish(self, groups):
        assert all(not x.training for x in self.teacher.modules())
        assert all(not p.requires_grad and p.grad is None for p in self.teacher.parameters())
        assert self.fingerprint == [p._version for p in self.teacher.parameters()]
        assert self.seen == [5 * sum(map(len, groups))] * 5
        assert self.batches == [5 * sum((len(g) + 15)//16 for g in groups)] * 5
        rounds = [dict(round=j+1, seen=n, steps=self.batches[j],
                       cross_entropy=ce/n, squared_distance=d/n)
                  for j, ((ce,d), n) in enumerate(zip(self.totals.tolist(), self.seen, strict=True))]
        assert all(v['squared_distance'] > 0 for v in rounds)
        del self.teacher, self.totals, self.fingerprint
        return dict(rounds=rounds, teacher_visits=sum(self.seen), optimizer_steps=sum(self.batches),
                    first=self.first, coefficient=1., frozen=True)
