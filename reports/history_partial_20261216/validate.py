"""Check the constrained solve, deterministic degeneration and physical metric on synthetic blocks."""
import torch
from controlled import compare, flatten_step, geometry, inner, normalized, weight_norm


def numerical_check(device="cpu"):
    gen = torch.Generator(device=device).manual_seed(780)
    def draw(*s):
        return torch.randn(*s, dtype=torch.float64, generator=gen, device=device)
    n, r = 8, 32
    I = torch.eye(r, dtype=torch.double, device=device).expand(n, r, r)
    d = draw(n, 80, r)
    d[2].zero_()
    d[3, :, -1].zero_()
    x = draw(n, r, r)
    H = x@x.mT
    H[1] = I[1]
    H[4].zero_()
    a = draw(n, r, r)
    G = I + .013*(a@a.mT)
    G[0] = I[0]
    P, X, _ = normalized(H, list(range(n)), 1, 3)
    assert torch.allclose(P@P, P) and torch.allclose(X@X, X)
    assert torch.allclose(P.diagonal(dim1=-2, dim2=-1).sum(-1), X.diagonal(dim1=-2, dim2=-1).sum(-1))
    flat, rho, ranks = flatten_step(d, G)
    values = {}
    for mode in ("E", "H", "U", "X", "D"):
        J = X if mode == "X" else P
        y, good, err, _ = compare(d, flat, rho, ranks, G, geometry(G, J), mode)
        values[mode] = y
        assert torch.isfinite(y).all() and torch.allclose(weight_norm(y, G), rho, atol=1e-9)
        if mode in ("H", "U", "X"):
            assert good.tolist() == [True, False, False, False, False, True, True, True]
            assert torch.equal(y[~good], flat[~good])
            assert err.max() < 1e-9
        if mode in ("H", "X"):
            assert torch.allclose(y@J, flat@J, atol=1e-9)
            assert ((y@J).mT@(y@(I-J)))[good].abs().max() < 1e-8
            assert (weight_norm(y-d, G) <= weight_norm(flat-d, G)+1e-8).all()
    yh, yu = values["H"], values["U"]
    assert torch.allclose(inner(yh@G, flat), inner(yu@G, flat), atol=1e-8)
    assert not torch.allclose(yh, yu)
    # Independent SVD expression when G is the identity.
    u, s, vh = torch.linalg.svd(d[0], full_matrices=False)
    Q = u@vh
    A = vh.mT@torch.diag(s)@vh
    R = I[0]-P[0]
    T = R@A@R
    a0 = rho[0]/(r**.5)
    ref = a0*Q@(P[0] + R.trace().sqrt()*T/T.norm())
    diff = (ref-yh[0]).abs().max()
    assert diff < 1e-8
    # A simultaneous coordinate rotation leaves the physical output invariant.
    O = torch.linalg.qr(draw(n, r, r))[0]
    g = O.mT@G@O
    q, norms, rank = flatten_step(d@O, g)
    rot = compare(d@O, q, norms, rank, g, geometry(g, O.mT@P@O), "H")[0]
    assert torch.allclose(rot[good], (yh@O)[good], atol=1e-8)
    return float(diff)


if __name__ == "__main__":
    print(numerical_check())
