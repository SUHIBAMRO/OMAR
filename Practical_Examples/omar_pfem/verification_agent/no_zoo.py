"""Neural-operator architectures, fair tuning and full-QoI evaluation on the dataset platform
(16 Dec 2026; reply of Professor Rabczuk of 5 Dec, point 2: why DeepONet outperforms Transolver,
stronger architectures, fair optimisation, comparison beyond the mean displacement L2 error).

Same inputs for every architecture: the node coordinates (normalised by the class box), the class
parameters (normalised to [0, 1]) and three boundary flags per node (on a Dirichlet support, on a
loaded edge, on another boundary). The loss is the relative error in the finite-element L2 norm of
each sample's reference mesh (quadrature of order 6 on the isoparametric P2 triangles), optionally
plus the relative H1-seminorm error ("l2h1"), so that graded meshes do not over-weight the refined
corner regions as a nodal loss does.

Architectures (all written here, in plain PyTorch, so that the cluster needs no new package):
  deeponet     branch MLP on the parameters, trunk MLP on coordinates and flags (the baseline of
               3-4 Dec, now with the common inputs and the FE-norm loss)
  deeponet_ff  DeepONet with a random-Fourier-feature trunk (local features, Wang et al. 2021)
  transolver   Transolver (Wu et al. 2024), physics attention with masks so that samples of
               different meshes can be batched
  transolver_film  Transolver whose blocks are modulated by the parameters (FiLM), i.e. global
               conditioning as in DeepONet's branch, instead of parameters as node features only
  lno          Latent Neural Operator (Wang & Wang 2024): points -> M latent tokens, a standard
               transformer on the latents, latents -> points by cross-attention
  gnot         GNOT-style transformer (Hao et al. 2023): linear cross-attention from the points
               to the inputs (parameters and boundary nodes), linear self-attention, mixture of
               expert MLPs gated by the coordinates
  mgn          MeshGraphNet (Pfaff et al. 2021): message passing on the P2 mesh graph

    python -m omar_pfem.verification_agent.no_zoo hpo   <arch> [--device cuda]
    python -m omar_pfem.verification_agent.no_zoo final <arch> <class> --seed S [--loss l2|l2h1] [--train train_L8]
    python -m omar_pfem.verification_agent.no_zoo curve <arch> --n N --seed S      (class A, N train)
    python -m omar_pfem.verification_agent.no_zoo job <don|tra|lg|mgn>             (one cluster job)
    python -m omar_pfem.verification_agent.no_zoo compact                           (summary to paste)
"""
import argparse
import glob
import json
import math
import os
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "no_zoo_runs")
CLASSES = ("class_A", "B_nh_cook", "C_nh_l_bracket", "D_nh_two_holes", "E_nh_square_hole",
           "F_nh_notched_bar", "G_nh_stepped_plate", "H_nh_beam_hole")
HPO_CLASSES = ("class_A", "C_nh_l_bracket", "G_nh_stepped_plate")
ARCHS = ("deeponet", "deeponet_ff", "transolver", "transolver_film", "lno", "gnot", "mgn",
         # round Z2 (18 Dec): the CRASHTRAL baselines (appended, so the random-search seeds of the others stay)
         "transolver_pp", "transolver3", "geotransolver", "mgn_t", "smart")
GRAPH_ARCHS = ("mgn", "mgn_t")
DIM = 2                   # 20 Dec: spatial dimension (no_zoo3d sets 3); in 2D every model is exactly as before
ARCHS_3D = ("deeponet", "deeponet_ff", "transolver_film", "lno", "mgn_t")
HPO_TRIALS, HPO_EPOCHS, FINAL_EPOCHS = 8, 100, 400
KEY = {"class_A": "A_nh_plate_hole"}


# ================================================================== data ============================
def fe_ops(nodes, elems, order=6):
    """Isoparametric P2 operators at the quadrature points of each element: value matrix Nm and
    gradient matrices Gx, Gy (scipy CSR, rows = quadrature points, columns = nodes) and weights.
    Node order of the elements: 3 vertices, then the edges (0,1), (1,2), (0,2) (scikit-fem P2)."""
    import scipy.sparse as sp
    from skfem.quadrature import get_quadrature
    from skfem.refdom import RefTri
    Xq, Wq = get_quadrature(RefTri, order)
    s, t = Xq
    l = 1 - s - t
    N = np.array([l * (2 * l - 1), s * (2 * s - 1), t * (2 * t - 1), 4 * s * l, 4 * s * t, 4 * t * l])
    dS = np.array([-(4 * l - 1), 4 * s - 1, 0 * s, 4 * (l - s), 4 * t, -4 * t])
    dT = np.array([-(4 * l - 1), 0 * s, 4 * t - 1, -4 * s, 4 * s, 4 * (l - t)])
    Xe = nodes[elems]                                   # (ne, 6, 2)
    J = np.stack([np.einsum("eac,aq->ecq", Xe, dS), np.einsum("eac,aq->ecq", Xe, dT)], -1)   # (ne,2,q,2)
    det = J[:, 0, :, 0] * J[:, 1, :, 1] - J[:, 0, :, 1] * J[:, 1, :, 0]                     # (ne, q)
    # grad N = J^-T [dS, dT]
    gx = (J[:, 1, :, 1][:, None] * dS[None] - J[:, 1, :, 0][:, None] * dT[None]) / det[:, None]
    gy = (-J[:, 0, :, 1][:, None] * dS[None] + J[:, 0, :, 0][:, None] * dT[None]) / det[:, None]
    ne, nq = det.shape
    rows = np.repeat(np.arange(ne * nq).reshape(ne, 1, nq), 6, 1)          # (ne, 6, q)
    cols = np.repeat(elems[:, :, None], nq, 2)
    shape = (ne * nq, len(nodes))

    def mat(v):
        return sp.csr_matrix((v.ravel(), (rows.ravel(), cols.ravel())), shape=shape)
    return {"N": mat(np.broadcast_to(N[None], (ne, 6, nq))), "Gx": mat(gx), "Gy": mat(gy),
            "w": (np.abs(det) * Wq[None]).ravel()}


def boundary_flags(desc, nodes, a):
    """(Nn, 3): on a Dirichlet support, on a loaded edge, on another boundary."""
    tol = 1e-6 * a

    def on_seg(P, A, B):
        A, B = np.asarray(A, float), np.asarray(B, float)
        d = B - A
        tt = np.clip(((P - A) @ d) / (d @ d), 0, 1)
        return np.hypot(*(P - A - tt[:, None] * d).T) < tol

    def on_poly(P, poly):
        poly = np.asarray(poly, float)
        m = np.zeros(len(P), bool)
        for k in range(len(poly)):
            m |= on_seg(P, poly[k], poly[(k + 1) % len(poly)])
        return m
    f = np.zeros((len(nodes), 3), np.float32)
    bnd = on_poly(nodes, desc["domain"]["outer"])
    for h in desc["domain"].get("holes", []):
        if "circle" in h:
            cx, cy, r = h["circle"]
            bnd |= np.abs(np.hypot(nodes[:, 0] - cx, nodes[:, 1] - cy) - r) < 1e-4 * a
        else:
            bnd |= on_poly(nodes, h["polygon"])
    for bc in desc["bcs"]:
        m = on_seg(nodes, *bc["segment"])
        f[m, 0 if bc["type"] in ("clamped", "symmetry") else 1] = 1
    f[bnd & (f[:, 0] == 0) & (f[:, 1] == 0), 2] = 1
    return f


class ClassData:
    """Train/test samples of one class with inputs, targets, FE operators and graphs."""

    def __init__(self, cls, n_train=None, train_split="train", extra_tests=True, extra_splits=(), test_split="test"):
        from omar_pfem.verification_agent import dataset_platform as P
        from omar_pfem.verification_agent import no_platform_models as NPM
        self.cls = cls
        self.ctx = NPM.Context(KEY.get(cls, cls)) if cls != "class_A" else _ContextA()
        tr = NPM.load(cls, train_split)
        if n_train is not None:
            tr = {k: (v[:n_train] if isinstance(v, (list, np.ndarray)) and k != "level" else v) for k, v in tr.items()}
        self.scale = float(np.sqrt(np.mean(np.concatenate([u.ravel() ** 2 for u in tr["u"]]))))
        desc = P.CLASSES[KEY.get(cls, cls)]["description"]
        self.samples = {}
        splits = [("train", tr), ("test", NPM.load(cls, test_split))]
        if extra_tests:                     # inference meshes other than the reference mesh (no_meshvar)
            for f in sorted(glob.glob(os.path.join(HERE, "no_runs", cls, "test_M*.npz"))):
                sp_ = os.path.basename(f)[:-4]
                splits.append((sp_, NPM.load(cls, sp_)))
        for sp_ in extra_splits:            # 22 Dec, round NB: further test samples on the reference mesh
            splits.append((sp_, NPM.load(cls, sp_)))
        self.extra_eval = tuple(extra_splits)
        self.train_split = train_split
        for split, S in splits:
            out = []
            for i in range(len(S["u"])):
                d = desc(S["params"][i])
                x, e, u = S["nodes"][i], S["elements"][i], S["u"][i]
                out.append({"x": x, "e": e, "u": u, "p": S["params"][i],
                            "xn": ((x - self.ctx.x0) / self.ctx.scale_x).astype(np.float32),
                            "pn": self.ctx.norm(S["params"][i]).astype(np.float32),
                            "flags": boundary_flags(d, x, self.ctx.scale_x), "ops": fe_ops(x, e)})
            self.samples[split] = out
        self.n_par = len(self.samples["train"][0]["pn"])


class _ContextA:
    """Class A (plate with a hole) predates the platform; same normalisation as no_models."""

    def __init__(self):
        from omar_pfem.verification_agent.no_data import BOX, NAMES
        self.lo = np.array([BOX[k][0] for k in NAMES])
        self.hi = np.array([BOX[k][1] for k in NAMES])
        self.x0, self.scale_x = np.zeros(2), 10.0

    def norm(self, P):
        return (np.asarray(P) - self.lo) / (self.hi - self.lo)


def graph_edges(elems):
    k = elems.shape[1]                                     # 6 (P2 triangle) or 10 (P2 tetrahedron)
    pairs = np.array([(i, j) for i in range(k) for j in range(k) if i != j])
    E = elems[:, pairs].reshape(-1, 2)
    return np.unique(E, axis=0)


# ================================================================== models ==========================
def build(arch, n_par, cfg):
    import torch
    import torch.nn as nn
    F = nn.functional
    w = cfg.get("width", 128)
    if DIM != 2 and arch not in ARCHS_3D:
        raise ValueError(f"{arch} is implemented in 2D only (3D: {ARCHS_3D})")
    n_in = DIM + n_par + 3

    def mlp(i, o, h=w, d=2, act=nn.GELU):
        layers, k = [], i
        for _ in range(d):
            layers += [nn.Linear(k, h), act()]
            k = h
        return nn.Sequential(*layers, nn.Linear(k, o))

    class DeepONet(nn.Module):
        def __init__(self, ff=False):
            super().__init__()
            self.ff = ff
            nt = DIM + 3
            if ff:
                self.register_buffer("B", torch.randn(DIM, cfg.get("ff_features", 64)) * cfg.get("ff_sigma", 4.0))
                nt = 2 * cfg.get("ff_features", 64) + DIM + 3
            d = cfg.get("depth", 4)
            self.branch, self.trunk = mlp(n_par, DIM * w, d=d), mlp(nt, w, d=d)
            self.bias = nn.Parameter(torch.zeros(DIM))

        def forward(self, b):
            x = b["x"]
            t = torch.cat([x, b["flags"]], -1)
            if self.ff:
                z = 2 * math.pi * x @ self.B
                t = torch.cat([torch.sin(z), torch.cos(z), t], -1)
            br = self.branch(b["p"]).view(-1, DIM, w)
            return torch.einsum("bcp,bnp->bnc", br, self.trunk(t)) + self.bias

    class PhysicsAttention(nn.Module):
        """Transolver physics attention with a point mask (Wu et al. 2024, Eq. 2-4)."""

        def __init__(self, heads, slices):
            super().__init__()
            self.h, self.dh = heads, w // heads
            self.fx, self.x = nn.Linear(w, w), nn.Linear(w, w)
            self.slice = nn.Linear(self.dh, slices)
            self.temp = nn.Parameter(torch.ones(1, heads, 1, 1) * 0.5)
            self.q, self.k, self.v = (nn.Linear(self.dh, self.dh, bias=False) for _ in range(3))
            self.out = nn.Linear(w, w)

        def forward(self, h, m):
            B, N, _ = h.shape
            fx = self.fx(h).view(B, N, self.h, self.dh).transpose(1, 2)        # B H N d
            xx = self.x(h).view(B, N, self.h, self.dh).transpose(1, 2)
            wts = torch.softmax(self.slice(xx) / self.temp.clamp(min=0.1), -1) * m[:, None, :, None]   # B H N S
            tok = torch.einsum("bhns,bhnd->bhsd", wts, fx) / (wts.sum(2)[..., None] + 1e-5)
            q, k, v = self.q(tok), self.k(tok), self.v(tok)
            tok = F.scaled_dot_product_attention(q, k, v)
            o = torch.einsum("bhsd,bhns->bhnd", tok, wts).transpose(1, 2).reshape(B, N, w)
            return self.out(o)

    class Transolver(nn.Module):
        def __init__(self, film=False):
            super().__init__()
            L, H, S = cfg.get("layers", 5), cfg.get("heads", 8), cfg.get("slices", 32)
            self.film = film
            self.pre = mlp(n_in, w, h=2 * w, d=1)
            self.att = nn.ModuleList([PhysicsAttention(H, S) for _ in range(L)])
            self.ln1 = nn.ModuleList([nn.LayerNorm(w) for _ in range(L)])
            self.ln2 = nn.ModuleList([nn.LayerNorm(w) for _ in range(L)])
            self.ff = nn.ModuleList([mlp(w, w, h=w * cfg.get("mlp_ratio", 1), d=1) for _ in range(L)])
            if film:
                self.mod = nn.ModuleList([mlp(n_par, 2 * w, d=2) for _ in range(L)])
            self.head = nn.Sequential(nn.LayerNorm(w), nn.Linear(w, DIM))

        def forward(self, b):
            m = b["mask"]
            h = self.pre(torch.cat([b["x"], b["pn_nodes"], b["flags"]], -1))
            for i in range(len(self.att)):
                h = h + self.att[i](self.ln1[i](h), m)
                h = h + self.ff[i](self.ln2[i](h))
                if self.film:
                    g, s = self.mod[i](b["p"]).chunk(2, -1)
                    h = h * (1 + g[:, None]) + s[:, None]
            return self.head(h)

    class LNO(nn.Module):
        def __init__(self):
            super().__init__()
            M, L, H = cfg.get("latents", 64), cfg.get("layers", 4), cfg.get("heads", 8)
            self.pre = mlp(n_in, w, h=2 * w, d=1)
            self.enc = nn.Linear(w, M)
            self.lat = nn.TransformerEncoder(nn.TransformerEncoderLayer(w, H, 2 * w, 0.0, batch_first=True,
                                                                        norm_first=True), L)
            self.q, self.k, self.v = nn.Linear(w, w), nn.Linear(w, w), nn.Linear(w, w)
            self.H = H
            self.head = mlp(2 * w, DIM, d=2)

        def forward(self, b):
            m = b["mask"]
            h = self.pre(torch.cat([b["x"], b["pn_nodes"], b["flags"]], -1))
            a = torch.softmax(self.enc(h), -1) * m[..., None]                          # B N M
            z = torch.einsum("bnm,bnd->bmd", a, h) / (a.sum(1)[..., None] + 1e-5)
            z = self.lat(z)
            B, N, _ = h.shape
            q = self.q(h).view(B, N, self.H, -1).transpose(1, 2)
            k = self.k(z).view(B, -1, self.H, w // self.H).transpose(1, 2)
            v = self.v(z).view(B, -1, self.H, w // self.H).transpose(1, 2)
            o = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, N, w)
            return self.head(torch.cat([h, o], -1))

    class LinearAttention(nn.Module):
        """Normalised linear attention of GNOT (softmax on queries and keys separately)."""

        def __init__(self, H):
            super().__init__()
            self.H = H
            self.q, self.k, self.v, self.o = (nn.Linear(w, w) for _ in range(4))

        def forward(self, xq, xkv, mkv):
            B, N, _ = xq.shape
            q = torch.softmax(self.q(xq).view(B, N, self.H, -1), -1)
            k = self.k(xkv).view(B, xkv.shape[1], self.H, -1)
            k = torch.softmax(k.masked_fill(mkv[..., None, None] == 0, -1e9), 1) * mkv[..., None, None]
            v = self.v(xkv).view(B, xkv.shape[1], self.H, -1)
            kv = torch.einsum("bmhd,bmhe->bhde", k, v)
            return self.o(torch.einsum("bnhd,bhde->bnhe", q, kv).reshape(B, N, w))

    class GNOT(nn.Module):
        def __init__(self):
            super().__init__()
            L, H, E = cfg.get("layers", 4), cfg.get("heads", 8), cfg.get("experts", 4)
            self.qe = mlp(2 + 3, w, d=2)
            self.pe = mlp(n_par, w, d=2)                                          # parameter token
            self.be = mlp(2 + 3 + n_par, w, d=2)                                  # boundary-node tokens
            self.cross = nn.ModuleList([LinearAttention(H) for _ in range(L)])
            self.self_ = nn.ModuleList([LinearAttention(H) for _ in range(L)])
            self.ln = nn.ModuleList([nn.LayerNorm(w) for _ in range(3 * L)])
            self.experts = nn.ModuleList([nn.ModuleList([mlp(w, w, d=1) for _ in range(E)]) for _ in range(L)])
            self.gate = nn.ModuleList([mlp(2, E, h=64, d=2) for _ in range(L)])
            self.head = mlp(w, 2, d=2)

        def forward(self, b):
            m, x = b["mask"], b["x"]
            h = self.qe(torch.cat([x, b["flags"]], -1))
            bm = m * (b["flags"].sum(-1) > 0).float()                             # boundary nodes as inputs
            kv = torch.cat([self.pe(b["p"])[:, None], self.be(torch.cat([x, b["flags"], b["pn_nodes"]], -1))], 1)
            mkv = torch.cat([torch.ones_like(bm[:, :1]), bm], 1)
            for i in range(len(self.cross)):
                h = h + self.cross[i](self.ln[3 * i](h), kv, mkv)
                h = h + self.self_[i](self.ln[3 * i + 1](h), h, m)
                g = torch.softmax(self.gate[i](x), -1)                            # B N E
                hn = self.ln[3 * i + 2](h)
                h = h + sum(g[..., e:e + 1] * ex(hn) for e, ex in enumerate(self.experts[i]))
            return self.head(h)

    class MGN(nn.Module):
        def __init__(self):
            super().__init__()
            K = cfg.get("steps", 12)
            self.ne = mlp(n_in, w, d=2)
            self.ee = mlp(3, w, d=2)
            self.em = nn.ModuleList([mlp(3 * w, w, d=2) for _ in range(K)])
            self.nm = nn.ModuleList([mlp(2 * w, w, d=2) for _ in range(K)])
            self.lne = nn.ModuleList([nn.LayerNorm(w) for _ in range(K)])
            self.lnn = nn.ModuleList([nn.LayerNorm(w) for _ in range(K)])
            self.head = mlp(w, 2, d=2)

        def forward(self, b):
            x = b["gx"]
            h = self.ne(torch.cat([x, b["gpn"], b["gflags"]], -1))
            s, r = b["edges"]
            d = x[r] - x[s]
            e = self.ee(torch.cat([d, d.norm(dim=-1, keepdim=True)], -1))
            for i in range(len(self.em)):
                e = e + self.lne[i](self.em[i](torch.cat([e, h[s], h[r]], -1)))
                agg = torch.zeros_like(h).index_add_(0, r, e)
                h = h + self.lnn[i](self.nm[i](torch.cat([h, agg], -1)))
            return self.head(h)

    # ---------------------------------------------------------------- round Z2 (18 Dec): the baselines of
    # CRASHTRAL (arXiv 2612.04257, Appendix H), re-implemented from those descriptions and the cited papers for
    # static, parameter-conditioned 2D problems; not the reference code. As in CRASHTRAL H.1, the attention
    # models are conditioned in every block by adaptive layer norm (AdaLN, rank 64) on the problem parameters.
    class AdaLN(nn.Module):
        def __init__(self, d, rank=64):
            super().__init__()
            self.ln = nn.LayerNorm(d, elementwise_affine=False)
            self.mod = nn.Sequential(nn.Linear(w, rank), nn.SiLU(), nn.Linear(rank, 2 * d))
            nn.init.zeros_(self.mod[-1].weight)
            nn.init.zeros_(self.mod[-1].bias)

        def forward(self, h, c):
            g, s = self.mod(c).chunk(2, -1)
            return self.ln(h) * (1 + g[:, None]) + s[:, None]

    def gumbel(shape, ref, training):
        """Gumbel noise; at evaluation from a fixed seed so that scores are reproducible (CRASHTRAL H.3)."""
        if training:
            u = torch.rand(shape, device=ref.device, dtype=ref.dtype)
        else:
            gen = torch.Generator(device=ref.device).manual_seed(0)
            u = torch.rand(shape, device=ref.device, dtype=ref.dtype, generator=gen)
        return -torch.log(-torch.log(u + 1e-8) + 1e-8)

    class EideticAttention(nn.Module):
        """Transolver++ physics attention (Luo et al. 2025): per-point adaptive temperature (clamped at 0.01),
        Gumbel-softmax slice weights, slice tokens from the input features."""

        def __init__(self, d, heads, slices):
            super().__init__()
            self.d, self.h, self.dh = d, heads, d // heads
            self.x = nn.Linear(d, d)
            self.slice = nn.Linear(self.dh, slices)
            self.temp0 = nn.Parameter(torch.ones(1, heads, 1, 1) * 0.5)
            self.ada_temp = nn.Linear(self.dh, 1)
            self.q, self.k, self.v = (nn.Linear(self.dh, self.dh, bias=False) for _ in range(3))
            self.out = nn.Linear(d, d)

        def forward(self, h, m):
            B, N, _ = h.shape
            xx = self.x(h).view(B, N, self.h, self.dh).transpose(1, 2)            # B H N d
            tau = (self.temp0 + self.ada_temp(xx)).clamp(min=0.01)
            lg = self.slice(xx)
            wts = torch.softmax((lg + gumbel(lg.shape, lg, self.training)) / tau, -1) * m[:, None, :, None]
            tok = torch.einsum("bhns,bhnd->bhsd", wts, xx) / (wts.sum(2)[..., None] + 1e-5)
            tok = F.scaled_dot_product_attention(self.q(tok), self.k(tok), self.v(tok))
            return self.out(torch.einsum("bhsd,bhns->bhnd", tok, wts).transpose(1, 2).reshape(B, N, self.d))

    class SliceDomainAttention(nn.Module):
        """Transolver-3 physics attention (Zhou et al. 2026): the feature projection is applied in the slice
        domain (after slicing) instead of on every node; mathematically the same map as Transolver's, cheaper
        per node. Its geometry tiling is a memory device for 1e5-1e7 nodes and is not needed here."""

        def __init__(self, heads, slices):
            super().__init__()
            self.h, self.dh = heads, w // heads
            self.x = nn.Linear(w, w)
            self.slice = nn.Linear(self.dh, slices)
            self.temp = nn.Parameter(torch.ones(1, heads, 1, 1) * 0.5)
            self.fx = nn.Linear(self.dh, self.dh)
            self.q, self.k, self.v = (nn.Linear(self.dh, self.dh, bias=False) for _ in range(3))
            self.out = nn.Linear(w, w)

        def forward(self, h, m):
            B, N, _ = h.shape
            hh = h.view(B, N, self.h, self.dh).transpose(1, 2)
            xx = self.x(h).view(B, N, self.h, self.dh).transpose(1, 2)
            wts = torch.softmax(self.slice(xx) / self.temp.clamp(min=0.01), -1) * m[:, None, :, None]
            tok = self.fx(torch.einsum("bhns,bhnd->bhsd", wts, hh) / (wts.sum(2)[..., None] + 1e-5))
            tok = F.scaled_dot_product_attention(self.q(tok), self.k(tok), self.v(tok))
            return self.out(torch.einsum("bhsd,bhns->bhnd", tok, wts).transpose(1, 2).reshape(B, N, w))

    class GatedGeoAttention(nn.Module):
        """GeoTransolver (Adams et al. 2025) as described in CRASHTRAL H.5: multi-scale ball-query features
        condition a gated physics attention. Our reading: the local context shifts the slice logits and gates
        the attention output."""

        def __init__(self, heads, slices, dc):
            super().__init__()
            self.pa = PhysicsAttention(heads, slices)
            self.cs = nn.Linear(dc, w)
            self.gate = nn.Linear(dc, w)

        def forward(self, h, m, c):
            return self.pa(h + self.cs(c), m) * torch.sigmoid(self.gate(c))

    class TransolverFamily(nn.Module):
        """Pre-norm blocks with AdaLN conditioning; kind = pp (Transolver++), t3 (Transolver-3), geo."""

        def __init__(self, kind):
            super().__init__()
            L, H, S = cfg.get("layers", 8), cfg.get("heads", 8), cfg.get("slices", 32)
            self.kind = kind
            self.pre = mlp(n_in, w, h=2 * w, d=1)
            self.cond = mlp(n_par, w, d=2)
            if kind == "geo":
                self.dl = cfg.get("local", 32)
                self.local = nn.ModuleList([mlp(3, self.dl, h=self.dl, d=2) for _ in range(2)])
                att = lambda: GatedGeoAttention(H, S, 2 * self.dl)
            elif kind == "pp":
                att = lambda: EideticAttention(w, H, S)
            else:
                att = lambda: SliceDomainAttention(H, S)
            self.att = nn.ModuleList([att() for _ in range(L)])
            self.n1 = nn.ModuleList([AdaLN(w) for _ in range(L)])
            self.n2 = nn.ModuleList([AdaLN(w) for _ in range(L)])
            self.ff = nn.ModuleList([mlp(w, w, h=w * cfg.get("mlp_ratio", 2), d=1) for _ in range(L)])
            self.head = nn.Sequential(nn.LayerNorm(w), nn.Linear(w, 2))

        def local_context(self, b):
            x = b["x"]
            feats = []
            for net, idx in zip(self.local, (b["nb0"], b["nb1"])):          # B N K, -1 = no neighbour
                valid = idx >= 0
                j = idx.clamp(min=0)
                B_, N_, K_ = j.shape
                xj = torch.gather(x, 1, j.reshape(B_, N_ * K_, 1).expand(-1, -1, 2)).view(B_, N_, K_, 2)
                d = (xj - x[:, :, None]) / b["ext"][:, None, None, None]
                f = net(torch.cat([d, d.norm(dim=-1, keepdim=True)], -1)).masked_fill(~valid[..., None], -1e4)
                feats.append(f.max(2).values.clamp(min=-1e3) * valid.any(-1, keepdim=True))
            return torch.cat(feats, -1)

        def forward(self, b):
            m = b["mask"]
            h = self.pre(torch.cat([b["x"], b["pn_nodes"], b["flags"]], -1))
            c = self.cond(b["p"])
            ctx = self.local_context(b) if self.kind == "geo" else None
            for i in range(len(self.att)):
                a = self.n1[i](h, c)
                h = h + (self.att[i](a, m, ctx) if self.kind == "geo" else self.att[i](a, m))
                h = h + self.ff[i](self.n2[i](h, c))
            return self.head(h)

    class MGNT(nn.Module):
        """MeshGraphNet-Transformer (Iparraguirre et al. 2026) as in CRASHTRAL H.8: 2 message-passing blocks,
        2 Transolver++ attention blocks at half width with a sinusoidal encoding of the rest position over 8
        octaves, 2 further message-passing blocks. Parameters enter through the node features, as in MGN."""

        def __init__(self):
            super().__init__()
            hw, H, S = w // 2, cfg.get("heads", 4), cfg.get("slices", 128)
            self.ne, self.ee = mlp(n_in, w, d=2), mlp(DIM + 1, w, d=2)
            self.em = nn.ModuleList([mlp(3 * w, w, d=2) for _ in range(4)])
            self.nm = nn.ModuleList([mlp(2 * w, w, d=2) for _ in range(4)])
            self.lne = nn.ModuleList([nn.LayerNorm(w) for _ in range(4)])
            self.lnn = nn.ModuleList([nn.LayerNorm(w) for _ in range(4)])
            self.down = nn.Linear(w + 16 * DIM, hw)
            self.att = nn.ModuleList([EideticAttention(hw, H, S) for _ in range(2)])
            self.la = nn.ModuleList([nn.LayerNorm(hw) for _ in range(4)])
            self.aff = nn.ModuleList([mlp(hw, hw, h=2 * hw, d=1) for _ in range(2)])
            self.up = nn.Linear(hw, w)
            self.head = mlp(w, DIM, d=2)

        def mp(self, i, h, e, s, r):
            e = e + self.lne[i](self.em[i](torch.cat([e, h[s], h[r]], -1)))
            agg = torch.zeros_like(h).index_add_(0, r, e)
            return h + self.lnn[i](self.nm[i](torch.cat([h, agg], -1))), e

        def forward(self, b):
            x = b["gx"]
            h = self.ne(torch.cat([x, b["gpn"], b["gflags"]], -1))
            s, r = b["edges"]
            d = x[r] - x[s]
            e = self.ee(torch.cat([d, d.norm(dim=-1, keepdim=True)], -1))
            for i in range(2):
                h, e = self.mp(i, h, e, s, r)
            fr = 2.0 ** torch.arange(8, device=x.device) * math.pi
            z = (x[..., None] * fr).flatten(1)
            a = self.down(torch.cat([h, torch.sin(z), torch.cos(z)], -1))
            outs = []
            for g in a.split(b["sizes"]):
                g = g[None]
                mm = torch.ones(g.shape[:2], device=g.device)
                for k in range(2):
                    g = g + self.att[k](self.la[2 * k](g), mm)
                    g = g + self.aff[k](self.la[2 * k + 1](g))
                outs.append(g[0])
            h = h + self.up(torch.cat(outs))
            for i in range(2, 4):
                h, e = self.mp(i, h, e, s, r)
            return self.head(h)

    class SMART(nn.Module):
        """SMART (Hagnberger and Niepert 2026) as described in CRASHTRAL H.7: the geometry is pooled into a
        fixed set of latent tokens; queries are decoded by cross-attention to them; encoder and decoder blocks
        are tied (the same cross-attention weights encode and decode); FiLM conditioning. Our reading: latent
        seeds by farthest-point sampling, nodes pooled to their nearest seed."""

        def __init__(self):
            super().__init__()
            L, H = cfg.get("blocks", 6), cfg.get("heads", 4)
            self.H = H
            self.pre = mlp(n_in, w, h=2 * w, d=1)
            self.ca = nn.ModuleList([nn.MultiheadAttention(w, H, batch_first=True) for _ in range(L)])
            self.sa = nn.ModuleList([nn.TransformerEncoderLayer(w, H, 2 * w, 0.0, batch_first=True, norm_first=True)
                                     for _ in range(L)])
            self.lq = nn.ModuleList([nn.LayerNorm(w) for _ in range(L)])
            self.lk = nn.ModuleList([nn.LayerNorm(w) for _ in range(L)])
            self.film = nn.ModuleList([mlp(n_par, 2 * w, d=2) for _ in range(L)])
            self.head = nn.Sequential(nn.LayerNorm(w), nn.Linear(w, 2))

        def forward(self, b):
            m = b["mask"]
            g = self.pre(torch.cat([b["x"], b["pn_nodes"], b["flags"]], -1))
            cell, lm = b["cell"], b["lmask"]                                   # B N (latent index), B M
            M = lm.shape[1]
            oh = F.one_hot(cell.clamp(min=0), M).float() * (cell >= 0).float()[..., None] * m[..., None]
            z = torch.einsum("bnm,bnd->bmd", oh, g) / (oh.sum(1)[..., None] + 1e-5)
            q = g
            for i in range(len(self.ca)):
                gm, sh = self.film[i](b["p"]).chunk(2, -1)
                z = z + self.ca[i](self.lq[i](z), self.lk[i](g), self.lk[i](g), key_padding_mask=m == 0,
                                   need_weights=False)[0]
                z = self.sa[i](z, src_key_padding_mask=lm == 0)
                z = z * (1 + gm[:, None]) + sh[:, None]
                q = q + self.ca[i](self.lq[i](q), self.lk[i](z), self.lk[i](z), key_padding_mask=lm == 0,
                                   need_weights=False)[0]
            return self.head(q)

    return {"deeponet": lambda: DeepONet(False), "deeponet_ff": lambda: DeepONet(True),
            "transolver": lambda: Transolver(False), "transolver_film": lambda: Transolver(True),
            "lno": LNO, "gnot": GNOT, "mgn": MGN,
            "transolver_pp": lambda: TransolverFamily("pp"), "transolver3": lambda: TransolverFamily("t3"),
            "geotransolver": lambda: TransolverFamily("geo"), "mgn_t": MGNT, "smart": SMART}[arch]()


SPACE = {   # random-search spaces, same number of trials for every architecture
    "common": {"lr": [3e-4, 1e-3, 3e-3], "wd": [0.0, 1e-5, 1e-4], "batch": [1, 4, 8]},
    "deeponet": {"width": [64, 128, 256], "depth": [3, 4, 6]},
    "deeponet_ff": {"width": [128, 256], "depth": [3, 4], "ff_features": [32, 64, 128], "ff_sigma": [1.0, 2.0, 4.0, 8.0]},
    "transolver": {"width": [64, 128, 192], "layers": [3, 5, 8], "slices": [16, 32, 64], "mlp_ratio": [1, 2]},
    "transolver_film": {"width": [64, 128, 192], "layers": [3, 5, 8], "slices": [16, 32, 64], "mlp_ratio": [1, 2]},
    "lno": {"width": [64, 128, 192], "layers": [2, 4, 6], "latents": [32, 64, 128]},
    "gnot": {"width": [64, 128, 192], "layers": [2, 3, 4], "experts": [2, 4]},
    "mgn": {"width": [64, 128], "steps": [6, 10, 15]},
    "transolver_pp": {"width": [64, 128, 192], "layers": [4, 8], "slices": [16, 32, 64], "mlp_ratio": [1, 2]},
    "transolver3": {"width": [64, 96, 128], "layers": [8, 16, 24], "slices": [32, 64], "mlp_ratio": [2]},
    "geotransolver": {"width": [64, 128, 192], "layers": [3, 5, 8], "slices": [32, 64, 128], "mlp_ratio": [2, 4]},
    "mgn_t": {"width": [64, 128, 192], "slices": [32, 64, 128]},
    "smart": {"width": [64, 128, 192], "blocks": [4, 6, 10], "latents": [64, 128, 256]},
}
DEFAULT = {"deeponet": {"width": 128, "depth": 4}, "transolver": {"width": 128, "layers": 5, "slices": 32, "mlp_ratio": 1},
           # round Z2: trial 0 = the published configuration of CRASHTRAL Appendix H at a width of 128 (64 for
           # the 24-layer Transolver-3), so that the published setting is always among the 8 trials
           "transolver_pp": {"width": 128, "layers": 8, "slices": 32, "mlp_ratio": 2},
           "transolver3": {"width": 64, "layers": 24, "slices": 64, "mlp_ratio": 2},
           "geotransolver": {"width": 128, "layers": 5, "slices": 128, "mlp_ratio": 4},
           "mgn_t": {"width": 128, "slices": 128},
           "smart": {"width": 128, "blocks": 10, "latents": 256}}


def configs(arch, n, seed=0):
    rng = np.random.default_rng(1000 + ARCHS.index(arch) + seed)
    sp = SPACE["common"] | SPACE[arch]
    out = []
    if arch in DEFAULT:                                   # the configuration of 3-4 Dec is always trial 0
        out.append({"lr": 1e-3, "wd": 0.0, "batch": 1} | DEFAULT[arch])
    while len(out) < n:
        c = {k: v[rng.integers(len(v))] for k, v in sp.items()}
        if c not in out:
            out.append({k: (float(v) if isinstance(v, (float, np.floating)) else int(v)) for k, v in c.items()})
    return out


# ================================================================== training ========================
def _to_torch(s, device):
    import torch

    def sp(M):
        M = M.tocoo()
        return torch.sparse_coo_tensor(np.vstack([M.row, M.col]), M.data.astype(np.float32), M.shape).coalesce().to(device)
    if "_t" not in s or s["_t"]["device"] != device:
        o = s["ops"]
        s["_t"] = {"device": device, "N": sp(o["N"]), "Gx": sp(o["Gx"]), "Gy": sp(o["Gy"]),
                   "w": torch.tensor(o["w"], dtype=torch.float32, device=device)}
        if "Gz" in o:                                       # 3D (no_zoo3d)
            s["_t"]["Gz"] = sp(o["Gz"])
    return s["_t"]


def fe_errors(pred, s, scale, device):
    """Relative L2 and H1-seminorm errors of a nodal prediction (torch, scaled units)."""
    import torch
    T = _to_torch(s, device)
    y = torch.tensor(s["u"] / scale, dtype=torch.float32, device=device)
    d = pred - y
    def nrm(f, M):
        return (torch.sparse.mm(M, f) ** 2).sum(1) @ T["w"]
    l2 = (nrm(d, T["N"]) / nrm(y, T["N"])).sqrt()
    h1 = ((nrm(d, T["Gx"]) + nrm(d, T["Gy"])) / (nrm(y, T["Gx"]) + nrm(y, T["Gy"]))).sqrt()
    if "Gz" in T:                                           # 3D: the same seminorm with the z-derivatives
        h1 = ((nrm(d, T["Gx"]) + nrm(d, T["Gy"]) + nrm(d, T["Gz"]))
              / (nrm(y, T["Gx"]) + nrm(y, T["Gy"]) + nrm(y, T["Gz"]))).sqrt()
    return l2, h1


def make_batch(samples, arch, device):
    import torch
    B = len(samples)
    if arch in GRAPH_ARCHS:
        xs, ps, fs, es, off = [], [], [], [], 0
        for s in samples:
            xs.append(s["xn"])
            ps.append(np.broadcast_to(s["pn"], (len(s["xn"]), len(s["pn"]))))
            fs.append(s["flags"])
            if "edges" not in s:
                s["edges"] = graph_edges(s["e"])
            es.append(s["edges"] + off)
            off += len(s["xn"])
        t = lambda a: torch.tensor(np.concatenate(a), dtype=torch.float32, device=device)
        E = torch.tensor(np.concatenate(es).T, dtype=torch.long, device=device)
        return {"gx": t(xs), "gpn": t(ps), "gflags": t(fs), "edges": E, "sizes": [len(s["xn"]) for s in samples]}
    N = max(len(s["xn"]) for s in samples)
    P = len(samples[0]["pn"])
    x = np.zeros((B, N, samples[0]["xn"].shape[1]), np.float32)
    fl = np.zeros((B, N, 3), np.float32)
    m = np.zeros((B, N), np.float32)
    for k, s in enumerate(samples):
        n = len(s["xn"])
        x[k, :n], fl[k, :n], m[k, :n] = s["xn"], s["flags"], 1
    p = np.array([s["pn"] for s in samples], np.float32)
    t = lambda a: torch.tensor(a, device=device)
    out = {"x": t(x), "flags": t(fl), "mask": t(m), "p": t(p),
           "pn_nodes": t(np.broadcast_to(p[:, None], (B, N, P)).copy()), "sizes": [len(s["xn"]) for s in samples]}
    if arch == "geotransolver":                     # multi-scale ball query (CRASHTRAL H.5: radii 0.05, 0.25 of the
        nb = [np.full((B, N, k), -1, np.int64) for k in (8, 32)]          # extent; first 8 / 32 points inside)
        ext = np.zeros(B, np.float32)
        for k, s in enumerate(samples):
            if "_ball" not in s:
                from scipy.spatial import cKDTree
                xx = s["xn"]
                L = float(np.max(xx.max(0) - xx.min(0)))
                tree = cKDTree(xx)
                s["_ball"] = (L, [])
                for r, K in ((0.05, 8), (0.25, 32)):
                    a_ = np.full((len(xx), K), -1, np.int64)
                    for i, lst in enumerate(tree.query_ball_point(xx, r * L)):
                        lst = sorted(j for j in lst if j != i)[:K]
                        a_[i, :len(lst)] = lst
                    s["_ball"][1].append(a_)
            n = len(s["xn"])
            ext[k] = s["_ball"][0]
            for q in range(2):
                nb[q][k, :n] = s["_ball"][1][q]
        out |= {"nb0": t(nb[0]), "nb1": t(nb[1]), "ext": t(ext)}
    if arch == "smart":                             # latent seeds: farthest-point sampling, nodes to nearest seed
        cells = np.full((B, N), -1, np.int64)
        Ms = []
        for k, s in enumerate(samples):
            if "_cells" not in s or s["_cells"][0] != s.get("_latents"):
                xx = s["xn"]
                M = min(int(s.get("_latents", 128)), len(xx))
                sel = [0]
                d = np.linalg.norm(xx - xx[0], axis=1)
                for _ in range(M - 1):
                    sel.append(int(np.argmax(d)))
                    d = np.minimum(d, np.linalg.norm(xx - xx[sel[-1]], axis=1))
                from scipy.spatial import cKDTree
                s["_cells"] = (s.get("_latents"), cKDTree(xx[sel]).query(xx)[1].astype(np.int64), M)
            cells[k, :len(s["xn"])] = s["_cells"][1]
            Ms.append(s["_cells"][2])
        lm = np.zeros((B, max(Ms)), np.float32)
        for k, M in enumerate(Ms):
            lm[k, :M] = 1
        out |= {"cell": t(cells), "lmask": t(lm)}
    return out


def split_out(out, b, arch):
    if arch in GRAPH_ARCHS:
        return list(out.split(b["sizes"]))
    return [out[k, :n] for k, n in enumerate(b["sizes"])]


def train_eval(D, arch, cfg, train_idx, eval_split, eval_idx, epochs, seed, device, loss="l2", log=print,
               save_pred=None, snap_every=None, val_split=None, keep_model=False, extra_loss=None, data_weight=1.0):
    """snap_every / val_split / keep_model (22 Dec, round V4; all off by default, behaviour then unchanged):
    every snap_every epochs the mean validation L2/H1 on D.samples[val_split] is recorded (r["val_curve"]) and a
    CPU copy of the weights is kept (r["_snapshots"], not serialised); the validation time is excluded from
    train_seconds and reported as val_seconds; keep_model returns the trained model as r["_model"].
    extra_loss / data_weight (22 Dec, physics-informed baselines; off by default): the loss of a training sample
    becomes data_weight * (data loss) + extra_loss(train index, prediction in scaled units)."""
    import torch
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    if arch == "smart":                                   # number of latent tokens, read by make_batch
        for sp_ in D.samples.values():
            for s_ in sp_:
                s_["_latents"] = cfg.get("latents", 128)
    model = build(arch, D.n_par, cfg).to(device)
    n_param = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    bs = cfg["batch"]
    spe = math.ceil(len(train_idx) / bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, cfg["lr"], total_steps=epochs * spe, pct_start=0.05)
    sync = (lambda: torch.cuda.synchronize()) if device.startswith("cuda") else (lambda: None)
    tr = D.samples["train"]
    hist = []
    snaps, vcurve, t_val = [], [], 0.0
    sync()
    t0 = time.perf_counter()
    for ep in range(epochs):
        model.train()
        tot = 0.0
        perm = rng.permutation(train_idx)
        for k in range(0, len(perm), bs):
            idx = perm[k:k + bs]
            ss = [tr[i] for i in idx]
            b = make_batch(ss, arch, device)
            preds = split_out(model(b), b, arch)
            ls = []
            for pr, s, i_ in zip(preds, ss, idx):
                if data_weight:
                    l2, h1 = fe_errors(pr, s, D.scale, device)
                    lsi = data_weight * (l2 + h1 if loss == "l2h1" else l2)
                else:
                    lsi = 0.0
                if extra_loss is not None:
                    lsi = lsi + extra_loss(int(i_), pr)
                ls.append(lsi)
            lv = torch.stack(ls).mean()
            opt.zero_grad()
            lv.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tot += float(lv) * len(ss)
            if not math.isfinite(tot):
                return {"diverged": True, "epoch": ep, "n_param": n_param}
        if snap_every and (ep + 1) % snap_every == 0:
            sync()
            tv = time.perf_counter()
            model.eval()
            vl = []
            with torch.no_grad():
                for sv in D.samples[val_split]:
                    bv = make_batch([sv], arch, device)
                    vl.append(fe_errors(split_out(model(bv), bv, arch)[0], sv, D.scale, device))
            vcurve.append([ep + 1, float(np.mean([float(x[0]) for x in vl])), float(np.mean([float(x[1]) for x in vl]))])
            snaps.append((ep + 1, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}))
            model.train()
            sync()
            t_val += time.perf_counter() - tv
        if ep % 25 == 0 or ep == epochs - 1:
            sync()
            hist.append([ep, tot / len(perm), round(time.perf_counter() - t0, 1)])
            log(f"{D.cls} {arch} ep {ep}: train {hist[-1][1]:.3e} ({hist[-1][2]:.0f} s)")
    sync()
    train_s = time.perf_counter() - t0 - t_val
    model.eval()
    ev = D.samples[eval_split]
    rows, tms, preds_out = [], [], {}
    other = {}
    with torch.no_grad():
        if eval_split == "test":            # zero-shot: the same model on the other inference meshes
            for sp_ in D.samples:
                if sp_.startswith("test_M") or sp_ in getattr(D, "extra_eval", ()):
                    l2s, h1s = [], []
                    for s_ in D.samples[sp_]:
                        b = make_batch([s_], arch, device)
                        l2, h1 = fe_errors(split_out(model(b), b, arch)[0], s_, D.scale, device)
                        l2s.append(float(l2))
                        h1s.append(float(h1))
                    other[sp_] = {"mean_rel_L2": float(np.mean(l2s)), "mean_rel_H1": float(np.mean(h1s)),
                                  "max_rel_L2": float(np.max(l2s)), "max_rel_H1": float(np.max(h1s)),
                                  "nodes_mean": float(np.mean([len(s_["x"]) for s_ in D.samples[sp_]]))}
        for rep in range(2):
            for i in eval_idx:
                b = make_batch([ev[i]], arch, device)
                sync()
                t1 = time.perf_counter()
                pr = split_out(model(b), b, arch)[0]
                sync()
                if rep == 0:
                    continue
                tms.append(time.perf_counter() - t1)
                l2, h1 = fe_errors(pr, ev[i], D.scale, device)
                rows.append({"i": int(i), "rel_L2": float(l2), "rel_H1": float(h1)})
                preds_out[f"pred_{i}"] = pr.cpu().numpy().astype(np.float64) * D.scale
    if save_pred:
        np.savez_compressed(save_pred, **preds_out)
    out = {"n_param": n_param, "train_seconds": train_s, "history": hist, "rows": rows, "other_meshes": other,
           "mean_rel_L2": float(np.mean([r["rel_L2"] for r in rows])),
           "mean_rel_H1": float(np.mean([r["rel_H1"] for r in rows])),
           "inference_seconds_mean": float(np.mean(tms))}
    if snap_every:
        out |= {"val_curve": vcurve, "val_seconds": t_val, "val_split": val_split, "snap_every": snap_every,
                "_snapshots": snaps}
    if keep_model:
        out["_model"] = model
    return out


# ================================================================== drivers =========================
def _path(*a):
    p = os.path.join(OUT, *a)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    return p


def hpo(arch, device="cuda", log=print):
    """Random search, HPO_TRIALS configurations, HPO_EPOCHS epochs, 80/20 split of the training set of
    each HPO class; the configuration with the smallest mean normalised validation H1 error wins
    (normalised by the class's best trial, so that no class dominates)."""
    res_path = _path("hpo", f"{arch}.json")
    R = json.load(open(res_path)) if os.path.exists(res_path) else {"arch": arch, "trials": {}}
    cfgs = configs(arch, HPO_TRIALS)
    for cls in HPO_CLASSES:
        D = ClassData(cls, extra_tests=False)
        n = len(D.samples["train"])
        perm = np.random.default_rng(7).permutation(n)
        tr, va = perm[: int(0.8 * n)], perm[int(0.8 * n):]
        for k, c in enumerate(cfgs):
            key = f"{cls}|{k}"
            if key in R["trials"]:
                continue
            log(f"HPO {arch} {cls} trial {k}: {c}")
            r = train_eval(D, arch, c, tr, "train", va, HPO_EPOCHS, 0, device, log=lambda *_: None)
            R["trials"][key] = {"cfg": c} | {k2: r.get(k2) for k2 in ("n_param", "train_seconds", "mean_rel_L2",
                                                                       "mean_rel_H1", "diverged")}
            json.dump(R, open(res_path, "w"), indent=1)
            log(f"  -> val L2 {r.get('mean_rel_L2', float('nan')):.3e} H1 {r.get('mean_rel_H1', float('nan')):.3e}")
    score = np.zeros(len(cfgs))
    for cls in HPO_CLASSES:
        v = np.array([R["trials"][f"{cls}|{k}"].get("mean_rel_H1") or np.inf for k in range(len(cfgs))])
        score += v / v.min()
    R["best"] = int(np.argmin(score))
    R["best_cfg"] = cfgs[R["best"]]
    R["score"] = score.tolist()
    json.dump(R, open(res_path, "w"), indent=1)
    log(f"HPO {arch}: best trial {R['best']} {R['best_cfg']}")
    return R["best_cfg"]


def best_cfg(arch):
    return json.load(open(_path("hpo", f"{arch}.json")))["best_cfg"]


SIZES = {"S": 1, "M": 2, "L": 4}          # round Z2 model-size study: width x1 (tuned), x2, x4 (about 4x, 16x params)


def final(arch, cls, seed, device="cuda", loss="l2", log=print, train_split="train", size="S"):
    """Best configuration, full training set (of train_split), evaluation on the test set (full QoIs
    on the reference mesh) and on the other inference meshes. size M / L: the tuned configuration with the
    width doubled / quadrupled (everything else unchanged)."""
    from omar_pfem.verification_agent import no_qoi as Q
    tag = f"{arch}_{loss}_seed{seed}" + ("" if train_split == "train" else f"_{train_split}") + \
        ("" if size == "S" else f"_{size}")
    path = _path("final", cls, f"{tag}.json")
    if os.path.exists(path):
        return json.load(open(path))
    D = ClassData(cls, train_split=train_split)
    cfg = best_cfg(arch)
    if size != "S":
        cfg = cfg | {"width": int(cfg["width"] * SIZES[size])}
    pred = _path("final", cls, f"{tag}_pred.npz")
    r = train_eval(D, arch, cfg, np.arange(len(D.samples["train"])), "test", range(len(D.samples["test"])),
                   FINAL_EPOCHS, seed, device, loss=loss, log=log, save_pred=pred)
    if not r.get("diverged"):
        rows = Q.predictions(cls, pred)
        r["qoi_rows"] = rows
        r["qoi_summary"] = Q.summary(rows)
    r |= {"arch": arch, "class": cls, "seed": seed, "loss": loss, "cfg": cfg, "train_split": train_split, "size": size}
    json.dump(r, open(path, "w"), indent=0, default=float)
    log(f"FINAL {cls} {tag}: L2 {r.get('mean_rel_L2', float('nan')):.3e} H1 {r.get('mean_rel_H1', float('nan')):.3e}")
    return r


def curve(arch, n, seed, device="cuda", log=print):
    """Learning curve on class A (400 training samples): the same configuration, n training samples."""
    path = _path("curve", f"{arch}_n{n}_seed{seed}.json")
    if os.path.exists(path):
        return json.load(open(path))
    D = ClassData("class_A", n_train=n, extra_tests=False)
    r = train_eval(D, arch, best_cfg(arch), np.arange(n), "test", range(len(D.samples["test"])),
                   FINAL_EPOCHS, seed, device, log=log)
    r |= {"arch": arch, "n_train": n, "seed": seed}
    json.dump(r, open(path, "w"), indent=0, default=float)
    return r


REF_LEVEL = {"class_A": 16, "B_nh_cook": 32, "C_nh_l_bracket": 32, "D_nh_two_holes": 16, "E_nh_square_hole": 32,
             "F_nh_notched_bar": 32, "G_nh_stepped_plate": 16, "H_nh_beam_hole": 32}
GROUPS = {   # cluster jobs of round Z (they can run at the same time; every result file is skipped if present)
    "don": {"archs": ("deeponet", "deeponet_ff"), "l2h1": ("deeponet",), "curve": ("deeponet",), "coarse": ("deeponet",)},
    "tra": {"archs": ("transolver", "transolver_film"), "l2h1": (), "curve": ("transolver",), "coarse": ("transolver",)},
    "lg": {"archs": ("lno", "gnot"), "l2h1": (), "curve": (), "coarse": ()},
    "mgn": {"archs": ("mgn",), "l2h1": (), "curve": (), "coarse": ("mgn",)},
    # 18 Dec, second round: the best attention-based architecture of the first round (transolver_film, best
    # mean L2 on 6 of 8 classes) with the l2h1 loss (the second part of Z6), its coarse-data runs and its
    # learning curve on class A (exploratory, not pre-registered)
    "film2": {"archs": (), "l2h1": ("transolver_film",), "curve": ("transolver_film",), "coarse": ("transolver_film",)},
    # 18 Dec, round Z2 (no_zoo2_preregistration.json): the CRASHTRAL baselines, each with the same tuning budget
    # (8 trials x 100 epochs on A, C, G), finals (2 seeds x 8 classes) and the learning curve on class A; and the
    # model-size study of transolver_film (widths x2, x4; seed 0; 8 classes)
    "z2_pp": {"archs": ("transolver_pp",), "l2h1": (), "curve": ("transolver_pp",), "coarse": ()},
    "z2_t3": {"archs": ("transolver3",), "l2h1": (), "curve": ("transolver3",), "coarse": ()},
    "z2_geo": {"archs": ("geotransolver",), "l2h1": (), "curve": ("geotransolver",), "coarse": ()},
    "z2_mgnt": {"archs": ("mgn_t",), "l2h1": (), "curve": ("mgn_t",), "coarse": ()},
    "z2_smart": {"archs": ("smart",), "l2h1": (), "curve": ("smart",), "coarse": ()},
    "z2_size": {"archs": (), "l2h1": (), "curve": (), "coarse": (), "sizes": ("transolver_film",)},
}


def job(group, device="cuda"):
    """Everything of one group, in order: HPO, finals (2 seeds, all classes), l2h1 finals, learning
    curve on class A, training on the coarser FEM data (seed 0). A failed run is logged and skipped."""
    import traceback
    G = GROUPS[group]

    def safe(f, *a, **k):
        try:
            return f(*a, **k)
        except Exception:                                  # noqa: BLE001
            print("FAILED", f.__name__, a, k)
            traceback.print_exc()
    for a in G["archs"]:
        safe(hpo, a, device)
    for c in CLASSES:
        for a in G["archs"]:
            for s in (0, 1):
                safe(final, a, c, s, device)
    for c in CLASSES:
        for a in G["l2h1"]:
            for s in (0, 1):
                safe(final, a, c, s, device, "l2h1")
    for a in G["curve"]:
        for n in (50, 100, 200, 400):
            safe(curve, a, n, 0, device)
    for size in ("M", "L"):
        for c in CLASSES:
            for a in G.get("sizes", ()):
                safe(final, a, c, 0, device, size=size)
    for c in CLASSES:
        for a in G["coarse"]:
            for n in (REF_LEVEL[c] // 2, REF_LEVEL[c] // 4):
                if os.path.exists(os.path.join(HERE, "no_runs", c, f"train_L{n}.npz")):
                    safe(final, a, c, 0, device, train_split=f"train_L{n}")


def compact():
    """One line per run, to paste back."""
    for f in sorted(glob.glob(_path("hpo", "*.json"))):
        R = json.load(open(f))
        print("HPO", R["arch"], "best", R.get("best"), json.dumps(R.get("best_cfg"), separators=(",", ":")),
              "score", [round(s, 2) for s in R.get("score", [])])
        for k, t in R["trials"].items():
            print(" T", R["arch"], k, f"{t.get('mean_rel_L2') or 0:.3e} {t.get('mean_rel_H1') or 0:.3e}",
                  t.get("n_param"), round(t.get("train_seconds") or 0), "DIV" if t.get("diverged") else "")
    keys = ("rel_L2", "rel_H1", "energy", "reaction", "reaction_moment", "stress_L2", "local_u", "local_vm", "peak_vm")
    for f in sorted(glob.glob(_path("final", "*", "*.json"))):
        r = json.load(open(f))
        if r.get("diverged"):
            print("F", r["class"], r["arch"] + ("" if r.get("size", "S") == "S" else "@" + r["size"]), r["loss"],
                  r["seed"], r.get("train_split", "train"), "DIVERGED")
            continue
        q = r["qoi_summary"]
        pts = [k for k in q if k not in keys and not k.endswith("_all")]
        an = r["arch"] + ("" if r.get("size", "S") == "S" else "@" + r["size"])
        print("F", r["class"], an, r["loss"], r["seed"], r.get("train_split", "train"), r["n_param"],
              round(r["train_seconds"]), f"{r['inference_seconds_mean'] * 1e3:.2f}ms",
              " ".join(f"{q[k]['mean']:.3e}/{q[k]['max']:.3e}" for k in keys + tuple(pts)))
        for sp_, o in sorted(r.get("other_meshes", {}).items()):
            print(" M", r["class"], an, r["loss"], r["seed"], r.get("train_split", "train"), sp_,
                  round(o["nodes_mean"]), f"{o['mean_rel_L2']:.3e}/{o['max_rel_L2']:.3e} {o['mean_rel_H1']:.3e}/{o['max_rel_H1']:.3e}")
    for f in sorted(glob.glob(_path("curve", "*.json"))):
        r = json.load(open(f))
        print("C", r["arch"], r["n_train"], r["seed"], f"{r['mean_rel_L2']:.3e} {r['mean_rel_H1']:.3e}", round(r["train_seconds"]))


if __name__ == "__main__":
    import warnings
    warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("arch", nargs="?")
    ap.add_argument("cls", nargs="?")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--loss", default="l2")
    ap.add_argument("--train", default="train")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    if a.cmd == "hpo":
        hpo(a.arch, a.device)
    elif a.cmd == "final":
        final(a.arch, a.cls, a.seed, a.device, a.loss, train_split=a.train)
    elif a.cmd == "job":
        job(a.arch, a.device)
    elif a.cmd == "curve":
        curve(a.arch, a.n, a.seed, a.device)
    else:
        compact()
