import sympy as sp
mu, lam, c1, c2, C10, C01 = sp.symbols('mu lambda c1 c2 C10 C01', positive=True)
a, b, c, d = sp.symbols('a b c d')
F2 = sp.Matrix([[a, b], [c, d]])
J = F2.det()
C2 = F2.T * F2
I1 = C2.trace()
# manuscript 2D MR
psi_MR2D = c1*(I1-2) + c2*(J**2-1) - 2*(c1+c2)*sp.log(J) + lam/2*sp.log(J)**2
# 3D compressible MR under plane strain F3 = diag(F2,1)
F3 = sp.diag(F2, 1)
C3 = F3.T*F3
I1_3 = C3.trace(); I2_3 = sp.Rational(1, 2)*(C3.trace()**2 - (C3*C3).trace())
psi_MR3D_ps = C10*(I1_3-3) + C01*(I2_3-3) - 2*(C10+2*C01)*sp.log(J) + lam/2*sp.log(J)**2
diff = sp.simplify(sp.expand(psi_MR2D - psi_MR3D_ps.subs({C10: c1-c2, C01: c2})))
print("MR 2D (manuscript) minus plane-strain 3D MR with C10=c1-c2, C01=c2:", diff)
print("I2_3D - (I1_2D + J^2):", sp.simplify(sp.expand(I2_3 - (I1 + J**2))))
# linearised plane-strain moduli: expand psi(F = I + eps*G) to 2nd order
e = sp.symbols('e')
def moduli(psi):
    # uniaxial-free: get mu_eff from simple shear, lam_eff from equibiaxial dilation
    shear = sp.series(psi.subs({a: 1, b: e, c: 0, d: 1}), e, 0, 3).removeO()
    mu_eff = sp.simplify(2*shear.coeff(e, 2))          # psi = mu/2 * gamma^2
    dil = sp.series(psi.subs({a: 1+e, b: 0, c: 0, d: 1+e}), e, 0, 3).removeO()
    # psi = (lam + mu) * e^2 * 2/... : for eps = e*I in 2D, psi = mu*|eps|^2 + lam/2*(tr eps)^2 = mu*2e^2 + lam/2*4e^2
    lam_eff = sp.simplify((dil.coeff(e, 2) - 2*mu_eff)/2)
    return mu_eff, lam_eff
print("NH 2D:", moduli(mu/2*(I1-2) - mu*sp.log(J) + lam/2*sp.log(J)**2))
print("MR 2D (manuscript, c1=3mu/4, c2=mu/4):", [sp.simplify(m.subs({c1: 3*mu/4, c2: mu/4})) for m in moduli(psi_MR2D)])
lm2 = 5
cs = [sp.Rational(1, 2), sp.Rational(1, 20), sp.Rational(11, 1050), sp.Rational(19, 7000), sp.Rational(519, 673750)]
Ib2 = I1/J
psi_AB2D = mu*sum(ci/lm2**(i) * (Ib2**(i+1) - 2**(i+1)) for i, ci in enumerate(cs)) + lam/2*sp.log(J)**2
print("AB 2D (manuscript, d=2, N=5):", [sp.nsimplify(m) for m in moduli(psi_AB2D)], [float((m/mu).subs(lam, 0)) if m.has(mu) else m for m in moduli(psi_AB2D)])
Ib3 = J**sp.Rational(-2, 3)*I1_3
psi_AB3D_ps = mu*sum(ci/lm2**(i) * (Ib3**(i+1) - 3**(i+1)) for i, ci in enumerate(cs)) + lam/2*sp.log(J)**2
m3 = moduli(psi_AB3D_ps)
print("AB 3D plane strain (d=3):", [sp.simplify(m) for m in m3])
print("AB shear factors 2D, 3D:", float(sp.simplify(moduli(psi_AB2D)[0]/mu)), float(sp.simplify(m3[0]/mu)))
# --- 5 Dec 2026: the IMPLEMENTED volumetric terms (materials_torch.py / data/material_models_jax.py) differ from
# the printed Eqs. (6)-(7): MR uses (lambda/2)(J-1)^2, AB uses (kappa/2)(J-1)^2 with kappa = lambda + 2 mu/3.
kap = lam + sp.Rational(2, 3)*mu
psi_AB_code = mu*sum(ci/lm2**(i) * (Ib2**(i+1) - 2**(i+1)) for i, ci in enumerate(cs)) + kap/2*(J-1)**2
psi_MR_code = lam/2*(J-1)**2 - 2*(c1+c2)*sp.log(J) + c1*(I1-2) + c2*(J**2-1)
print("AB 2D as implemented:", [sp.nsimplify(m) for m in moduli(psi_AB_code)])        # (1.0916 mu, lambda - 0.4250 mu)
print("MR 2D as implemented:", [sp.simplify(m.subs({c1: 3*mu/4, c2: mu/4})) for m in moduli(psi_MR_code)])
