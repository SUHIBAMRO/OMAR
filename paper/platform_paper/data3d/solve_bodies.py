import sys, numpy as np, warnings, time
warnings.filterwarnings("ignore")
sys.path.insert(0, "/home/user/OMAR/Practical_Examples")
from omar_pfem.verification_agent import no_zoo3d as N
out = "/tmp/claude-0/-home-user/64d7c4d8-d5f0-5686-a58f-aa87abfd4ba4/scratchpad/sol3d/"
for cls, C in N.CLASSES3D.items():
    p = [float(np.mean(C["box"][k])) for k in C["names"]]
    t = time.time()
    try:
        x, e, u, sec, st, q, fl = N.solve(cls, p)
        np.savez_compressed(out + cls + ".npz", x=x, e=e, u=u, p=p)
        print(cls, x.shape, round(time.time() - t), "s", flush=True)
    except Exception as ex:
        print("FAILED", cls, ex, flush=True)
