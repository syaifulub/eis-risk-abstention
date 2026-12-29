
import numpy as np
CIRC = {
 "L-R-RCPE":           ["L1","R1","R2","CPE1_C","CPE1_t"],
 "L-R-RCPE-RCPE":      ["L1","R1","R2","CPE1_C","CPE1_t","R3","CPE2_C","CPE2_t"],
 "L-R-RCPE-RCPE-RCPE": ["L1","R1","R2","CPE1_C","CPE1_t","R3","CPE2_C","CPE2_t","R4","CPE3_C","CPE3_t"],
 "RC-G-G":             ["R1","C1","R_g1","t_g1","R_g2","t_g2"],
 "RC-RC-RCPE-RCPE":    ["R1","R2","R3","R4","C1","C2","CPE3_C","CPE4_C","CPE3_t","CPE4_t"],
 "RCPE-RCPE":          ["R1","R2","CPE1_t","CPE1_C","CPE2_t","CPE2_C"],
 "RCPE-RCPE-RCPE":     ["R1","R2","R3","CPE1_t","CPE1_C","CPE2_t","CPE2_C","CPE3_t","CPE3_C"],
 "RCPE-RCPE-RCPE-RCPE":["R1","R2","R3","R4","CPE1_t","CPE1_C","CPE2_t","CPE2_C","CPE3_t","CPE3_C","CPE4_t","CPE4_C"],
 "Rs_Ws":              ["R1","W1_R","W1_T","W1_p"]}
CLASSES = list(CIRC)
def islin(n): return n.endswith("_t") or n=="W1_p"      # exponents fitted on a linear scale, the rest in log10
def rcpe(w,R,Q,t): return R/(1+R*Q*(1j*w)**t)
def zq(name, d, w):
    """d: dict of parameter arrays (broadcastable), w: angular-frequency-like axis as stored"""
    g = lambda k: np.asarray(d[k],float)[...,None]
    if name=="RC-G-G":
        return g("R1")/(1+g("R1")*g("C1")*1j*w) + g("R_g1")/np.sqrt(1+1j*w*g("t_g1")) + g("R_g2")/np.sqrt(1+1j*w*g("t_g2"))
    if name=="Rs_Ws":
        p = g("W1_p")/6.5; x = (1j*w*g("W1_T"))**p
        return g("R1") + g("W1_R")*np.tanh(x)/x
    if name=="RC-RC-RCPE-RCPE":
        return g("R1")/(1+g("R1")*g("C1")*1j*w) + g("R2")/(1+g("R2")*g("C2")*1j*w) + rcpe(w,g("R3"),g("CPE3_C"),g("CPE3_t")) + rcpe(w,g("R4"),g("CPE4_C"),g("CPE4_t"))
    if name.startswith("L-R"):
        n = name.count("RCPE"); Z = 1j*w*g("L1") + g("R1")
        for k in range(n): Z = Z + rcpe(w,g(f"R{k+2}"),g(f"CPE{k+1}_C"),g(f"CPE{k+1}_t"))
        return Z
    n = name.count("RCPE"); Z = 0
    for k in range(n): Z = Z + rcpe(w,g(f"R{k+1}"),g(f"CPE{k+1}_C"),g(f"CPE{k+1}_t"))
    return Z
