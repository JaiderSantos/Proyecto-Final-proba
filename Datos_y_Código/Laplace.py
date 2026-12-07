import sys, numpy as np, pandas as pd
from scipy.integrate import solve_ivp
from scipy.optimize import minimize
# Uso:  python figuras.py [Giroscopio.csv] [t_inicio]     (por defecto: Giroscopio.csv 3.94)
import sys, os, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
from scipy.integrate import solve_ivp
from scipy.optimize import minimize

ruta = sys.argv[1] if len(sys.argv) > 1 else "Giroscopio.csv"
t_ini = float(sys.argv[2]) if len(sys.argv) > 2 else 3.94

df = pd.read_csv(ruta, sep=None, engine="python")
t_raw = df.iloc[:, 0].to_numpy(); W = df.iloc[:, 1:4].to_numpy()
sel = (t_raw >= 3.0) & (t_raw <= 22.0)
n = np.linalg.svd(W[sel] - W[sel].mean(axis=0), full_matrices=False)[2][0]
if n[np.argmax(np.abs(n))] < 0: n = -n
y_raw = W @ n
m = (t_raw >= t_ini) & (t_raw <= 22.0)
t = t_raw[m] - t_raw[m][0]; y = y_raw[m]
t, y = t[::4], y[::4]
print("N =", len(t), "| t_ini =", t_ini, "| y[0] =", round(y[0], 3))

def modelo1(t, y, w0, gamma):
    return [y[1], -2*gamma*y[1] - w0**2*np.sin(y[0])]
def modelo2(t, y, w0, beta):
    return [y[1], -beta*np.abs(y[1])*y[1] - w0**2*np.sin(y[0])]
def modelo3(t, y, w0, mu):
    return [y[1], -mu*np.tanh(y[1]/0.02) - w0**2*np.sin(y[0])]

def mu_modelo(p, modelo):
    th0, w0, damp, c, lnsig = p
    sol = solve_ivp(modelo, (t[0], t[-1]), [th0, 0.0], t_eval=t, args=(w0, damp),
                    method="RK45", rtol=1e-6, atol=1e-8)
    if (not sol.success) or sol.y.shape[1] != len(t): return None
    return sol.y[1] + c
def loglike(p, modelo):
    if p[1] <= 0 or p[2] <= 0: return -np.inf
    mu = mu_modelo(p, modelo)
    if mu is None: return -np.inf
    sig = np.exp(p[4]); r = y - mu
    return -0.5*np.sum(r**2/sig**2 + np.log(2*np.pi*sig**2))

LO, HI, S_LO, S_HI = 1e-4, 1.0, 1e-3, 0.5
opts = {"maxfev": 800, "xatol": 1e-5, "fatol": 1e-7, "adaptive": True}
arranques = {1: (modelo1, [-0.6182, 3.3898, 0.1054, 0.0068, -2.2137]),
             2: (modelo2, [-0.6775, 3.3887, 0.2164, 0.0023, -1.9355]),
             3: (modelo3, [-0.5401, 3.3901, 0.1555, 0.0127, -2.2273])}

def laplace(modelo, p_ini):
    r = minimize(lambda p: -loglike(p, modelo), p_ini, method="Nelder-Mead", options=opts)
    p0 = r.x
    q0 = p0.copy(); q0[2] = np.log(p0[2])
    def f(q):
        p = q.copy(); p[2] = np.exp(q[2])
        return -loglike(p, modelo)
    h = np.array([5e-3, 5e-3, 5e-2, 5e-3, 5e-2]); d = 5
    H = np.zeros((d, d))
    for i in range(d):
        for j in range(i, d):
            ei = np.zeros(d); ej = np.zeros(d); ei[i] = h[i]; ej[j] = h[j]
            H[i, j] = H[j, i] = (f(q0+ei+ej) - f(q0+ei-ej) - f(q0-ei+ej) + f(q0-ei-ej)) / (4*h[i]*h[j])
    ev = np.linalg.eigvalsh(H)
    if np.any(ev <= 0): print("¡Hessiana no definida positiva!", ev)
    ln_prior = (-np.log(2) - np.log(0.7) - np.log(np.log(HI/LO))
                - np.log(0.4) - np.log(np.log(S_HI/S_LO)))
    lnZ = -r.fun + ln_prior + 0.5*d*np.log(2*np.pi) - 0.5*np.linalg.slogdet(H)[1]
    return p0, -r.fun, lnZ

LZ = {}
for k, (mod, p_ini) in arranques.items():
    p0, lmax, LZ[k] = laplace(mod, p_ini)
    print(f"M{k}: p = {np.round(p0, 4)} | lnL_max = {lmax:.2f} | lnZ = {LZ[k]:.2f} | Occam = {LZ[k]-lmax:.2f}", flush=True)
print("lnB12 =", round(LZ[1]-LZ[2], 2), "| lnB13 =", round(LZ[1]-LZ[3], 2), "| lnB23 =", round(LZ[2]-LZ[3], 2))





ruta  = sys.argv[1] if len(sys.argv) > 1 else "Giroscopio.csv"
t_ini = float(sys.argv[2]) if len(sys.argv) > 2 else 3.94
os.makedirs("figuras", exist_ok=True)
plt.rcParams.update({"font.size": 7, "axes.labelsize": 7, "legend.fontsize": 6,
                     "xtick.labelsize": 6, "ytick.labelsize": 6, "axes.titlesize": 7})

# ---------------- datos ----------------
df = pd.read_csv(ruta, sep=None, engine="python")
t_raw = df.iloc[:, 0].to_numpy(); W = df.iloc[:, 1:4].to_numpy()
sel = (t_raw >= 3.0) & (t_raw <= 22.0)
n = np.linalg.svd(W[sel] - W[sel].mean(axis=0), full_matrices=False)[2][0]
if n[np.argmax(np.abs(n))] < 0: n = -n
y_raw = W @ n
T_FIN = 22.0
m = (t_raw >= t_ini) & (t_raw <= T_FIN)
t = t_raw[m] - t_raw[m][0]; y = y_raw[m]
t, y = t[::4], y[::4]
N = len(t)
print(f"N = {N} | t_ini = {t_ini} | y[0] = {y[0]:.3f}")

# ---------------- modelos ----------------
def modelo1(t, y, w0, gamma): return [y[1], -2*gamma*y[1] - w0**2*np.sin(y[0])]
def modelo2(t, y, w0, beta):  return [y[1], -beta*np.abs(y[1])*y[1] - w0**2*np.sin(y[0])]
def modelo3(t, y, w0, mu):    return [y[1], -mu*np.tanh(y[1]/0.02) - w0**2*np.sin(y[0])]

def mu_modelo(p, modelo):
    th0, w0, damp, c, lnsig = p
    s = solve_ivp(modelo, (t[0], t[-1]), [th0, 0.0], t_eval=t, args=(w0, damp),
                  method="RK45", rtol=1e-6, atol=1e-8)
    if (not s.success) or s.y.shape[1] != len(t): return None
    return s.y[1] + c
def loglike(p, modelo):
    if p[1] <= 0 or p[2] <= 0: return -np.inf
    mu = mu_modelo(p, modelo)
    if mu is None: return -np.inf
    sig = np.exp(p[4]); r = y - mu
    return -0.5*np.sum(r**2/sig**2 + np.log(2*np.pi*sig**2))

if t_ini < 5:
    inicio = {1: [-0.6182, 3.3898, 0.1054, 0.0068, -2.2137],
              2: [-0.6775, 3.3887, 0.2164, 0.0023, -1.9355],
              3: [-0.5401, 3.3901, 0.1555, 0.0127, -2.2273]}
else:
    inicio = {1: [-0.4711, 3.3695, 0.1255, -0.0014, -2.5873],
              2: [-0.5158, 3.3715, 0.3326, -0.0060, -2.3132],
              3: [-0.4128, 3.3700, 0.1442, 0.0049, -2.5418]}
MODS = {1: modelo1, 2: modelo2, 3: modelo3}
NOMB = {1: r"$\gamma$", 2: r"$\beta$", 3: r"$\mu$"}
ETIQ = {1: [r"$\theta_0$", r"$\omega_0$", r"$\gamma$", r"$c$", r"$\sigma$"],
        2: [r"$\theta_0$", r"$\omega_0$", r"$\beta$",  r"$c$", r"$\sigma$"],
        3: [r"$\theta_0$", r"$\omega_0$", r"$\mu$",    r"$c$", r"$\sigma$"]}
opts = {"maxfev": 1500, "xatol": 1e-5, "fatol": 1e-7, "adaptive": True}

# ---------------- MLE + Laplace (posterior gaussiano en ln(amortiguamiento)) ----------------
R = {}
for k in (1, 2, 3):
    mod = MODS[k]
    r = minimize(lambda p: -loglike(p, mod), inicio[k], method="Nelder-Mead", options=opts)
    r = minimize(lambda p: -loglike(p, mod), r.x, method="Nelder-Mead", options=opts)
    p0 = r.x; q0 = p0.copy(); q0[2] = np.log(p0[2])
    f = lambda q: -loglike(np.r_[q[:2], np.exp(q[2]), q[3:]], mod)
    h = np.array([5e-3, 5e-3, 5e-2, 5e-3, 5e-2]); d = 5; H = np.zeros((d, d))
    for i in range(d):
        for j in range(i, d):
            ei = np.zeros(d); ej = np.zeros(d); ei[i] = h[i]; ej[j] = h[j]
            H[i, j] = H[j, i] = (f(q0+ei+ej) - f(q0+ei-ej) - f(q0-ei+ej) + f(q0-ei-ej)) / (4*h[i]*h[j])
    cov = np.linalg.inv(H)
    R[k] = dict(p=p0, q=q0, cov=cov, lnL=-r.fun)
    print(f"M{k}: lnL = {-r.fun:.2f} | p = {np.round(p0, 4)}", flush=True)

rng = np.random.default_rng(0)
def muestras(k, M):
    Q = rng.multivariate_normal(R[k]["q"], R[k]["cov"], size=M)
    P = Q.copy(); P[:, 2] = np.exp(Q[:, 2]); P[:, 4] = np.exp(Q[:, 4])      # (th0, w0, damp, c, sigma)
    return P

COL = {1: "C1", 2: "C2", 3: "C3"}

# ---------------- Fig. 1: datos ----------------
fig, ax = plt.subplots(figsize=(3.4, 2.2))
ax.plot(t_raw, y_raw, color="0.75", lw=0.6, label="señal proyectada")
ax.plot(t + t_ini, y, ".", ms=1.8, color="C0", label="datos usados")
ax.axvspan(t_raw[0], t_ini, color="0.9"); ax.axvspan(T_FIN, t_raw[-1], color="0.9")
ax.set_xlabel("$t$ (s)"); ax.set_ylabel(r"$\dot\theta$ (rad/s)"); ax.legend(loc="upper right")
fig.tight_layout(); fig.savefig("figuras/fig1_datos.pdf"); plt.close(fig)

# ---------------- Fig. 2: corner (posterior gaussiano de Laplace) ----------------
def esquina(S, et, nombre):
    d = S.shape[1]
    fig, ax = plt.subplots(d, d, figsize=(3.3, 3.3))
    for i in range(d):
        for j in range(d):
            a = ax[i, j]
            if j > i: a.axis("off"); continue
            if i == j:
                a.hist(S[:, i], bins=30, color="C0", alpha=0.7); a.set_yticks([])
            else:
                a.hist2d(S[:, j], S[:, i], bins=30, cmap="Blues")
            if i < d-1: a.set_xticklabels([])
            else:
                a.set_xlabel(et[j]); plt.setp(a.get_xticklabels(), rotation=45)
            if j > 0 or i == 0: a.set_yticklabels([]) if i != j else None
            if j == 0 and i > 0: a.set_ylabel(et[i])
            a.tick_params(labelsize=4, length=2)
    fig.tight_layout(pad=0.3); fig.savefig(nombre); plt.close(fig)
for k, letra in ((1, "a"), (2, "b"), (3, "c")):
    esquina(muestras(k, 6000), ETIQ[k], f"figuras/fig2{letra}_corner_M{k}.pdf")

# ---------------- Fig. 3: ajustes + banda 68 % ----------------
fig, (a1, a2) = plt.subplots(2, 1, figsize=(3.4, 3.8), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
a1.plot(t, y, ".", ms=1.8, color="0.3", label="datos")
for k in (1, 2, 3):
    P = muestras(k, 150)
    Y = np.array([mu_modelo(np.r_[p[:4], np.log(p[4])], MODS[k]) for p in P])
    lo, hi = np.percentile(Y, [16, 84], axis=0)
    a1.fill_between(t, lo, hi, color=COL[k], alpha=0.35)
    mu = mu_modelo(R[k]["p"], MODS[k])
    a1.plot(t, mu, color=COL[k], lw=0.9, label=f"$M_{k}$")
    a2.plot(t, y - mu, color=COL[k], lw=0.7)
a1.set_ylabel(r"$\dot\theta$ (rad/s)"); a1.legend(ncol=4, loc="upper right")
a2.axhline(0, color="k", lw=0.4); a2.set_ylabel("residuo"); a2.set_xlabel("$t$ (s)")
fig.tight_layout(); fig.savefig("figuras/fig3_ajustes.pdf"); plt.close(fig)

# ---------------- Fig. 4: residuos (M1 y M3) ----------------
def acf(r, nl=30):
    r = r - r.mean(); c = np.correlate(r, r, "full")[len(r)-1:]
    return c[:nl+1] / c[0]
print("\n=== Diagnóstico de residuos ===")
for k in (1, 3):
    mu = mu_modelo(R[k]["p"], MODS[k]); sig = np.exp(R[k]["p"][4]); r = (y - mu) / sig
    a = acf(r); rho = a[1]; neff = N*(1-rho)/(1+rho)
    W_, pW = stats.shapiro(r)
    print(f"M{k}: sigma={sig:.4f} | rho(lag1)={rho:.3f} | N_eff={neff:.0f} ({100*neff/N:.1f}% de N) | "
          f"Shapiro p={pW:.2g} | media={r.mean():.2f} | curtosis exceso={stats.kurtosis(r):.2f}")
    fig, ax = plt.subplots(2, 2, figsize=(3.4, 3.4))
    ax[0, 0].plot(t, r, lw=0.7); ax[0, 0].axhline(0, color="k", lw=0.4)
    ax[0, 0].set_xlabel("$t$ (s)"); ax[0, 0].set_ylabel("$r_i$")
    ax[0, 1].hist(r, bins=25, density=True, alpha=0.7)
    xx = np.linspace(-4, 4, 200); ax[0, 1].plot(xx, stats.norm.pdf(xx), "k", lw=0.8)
    ax[0, 1].set_xlabel("$r_i$"); ax[0, 1].set_ylabel("densidad")
    stats.probplot(r, dist="norm", plot=ax[1, 0]); ax[1, 0].set_title("")
    ax[1, 0].set_xlabel("cuantiles teóricos"); ax[1, 0].set_ylabel("cuantiles de $r_i$")
    ax[1, 1].bar(range(len(a)), a, width=0.6)
    ax[1, 1].axhline(1.96/np.sqrt(N), color="r", lw=0.6, ls="--"); ax[1, 1].axhline(-1.96/np.sqrt(N), color="r", lw=0.6, ls="--")
    ax[1, 1].set_xlabel("retardo (puntos a 25 Hz)"); ax[1, 1].set_ylabel("ACF")
    fig.suptitle(f"$M_{k}$", fontsize=7); fig.tight_layout(); fig.savefig(f"figuras/fig4_residuos_M{k}.pdf"); plt.close(fig)
print("\nListo: figuras guardadas en la carpeta 'figuras/'")