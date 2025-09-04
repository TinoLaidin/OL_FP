# Scientific librairies
import numpy as np
import scipy
from scipy.integrate import quad
from scipy.special import (hermite)
from scipy.integrate import solve_ivp
import scipy.linalg
import scipy.sparse

import matplotlib.pyplot as plt
# Rendering settings
plt.rcParams['font.size']        = 15.0
plt.rcParams['mathtext.fontset'] = 'cm'
plt.rcParams['text.usetex']      = True
plt.rcParams['image.cmap']       = 'cividis'
# -----------------------------------------------
# Hermite expansion utilities
# -----------------------------------------------
def EvalHermiteExpansion(coeffs, Poly, x, weight_arr):
    """
    Evaluate Hermite function expansion at points x.
    f(x) = sum_k coeffs[k] * Poly_k(x) * sqrt(weight(x))
    """
    values = sum(coeffs[k] * Poly(k)(x) for k in range(len(coeffs)))
    return values * np.sqrt(weight_arr)

def HermiteExpansion(f,N,Poly,GQ,w):
    fkRef_   = np.zeros(N)
    npkRef_  = np.zeros(N)
    for k in range(N):
        fk  = np.dot(f(GQ[0])*Poly(k)(GQ[0])/np.sqrt(w), GQ[1])
        npk = np.dot(Poly(k)(GQ[0])*Poly(k)(GQ[0]), GQ[1])
        npkRef_[k] = npk
        fkRef_[k]  = fk/npk
    return fkRef_, npkRef_

def ConstrainedHermite(M,fk_,fkRef_,npk_,Poly,w,GQ):
    N = fk_.shape[0]
    fRef   = 0.
    fN     = 0.    
    phihat = np.zeros((N,M))
    m      = np.zeros(M)
    mN     = np.zeros(M)
    C      = np.zeros((M,M))
    fkc_   = np.zeros(N)
    for k in range(fkRef_.shape[0]):
        fRef += fkRef_[k]*Poly(k)(GQ[0])*np.sqrt(w)
    for k in range(fk_.shape[0]):
        fN    += fk_[k]*Poly(k)(GQ[0])*np.sqrt(w)     

    for q in range(M):
        m[q]  = np.dot(fRef*GQ[0]**q/w, GQ[1])
        mN[q] = np.dot(fN*GQ[0]**q/w, GQ[1])
        for k in range(N):
            phihat[k,q] = np.dot(Poly(k)(GQ[0])*GQ[0]**q/np.sqrt(w),GQ[1])
    for k in range(N):
        C += np.outer(phihat[k,:],phihat[k,:])/npk_[k]
    # Cinv = np.linalg.inv(C) # explicit inverse
    T = np.eye(M)
    T = np.diag(np.reciprocal(C.diagonal())) # Jacobi preconditioning
    for k in range(N):
        fkc_[k] = fk_[k] + phihat[k,:].T@scipy.linalg.solve(T@C,T@(m-mN),assume_a='gen')/npk_[k]
         # fkc_[k] = fk_[k] + phihat[k,:].T@Cinv@(m-mN)/npk_[k]
    return m, mN, fkc_

def compute_classical_moments(coeffs, Poly, xq, wq, weight_arr, num_moments=3):
    """
    Compute first `num_moments` classical moments from Hermite coefficients.
    """
    N = len(coeffs)
    fx = np.zeros_like(xq)
    for k in range(N):
        fx += coeffs[k] * Poly(k)(xq) * np.sqrt(weight_arr)
    moments = []
    for q in range(num_moments):
        m_q = np.dot(fx * xq**q / weight_arr, wq)
        moments.append(m_q)
    return np.array(moments)
    
# -----------------------------------------------
# Fokker-Planck operator
# -----------------------------------------------
def FP_Mat(mu, Temp, N):
    ind = np.arange(N)
    uud = (1.+Temp)*(ind[:-2]+2)*(ind[:-2]+1)
    ud  = -mu*(ind[:-1]+1)
    d   = -ind*Temp - .5*(Temp-1.)
    ld  = 0.5*mu*np.ones(N-1)
    lld = 0.25*(Temp-1)*np.ones(N-2)
    Mat = scipy.sparse.diags([uud, ud, d, ld, lld], offsets=[2,1,0,-1,-2], shape=(N,N))
    return Mat.toarray()  # convert to dense for simplicity

# -----------------------------------------------
# Constraining matrix and moment mapping
# -----------------------------------------------
def ConstrainingMatrix(N, M, Poly, npk, w_arr, GQ):
    """
    Build phihat (N x M) and solver for constrained RHS.
    """
    xq, wq = GQ
    sqrt_w = np.sqrt(w_arr)
    X = np.vstack([xq**q for q in range(M)])  # (M, nq)
    phihat = np.zeros((N, M))
    for k in range(N):
        Pk = Poly(k)(xq)
        phihat[k, :] = (X * (Pk / sqrt_w)).dot(wq)

    # Constraint matrix C = sum_k (1/npk[k]) phihat[k] phihat[k]^T
    scaled = phihat.T / np.sqrt(npk)
    C = scaled @ scaled.T
    chol = scipy.linalg.cho_factor(C, lower=True, check_finite=False)
    solve_C = lambda b: scipy.linalg.cho_solve(chol, b, check_finite=False)
    return C, phihat, solve_C

def compute_moments_from_coeffs(fk, phihat):
    """
    Moments from coefficients using phihat.
    """
    fk_arr = np.atleast_2d(fk)
    return fk_arr @ phihat  # shape (nt,M) or (1,M)

def rhs_constrained(t, y, FP_Matrix, solve_C, phihat, npk, mom_target):
    """
    Constrained RHS in coefficient space.
    """
    r = FP_Matrix @ y
    m_r = r @ phihat
    delta = solve_C(mom_target - m_r)
    r_c = r + (phihat @ delta) / npk
    return r_c

def rhs_classical(t, y, FP_Matrix):
    return FP_Matrix @ y

def compute_physical_moments(snapshots, Poly, weight_arr, GQ):
    """
    Compute physical moments (mass, mean velocity, temperature) from Hermite coefficient snapshots.

    Parameters
    ----------
    snapshots : list or array, shape (nt, N)
        Time snapshots of Hermite coefficients.
    Poly : callable
        Hermite polynomial basis function generator, Poly(k)(x).
    weight_arr : array, shape (nq,)
        Pre-evaluated weight function at quadrature nodes.
    GQ : tuple (xq, wq)
        Quadrature nodes and weights.

    Returns
    -------
    moments : array, shape (nt, 3)
        Mass, mean velocity, and temperature at each snapshot.
    """
    snapshots = np.atleast_2d(snapshots)
    xq, wq = GQ
    nt = snapshots.shape[0]
    moments = np.zeros((nt, 3))

    for i in range(nt):
        fk = snapshots[i]
        # reconstruct f(x) at quadrature points
        fx = np.zeros_like(xq)
        for k in range(len(fk)):
            fx += fk[k] * Poly(k)(xq) * np.sqrt(weight_arr)

        # compute mass
        mass = np.dot(fx / weight_arr, wq)

        # compute mean velocity
        mean_v = np.dot(xq * fx / weight_arr, wq) / mass

        # compute temperature
        Temp = np.dot(fx * (xq - mean_v)**2 / weight_arr, wq) / mass

        moments[i, :] = [mass, mean_v, Temp]

    return moments

# -----------------------------------------------
# Simple time integrators
# -----------------------------------------------
def euler_step(y, rhs_func, t, dt):
    return y + dt * rhs_func(t, y)

def rk4_step(y, rhs_func, t, dt):
    k1 = rhs_func(t, y)
    k2 = rhs_func(t + 0.5*dt, y + 0.5*dt*k1)
    k3 = rhs_func(t + 0.5*dt, y + 0.5*dt*k2)
    k4 = rhs_func(t + dt, y + dt*k3)
    return y + dt*(k1 + 2*(k2 + k3) + k4)/6.0

def time_integrate(y0, rhs_func, t0, tf, dt, stepper, snapshot_interval=10):
    y = np.copy(y0)
    t = t0
    snapshots = [np.copy(y)]
    times = [t0]
    step = 0
    while t < tf:
        y = stepper(y, rhs_func, t, dt)
        t += dt
        step += 1
        if step % snapshot_interval == 0:
            snapshots.append(np.copy(y))
            times.append(t)
    return np.array(times), snapshots

# -----------------------------------------------
# Function to tune mu and Temperature to initial data
# -----------------------------------------------
def tune_mu_T(f, xq, wq, w_arr):
    fvals = f(xq)
    mass = np.dot(fvals / w_arr, wq)
    if mass == 0: raise ValueError("Mass is zero")
    mu = np.dot(xq * fvals / w_arr, wq) / mass
    Temp = np.dot(fvals * (xq - mu)**2 / w_arr, wq) / mass
    print("mass =", mass, "mu =", mu, "Temp =", Temp)
    return mu, Temp

# -----------------------------------------------
# Visualization helpers
# -----------------------------------------------

def plot_coeff_evolution(size, times, snapshots, snapshots_c, step, coeff_indices=[0,1,2,3]):
    snapshots = np.array(snapshots)
    snapshots_c = np.array(snapshots_c)
    plt.figure(figsize=size)
    
    # Classical
    for k in coeff_indices:
        plt.plot(times[::step], snapshots[::step,k], marker='.', markersize=10, label=fr'$f_{k}(t)$')
    
    # Constrained
    for k in coeff_indices:
        plt.plot(times[::step], snapshots_c[::step,k], '--x', markersize=8, label=fr'$f_{k}^c(t)$')
    
    plt.xlabel(r"$t$", fontsize=14)
    plt.ylabel(r"$\mathrm{coefficients}$", fontsize=14)
    plt.grid(True, linestyle='--')
    
    # Legend outside, two columns
    plt.legend(fontsize=14, ncol=2, bbox_to_anchor=(1.05, 1), loc='upper left')
    
    plt.tight_layout()
    plt.show()

def plot_moments_evolution(size, times, snapshots, snapshots_c, Poly, weight_arr, GQ, step,
                           phihat=None, moment_indices=[0,1,2], physical=False):
    """
    Plot evolution of moments (physical or algebraic) for classical and constrained solutions.
    Classical labels appear first in the legend, then constrained.

    Parameters
    ----------
    size : tuple
        Figure size, e.g., (8,6)
    times : array-like
        Time points.
    snapshots : array-like, shape (nt, N)
        Classical solution coefficients.
    snapshots_c : array-like, shape (nt, N)
        Constrained solution coefficients.
    Poly : callable
        Hermite polynomial generator, Poly(k)(x).
    weight_arr : array
        Pre-evaluated weight function at quadrature nodes.
    GQ : tuple (xq, wq)
        Quadrature nodes and weights.
    phihat : array, shape (N,M), optional
        Basis-to-moment mapping. Required if physical=False.
    moment_indices : list
        Indices of moments to plot (used only if physical=False).
    physical : bool
        If True, compute physical moments (mass, mean velocity, temperature).
        If False, use algebraic moments via phihat.
    """
    snapshots = np.atleast_2d(snapshots)
    snapshots_c = np.atleast_2d(snapshots_c)

    # Compute moments
    if physical:
        def compute_physical_moments_snapshots(snapshots):
            xq, wq = GQ
            nt = snapshots.shape[0]
            moments = np.zeros((nt, 3))
            for i in range(nt):
                fk = snapshots[i]
                fx = np.zeros_like(xq)
                for k in range(len(fk)):
                    fx += fk[k] * Poly(k)(xq) * np.sqrt(weight_arr)
                mass = np.dot(fx / weight_arr, wq)
                mean_v = np.dot(xq * fx / weight_arr, wq) / mass
                Temp = np.dot(fx * (xq - mean_v)**2 / weight_arr, wq) / mass
                moments[i, :] = [mass, mean_v, Temp]
            return moments
        moments = compute_physical_moments_snapshots(snapshots)
        moments_c = compute_physical_moments_snapshots(snapshots_c)
        labels = ['Mass', 'Mean velocity', 'Temperature']
        num_mom = 3
    else:
        if phihat is None:
            raise ValueError("phihat must be provided if physical=False")
        moments = snapshots @ phihat
        moments_c = snapshots_c @ phihat
        labels = [f"Mom. {q}" for q in moment_indices]
        num_mom = len(moment_indices)

    # Plot
    plt.figure(figsize=size)
    lines, legend_labels = [], []

    # Classical first
    for i in range(num_mom):
        l, = plt.plot(times[::step], np.abs(moments[::step,i]-moments[0,i]), marker='.', markersize=8)
        lines.append(l)
        legend_labels.append(f'Cl. {labels[i]}')

    # Constrained second
    for i in range(num_mom):
        l, = plt.plot(times[::step], np.abs(moments_c[::step,i]-moments_c[0,i]), '--x', markersize=8)
        lines.append(l)
        legend_labels.append(f'Cons. {labels[i]}')

    plt.xlabel("t", fontsize=14)
    plt.ylabel("$\mathrm{Moment~variation}$", fontsize=14)
    plt.grid(True, linestyle='--')
    plt.legend(lines, legend_labels, fontsize=12, ncol=2, loc='upper left')
    plt.tight_layout()
    plt.show()