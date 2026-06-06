"""
Core finite-difference CV simulator.

Physics
-------
Explicit Euler time-stepping with a 3-point spatial stencil for 1-D diffusion,
Butler-Volmer kinetics at the electrode surface, and (optionally) a WKB
tunneling factor to model current attenuation through a growing oxide film.

Optimisations over a naive implementation
------------------------------------------
1. Butler-Volmer exp arrays precomputed once outside the time loop.
2. Spatial diffusion update vectorised with NumPy slice ops (replaces inner
   Python for-loop over ~√L grid points).
3. Rolling 2-row concentration arrays instead of (L+1)×j matrices.
4. Passivation=0 path skips all charge-density tracking (that state is unused
   when there is no oxide film).
5. Passivation=1 path eliminates the per-step if/else branch and replaces
   cumtrapz (O(L) per call → O(L²) total) with an O(1) incremental trapezoid.
6. Tunneling sqrt factors precomputed once; only a scalar exp evaluated each
   step instead of a length-L array.
"""

import numpy as np

# Physical constants (SI-compatible units used throughout)
_F = 96485.0          # Faraday constant [C/mol]
_R = 8.3145           # gas constant [J/(mol·K)]
_T = 298.15           # temperature [K]
_f = _F / (_R * _T)   # normalised Faraday constant [1/V]

# Prefactor: 4π · sqrt(2 m_e) / hbar  [1/(Å · eV^0.5)]
# (= 4π × 0.081537739 in natural units used by the WKB formula here)
_TUNNEL_CONST = 4.0 * np.pi * 0.081537739


# ---------------------------------------------------------------------------
# Public interface
# ---------------------------------------------------------------------------

def simulate_cv(params=None, **kwargs):
    """Simulate a cyclic voltammogram.

    Can be called with an ``lmfit.Parameters`` object::

        eta, J = simulate_cv(params)

    or with plain keyword arguments::

        eta, J = simulate_cv(L=1500, DM=0.45, C=1e-6, D=1e-5,
                             etai=1.0, etaf=-1.0, v=0.001,
                             n=1.0, alpha=0.5, k0=1.0,
                             eta0=0.0)

    Parameters
    ----------
    L : int
        Number of finite-difference time steps.  Higher → more accurate but
        slower.  Stability requires ``DM ≤ 0.5``.
    DM : float
        Dimensionless model diffusion coefficient (≤ 0.5 for stability).
    C : float
        Initial concentration of the oxidised species [mol/cm³].
    D : float
        Diffusion coefficient of both species [cm²/s].
    etai : float
        Initial overpotential [V].
    etaf : float
        Final (turning-point) overpotential [V].
    v : float
        Potential sweep rate [V/s].
    n : float
        Number of electrons transferred per reaction event.
    alpha : float
        Dimensionless charge-transfer coefficient (0 < α < 1).
    k0 : float
        Standard heterogeneous rate constant [cm/s].
    eta0 : float
        Formal potential [V] (shifts the output potential axis).
    bb : float, optional
        Passivation thickness proportionality constant [cm²·Å/(mA·s)].
    passivation : int, optional
        0 = no passivation (default), 1 = WKB tunneling model.
    v0 : float, optional
        Tunneling barrier height (V_B − ΔE) [eV].
    chargeDens_init : float, optional
        Initial charge density [C/cm²].

    Returns
    -------
    eta : ndarray
        Overpotential axis [V], length L−1.
    J : ndarray
        Current density [mA/cm²], length L−1.
    """
    if params is not None:
        try:
            # lmfit Parameters object
            kw = {k: params[k].value for k in params}
        except AttributeError:
            # plain dict or mapping
            kw = dict(params)
        kw.update(kwargs)   # explicit kwargs take priority
    else:
        kw = kwargs
    return _simulate(**kw)


# ---------------------------------------------------------------------------
# Internal implementation
# ---------------------------------------------------------------------------

def _simulate(L, DM, C, D, etai, etaf, v, n, alpha, k0, eta0,
              bb=12.0, passivation=0, v0=5.0, chargeDens_init=1e-100,
              **_ignored):
    """Validated simulation entry point (all parameters as plain floats)."""
    L = int(L)

    # Derived grid parameters
    tk  = 2.0 * (etai - etaf) / v
    Dt  = tk / L
    Dx  = np.sqrt(D * Dt / DM)
    j   = int(np.ceil(4.2 * L**0.5) + 5)  # number of spatial grid points
    DxD = Dx / D

    # Potential sweep
    t    = Dt * np.arange(L, dtype=float)
    eta1 = etai - v * t
    eta2 = etaf + v * t
    eta  = np.concatenate((eta1[eta1 > etaf], eta2[eta2 <= etai]))
    d_eta = abs(float(eta[1] - eta[0]))
    Enorm = eta * _f

    # Butler-Volmer rate arrays — precomputed once for all time steps
    kc_base = k0 * np.exp(-alpha * n * Enorm)
    ka_base = k0 * np.exp((1.0 - alpha) * n * Enorm)

    # Rolling 2-row concentration buffers (avoids large matrix allocation)
    O_curr = np.full(j, C, dtype=float)
    R_curr = np.zeros(j, dtype=float)
    O_next = np.full(j, C, dtype=float)
    R_next = np.zeros(j, dtype=float)

    JO = np.zeros(L + 1, dtype=float)

    if passivation == 1:
        # Precompute tunneling sqrt factors for every potential step
        t1a = v0 - 0.5 * eta
        t2a = v0 + 0.5 * eta
        sqrt_t1a = np.sqrt(np.where(t1a >= 0, t1a, np.nan))
        sqrt_t2a = np.sqrt(np.where(t2a >= 0, t2a, np.nan))
        dt_factor = (d_eta / v) * (_F * float(n))
        _loop_passivation(
            L, DM, DxD, kc_base, ka_base,
            float(bb), float(chargeDens_init), dt_factor,
            sqrt_t1a, sqrt_t2a,
            O_curr, R_curr, O_next, R_next, JO,
        )
    else:
        _loop_no_passivation(
            L, DM, DxD, kc_base, ka_base,
            O_curr, R_curr, O_next, R_next, JO,
        )

    currDens = (-float(n) * _F * JO) * 1000.0   # [mA/cm²]
    return eta[:-1] + eta0, currDens[:-1]


def _loop_no_passivation(L, DM, DxD, kc_base, ka_base,
                         O_curr, R_curr, O_next, R_next, JO):
    """Time loop for passivation=0.

    No charge density tracking needed (w_c = w_a = 1 throughout).
    """
    for i in range(L - 1):
        kc_t = kc_base[i + 1]
        ka_t = ka_base[i + 1]

        # Vectorised diffusion update (replaces inner spatial loop)
        O_next[1:-1] = O_curr[1:-1] + DM * (
            O_curr[2:] + O_curr[:-2] - 2.0 * O_curr[1:-1])
        R_next[1:-1] = R_curr[1:-1] + DM * (
            R_curr[2:] + R_curr[:-2] - 2.0 * R_curr[1:-1])

        # Surface flux and boundary condition
        JO_new = ((kc_t * O_next[1] - ka_t * R_next[1])
                  / (1.0 + DxD * (kc_t + ka_t)))
        JO[i + 1]  = JO_new
        O_next[0]  = O_next[1] - JO_new * DxD
        R_next[0]  = R_next[1] + JO_new * DxD

        O_curr, O_next = O_next, O_curr
        R_curr, R_next = R_next, R_curr


def _loop_passivation(L, DM, DxD, kc_base, ka_base,
                      bb, chargeDens_init, dt_factor,
                      sqrt_t1a, sqrt_t2a,
                      O_curr, R_curr, O_next, R_next, JO):
    """Time loop for passivation=1 (WKB tunneling through growing oxide).

    Uses an O(1)-per-step incremental trapezoid to track charge density
    instead of calling cumtrapz on the full JO array each iteration.
    The if/else passivation branch is moved outside this function, so the
    hot loop contains no conditionals other than the max update.
    """
    max_chargeDens = chargeDens_init  # grows monotonically
    cumsum_JO = 0.0
    JO_prev   = 0.0

    for i in range(L - 1):
        # Oxide thickness from current charge density
        dd = max_chargeDens * bb * 1000.0
        idx = i + 1

        # Scalar WKB tunneling factors (one exp per species per step)
        w_c = abs(float(np.exp(-_TUNNEL_CONST * dd * sqrt_t2a[idx])))
        w_a = abs(float(np.exp(-_TUNNEL_CONST * dd * sqrt_t1a[idx])))
        kc_t = kc_base[idx] * w_c
        ka_t = ka_base[idx] * w_a

        # Vectorised diffusion update
        O_next[1:-1] = O_curr[1:-1] + DM * (
            O_curr[2:] + O_curr[:-2] - 2.0 * O_curr[1:-1])
        R_next[1:-1] = R_curr[1:-1] + DM * (
            R_curr[2:] + R_curr[:-2] - 2.0 * R_curr[1:-1])

        # Surface flux and boundary condition
        JO_new = ((kc_t * O_next[1] - ka_t * R_next[1])
                  / (1.0 + DxD * (kc_t + ka_t)))
        JO[i + 1]  = JO_new
        O_next[0]  = O_next[1] - JO_new * DxD
        R_next[0]  = R_next[1] + JO_new * DxD

        # O(1) incremental trapezoid → charge density
        cumsum_JO += 0.5 * (JO_prev + JO_new)
        charge = cumsum_JO * dt_factor
        if charge > max_chargeDens:
            max_chargeDens = charge

        O_curr, O_next = O_next, O_curr
        R_curr, R_next = R_next, R_curr
        JO_prev = JO_new
