import math

import numpy as np

from aquifer_pinn.physics import theis

Q, T, S = 500.0, 100.0, 1e-4


def s(rho, tau):
    return theis.drawdown(np.exp(rho), np.exp(tau), Q, T, S)


def test_exact_solution_satisfies_log_coordinate_pde():
    # central differences; h = 1e-3 keeps round-off in the second difference well below truncation
    h = 1e-3
    for p in np.log([5.0, 20.0, 80.0]):
        for q in np.log([0.01, 0.1, 0.5]):
            s_tau = (s(p, q + h) - s(p, q - h)) / (2 * h)
            s_rr = (s(p + h, q) - 2 * s(p, q) + s(p - h, q)) / h**2
            assert np.isclose(s_tau, (T / S) * np.exp(q - 2 * p) * s_rr, rtol=1e-4)


def test_well_flux_condition():
    h, r_w, t = 1e-4, 0.1, 0.5
    ds_drho = (s(math.log(r_w) + h, math.log(t)) - s(math.log(r_w) - h, math.log(t))) / (2 * h)
    assert np.isclose(-2 * math.pi * T * ds_drho, Q, rtol=1e-3)
