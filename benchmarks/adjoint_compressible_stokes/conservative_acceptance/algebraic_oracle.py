"""Independent SVD/bordered diagnostic of exported actual matrices."""
import json
import numpy as np
from scipy.linalg import solve, svd

def read_system(path):
    d = json.loads(path.read_text())
    nv, np_ = d["nv"], d["np"]
    n = nv + np_
    free = np.flatnonzero(np.array(d["constrained"]) == 0)
    K = np.array(d["matrix"]).reshape(n, n)[np.ix_(free, free)]
    b = np.array(d["rhs"])[free]
    xyz = np.array(d["coordinates"]).reshape(n, d["dimension"])[free]
    component = np.array(d["components"])[free]
    pressure = (free >= nv).astype(float)
    scaling = np.where(pressure, d["scaling"], 1)
    j = np.sin(.3 + xyz @ np.arange(1, d["dimension"] + 1) + .4 * component) * (1-pressure)
    U, singular, Vh = svd(K)
    rank = int(np.sum(singular > 1e-11 * singular[0]))
    assert len(free) - rank == 1, (path, "unexpected nullity")
    L = U[:, -1]
    F = pressure / pressure.sum()
    # Conservative analytic left mode has no parameter dependence. For the
    # original incompatible problem L is an oracle completion, not a new solve.
    Z = pressure / np.linalg.norm(pressure) if d["conservative"] else L
    border = np.block([[K, Z[:, None]], [F[None, :], np.zeros((1, 1))]])
    reference = solve(border, np.r_[b, 0])
    dual = solve(border.T, np.r_[j, 0])
    assert np.linalg.norm(border @ reference - np.r_[b, 0]) < 1e-11
    assert np.linalg.norm(border.T @ dual - np.r_[j, 0]) < 1e-10
    dbeta = np.array(d["matrix_beta_derivative"]).reshape(n, n)[np.ix_(free, free)]
    dload = np.array(d["rhs_load_derivative"])[free]
    physical_left = scaling * L
    physical_left /= np.linalg.norm(physical_left)
    floor = float(abs(L @ b))
    report = dict(dofs=len(free), rank=rank, left_nullity=len(free)-rank, right_nullity=len(free)-rank, singular_gap=float(singular[-2]/singular[0]), scaled_rhs_norm=float(np.linalg.norm(b)),
                  left_null_absolute_residual=float(np.linalg.norm(K.T @ L)),
                  absolute_residual_floor=floor, relative_residual_floor=floor/max(np.linalg.norm(b), 1e-30),
                  physical_relative_floor=float(abs(physical_left @ (b/scaling))/max(np.linalg.norm(b/scaling), 1e-30)),
                  constant_pressure_right_residual=float(np.linalg.norm(K @ pressure)/np.linalg.norm(K)),
                  constant_pressure_left_residual=float(np.linalg.norm(K.T @ pressure)/np.linalg.norm(K)),
                  left_velocity_norm=float(np.linalg.norm(L[pressure == 0])),
                  bordered_multiplier=float(reference[-1]), reference_objective=float(j @ reference[:-1]),
                  reference_beta_derivative=float(-dual[:-1] @ dbeta @ reference[:-1]),
                  reference_load_derivative=float(dual[:-1] @ dload))
    if d["conservative"]:
        assert report["constant_pressure_left_residual"] < 1e-12
        assert report["relative_residual_floor"] < 1e-11
    else:
        # A different residual completion is a different modified forward map
        # when b is incompatible. Do not silently choose one as the original.
        alternative = np.block([[K, pressure[:, None]], [F[None, :], np.zeros((1, 1))]])
        alt = solve(alternative, np.r_[b, 0])
        report["completion_choice_velocity_difference"] = float(np.linalg.norm((alt[:-1]-reference[:-1])[pressure == 0]))
        report["completion_choice_objective_difference"] = float(j @ (alt[:-1]-reference[:-1]))
    if "physical_solution" in d:
        x = np.array(d["physical_solution"])[free] / scaling
        residual = K @ x - b
        report["actual_residual_norm"] = float(np.linalg.norm(residual))
        report["actual_relative_residual"] = float(np.linalg.norm(residual)/max(np.linalg.norm(b), 1e-30))
        report["actual_left_residual"] = float(L @ residual)
        report["actual_objective"] = float(j @ x)
        report["actual_velocity_reference_error"] = float(np.linalg.norm((x-reference[:-1])[pressure == 0]))
        report["scaled_state_norm"] = float(np.linalg.norm(x))
        report["maximum_physical_pressure"] = float(np.max(np.abs(np.array(d["physical_solution"])[free][pressure == 1])))
        # A computed SVD mode has finite residual. Include its error times
        # ||x|| when testing a bound, especially before pressure normalization.
        report["certified_residual_lower_bound"] = max(0, floor-report["left_null_absolute_residual"]*np.linalg.norm(x))
        assert np.linalg.norm(residual)+1e-12 >= report["certified_residual_lower_bound"]
    keys = [(int(c), *np.round(p, 12)) for c, p in zip(component, xyz)]
    order = sorted(range(len(free)), key=lambda i: keys[i])
    return report, dict(K=K, b=b, dbeta=dbeta, dload=dload,
                        reference_state=reference[:-1], velocity_mask=(pressure == 0),
                        physical_matrix=(K/scaling[:, None]/scaling[None, :])[np.ix_(order, order)],
                        keys=sorted(keys))

