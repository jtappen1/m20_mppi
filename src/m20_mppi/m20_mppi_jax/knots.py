
import numpy as np

def interp_matrix(cfg) -> np.ndarray:
    """
    Builds the B matrix once upon start
    """
    # set up step times (num_steps * dt)
    t = np.arange(cfg.H) * cfg.DT 
    s = np.round(t / cfg.DT_KNOT, 9)
    n = np.clip(np.floor(s).astype(int), 0, cfg.N_KNOT - 2)
    f = s - n
    B = np.zeros((cfg.H, cfg.N_KNOT))
    rows = np.arange(cfg.H)
    B[rows, n] = 1 - f
    B[rows, n+1] = f
    return B

def shift_knots(u, dt, cfg) -> np.ndarray:
    """
    Shifts the created knots over by dt, and then applys the weights to the old knots.
    """
    t = np.arange(cfg.N_KNOT) * cfg.DT_KNOT + dt
    s = np.clip(np.round(t / cfg.DT_KNOT, 9),0,cfg.N_KNOT - 1)
    n = np.clip(np.floor(s).astype(int), 0, cfg.N_KNOT - 2)
    f = s - n
    W = np.zeros((cfg.N_KNOT, cfg.N_KNOT))
    rows = np.arange(cfg.N_KNOT)
    W[rows, n] = 1 - f
    W[rows, n+1] = f
    return W @ u






def knot_sample_matrix(cfg) -> np.ndarray:
    """(N_KNOT, H): A @ x is a per-step signal x (H, ...) at the knot times, linear between steps and
    held at the last step past the horizon. Used to put the per-step bias into the knots' frame."""
    s = np.clip(np.round(np.arange(cfg.N_KNOT) * cfg.DT_KNOT / cfg.DT, 9), 0, cfg.H - 1)
    n = np.clip(np.floor(s).astype(int), 0, cfg.H - 2)
    f = s - n
    A = np.zeros((cfg.N_KNOT, cfg.H))
    rows = np.arange(cfg.N_KNOT)
    A[rows, n] = 1 - f
    A[rows, n + 1] = f
    return A
