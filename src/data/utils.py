from ase import Atoms
from pathlib import Path
import numpy as np
from ase.io import read


EDGE_SEARCH_WINDOW = (-20.0, 50.0)
EDGE_THRESHOLD = 0.5
EDGE_DERIVATIVE_HALF_WIDTH = 10.0


def normalize_spectrum(conv_file: Path | str | np.ndarray,
                       pre_edge_width: float=20.0,
                       post_edge_width: float=50.0,
                       E0: float | None = None,
                       ) -> tuple[np.ndarray, np.ndarray]:
                       
    if isinstance(conv_file, (str, Path)):
        energy_xas = np.loadtxt(conv_file, skiprows=1) # (N,2) array
    else:
        energy_xas = np.asarray(conv_file, dtype=float)

    if energy_xas.ndim != 2 or energy_xas.shape[1] < 2:
        raise ValueError("Expected an (N, 2) spectrum array or a file containing one.")

    E = energy_xas[:, 0].astype(float)
    mu = energy_xas[:, 1].astype(float)

    # Finding edge energy E0 (onset of absorption) if file doesn't set 0 as reference
    if E0 is None:
        if np.min(np.abs(E)) > 5.0:
            dmu_dE = np.gradient(mu, E)
            E0 = E[np.argmax(dmu_dE)]
        else:
            E0 = 0.0

    # Finding pre- and post-edge masks
    pre_mask = E <= (E0 - pre_edge_width)
    post_mask = E >= (E0 + post_edge_width)

    if pre_mask.sum() < 2 or post_mask.sum() < 2:
        raise ValueError("not enough points in pre-edge or post-edge ranges for normalization")

    # Doing linear fits μ ~ m*E + b
    m_pre, b_pre = np.polyfit(E[pre_mask], mu[pre_mask], 1)
    m_post, b_post = np.polyfit(E[post_mask], mu[post_mask], 1)

    # Subtract pre-edge to shift the pre_line to mu = 0
    pre_line = m_pre*E + b_pre
    mu_corr = mu - pre_line

    # Computing normalized mu
    step = (m_post*E0 + b_post) - (m_pre*E0 + b_pre)
    mu_norm = mu_corr / step

    return np.column_stack([E, mu_norm]), energy_xas


def extract_conv(fdmnes_output_dir: Path | str) -> np.ndarray:
    if not isinstance(fdmnes_output_dir, Path):
        fdmnes_output_dir = Path(fdmnes_output_dir)

    energy_xas = {}
    for i, conv_file in enumerate(fdmnes_output_dir.glob('*conv.txt')):
        energy_xas[i] = np.loadtxt(conv_file, skiprows=1) # (N,2) array

    return energy_xas


def smooth_signal(y_arr, window=5):
    """
    Smooth a 1D signal with a simple moving average.

    Mathematically this slides a uniform kernel over ``y_arr`` and computes
    local dot products. With ``window=5``, interior points are replaced by the
    average of ``y[i-2:i+3]``.
    """
    y_arr = np.asarray(y_arr, dtype=float)
    if y_arr.size < window:
        return y_arr
    kernel = np.ones(window, dtype=float) / window
    return np.convolve(y_arr, kernel, mode="same")


def estimate_local_edge_energy(x_arr, y_arr, e0_tabulated):
    """
    We estimate the edge energy from the absolute spectrum using the following procedure:

    1) Use the `xraydb` tabulated edge energy as the reference center for the absorbing
       element and edge.
    
    2) Define a local absolute-energy search interval around that reference using
      `EDGE_SEARCH_WINDOW`.

    3) Find the first energy in the local search interval where the smoothed normalized
       spectrum reaches `EDGE_THRESHOLD`. 

    4) Use `EDGE_DERIVATIVE_HALF_WIDTH` to define a narrower energy range around that
       threshold-crossing energy.
 
    5) Choose the point in that narrower range where the derivative is maximal. This will 
       be our estimated edge energy. 
    """
    lo, hi = EDGE_SEARCH_WINDOW
    mask = (x_arr >= e0_tabulated + lo) & (x_arr <= e0_tabulated + hi)
    if mask.sum() < 3:
        raise ValueError(
            "not enough spectrum points near the tabulated edge to estimate E0_calc"
        )

    x_window = x_arr[mask]

    # Normalize spectrum for `EDGE_THRESHOLD` to have a physical meaning
    rel_spectrum = np.column_stack([x_arr - e0_tabulated, y_arr])
    norm_xas, _ = normalize_spectrum(rel_spectrum, E0=0.0)
    y_onset = smooth_signal(norm_xas[:, 1][mask]) # smooth spectrum for reliable derivatives

    crossings = np.flatnonzero(y_onset >= EDGE_THRESHOLD)
    if crossings.size:
        center = float(x_window[crossings[0]])
    else:
        center = e0_tabulated

    deriv_mask = (
        (x_window >= center - EDGE_DERIVATIVE_HALF_WIDTH)
        & (x_window <= center + EDGE_DERIVATIVE_HALF_WIDTH)
    )
    if deriv_mask.sum() < 3:
        raise ValueError("not enough points in the derivative window to estimate E0_calc")

    x_deriv = x_window[deriv_mask]
    y_deriv = y_onset[deriv_mask]
    derivative = np.gradient(y_deriv, x_deriv)

    return float(x_deriv[np.nanargmax(derivative)])
