"""
utils.py - SRI partial-redundant mask analysis utilities
=========================================================
Extracted from:
  partial_redundant_mask_6hole_analysis_lmfit_v1.ipynb    (2026-03-23)
  partial_redundant_mask_6hole_analysis_curvefit_v1.ipynb (2026-06-03)
  partial_redundant_mask_6hole_analysis_lmfit_v2.ipynb    (2026-06-04)
  partial_redundant_mask_simulation_analysis_curvefit_v1.ipynb (2026-09-07)

Conflict resolution
-------------------
* All functions: newest version wins (most recent notebook that defines them).
* find_redundant_locs_kdtree, predict_vis, fit_visibilities_curvefit,
  plot_visibility_diagnostics: the hardcoded `tol` argument has been
  replaced by `redundancy_tol: float = 1e-3` so each call site can
  supply the appropriate value (measured data: ~1e-1; simulated: 1e-3).
* gaussian_visibility_with_gains_AP / _RI retain their two-argument
  signature (locs, params) required by scipy.optimize.curve_fit; they
  call find_redundant_locs_kdtree with the default 1e-3 tolerance.
  Pass a wrapper/partial to fit_visibilities_curvefit if you need a
  different tolerance at this level.
* lmfit_v1-only functions _pack_params_into_vector, lmfit_to_visibilities,
  extract_abc_and_gains_RI are dropped - superseded by lmfit_v2's
  pack_params / unpack_params / fit_visibilities_lmfit.

Usage
-----
    from utils import *            # from the codes/ directory
    # or
    import sys; sys.path.insert(0, "/path/to/codes")
    import utils
"""

from __future__ import annotations

import os
import copy
import re

from numpy.typing import NDArray
from typing import Callable, List, Dict, Optional, Sequence, Tuple, Union

import numpy as NP
import scipy as SP
import numpy.linalg as NPLA
import scipy.linalg as SPLA

import lmfit
from scipy.optimize import curve_fit
from scipy.spatial import cKDTree

import matplotlib.pyplot as PLT
from matplotlib.widgets import Slider
from matplotlib.patches import Circle, Ellipse, Arc
from matplotlib.lines import Line2D

from astroutils import mathops as MO
from astroutils import geometry as GEOM


# ========================================================================
# Some jacobians
# ========================================================================


def vectorized_covariance(arr, vecaxis=-1, avgaxis=-2):
    arr = NP.moveaxis(arr, vecaxis, -1)
    vecaxis = -1
    arr = NP.moveaxis(arr, avgaxis, -2)
    avgaxis = -2
    n = arr.shape[avgaxis]
    avg = NP.mean(arr, axis=avgaxis, keepdims=True)
    dev = arr - avg 
    cov = NP.einsum('...ij,...ik->...jk', dev, dev.conj()) / (n-1)
    return cov

def _sqrt_inv_from_cov(cov: NDArray[NP.floating]) -> NDArray[NP.floating]:
    """
    Compute a matrix S such that S @ S.T = inv(cov).
    Prefer Cholesky; fall back to symmetric sqrt of eigen-decomposition.
    """
    inv_cov = NPLA.inv(cov)

    # Try Cholesky factorization
    try:
        return NPLA.cholesky(inv_cov)
    except NPLA.LinAlgError:
        # Fall back to eigen-based sqrt
        evals, evecs = NPLA.eigh(inv_cov)
        if NP.any(evals < -1e-12):
            raise NPLA.LinAlgError("Inverse covariance not positive semi-definite.")

        evals = NP.clip(evals, 0.0, None)
        sqrt_evals = NP.sqrt(evals)
        return (evecs * sqrt_evals) @ evecs.T

def jacobian_of_baselines(ind_pairs, nax=2, ref_hole=0):
    """Compute the Jacobian of baselines w.r.t. hole locations.

    Args:
        ind_pairs: (nbl, 2) array of hole index pairs for each baseline.
        locs: (nholes, 3) array of hole locations.

    Returns:
        jMtrx: (3*nbl, 3*nholes) Jacobian matrix.
    """

    a1 = ind_pairs[:,0]
    a2 = ind_pairs[:,1]
    cross_ind = NP.where(a1 != a2)[0]

    a1_in_cross_pairs = a1[cross_ind]
    a2_in_cross_pairs = a2[cross_ind]
    nbl = cross_ind.size

    holes = NP.unique(ind_pairs) # Sorted by hold id
    nholes = holes.size 

    jMtrx = NP.zeros((nax*nbl, nax*nholes))

    # Row indices expanded per coordinate
    rows = NP.arange(nax *nbl)

    # Column indices for a1 and a2 expanded per coordinate
    cols_a1 = NP.arange(nax).reshape(-1,1) * nholes + a1_in_cross_pairs.reshape(1,-1)
    cols_a1 = cols_a1.ravel() 
    cols_a2 = NP.arange(nax).reshape(-1,1) * nholes + a2_in_cross_pairs.reshape(1,-1)
    cols_a2 = cols_a2.ravel()

    # Assign values (one-to-one mapping)
    jMtrx[rows, cols_a1] = 1
    jMtrx[rows, cols_a2] = -1

    # Columns to remove
    axs = NP.arange(nax)
    cols_to_remove = axs * nholes + ref_hole

    # Build mask for columns to keep
    mask = NP.ones(jMtrx.shape[1], dtype=bool)
    mask[cols_to_remove] = False

    # Apply mask
    jMtrx = jMtrx[:, mask]

    return jMtrx

def jacobian_of_pairs(locs):
    if not isinstance(locs, NP.ndarray):
        raise TypeError('Input locs must be a numpy array')

    col1 = locs[:,0]**2 # u**2
    col2 = locs[:,0]*locs[:,1] # uv
    col3 = locs[:,1]**2 # v**2

    jMtrx = -0.5 * NP.concatenate([col1.reshape(-1,1), col2.reshape(-1,1), col3.reshape(-1,1)], axis=-1) 

    return jMtrx

def jacobian_of_pairs_with_gain_amplitudes(pairs: NP.ndarray, locs: NP.ndarray, auto=False) -> NP.ndarray:
    """
    Construct the gains matrix based on the element pairs.

    Parameters:
        pairs (NP.ndarray): Array of shape (npairs, 2), where each row represents a pair of elements.

    Returns:
        NP.ndarray: Gains matrix of shape (npairs, nelements), where nelements is the number of unique elements
                    in `pairs`.
    """
    if not isinstance(pairs, (list,NP.ndarray)):
        raise TypeError('Input pairs must be a list or numpy array')
    pairs = NP.asarray(pairs)
    if pairs.ndim == 1:
        if pairs.size != 2:
            raise ValueError('Input pairs contains invalid shape')
    elif pairs.ndim == 2:
        if pairs.shape[-1] != 2:
            raise ValueError('Input pairs contains invalid shape')
    else:
        raise ValueError('Input pairs contains invalid shape')
    pairs = NP.asarray(pairs).reshape(-1,2)

    if not isinstance(locs, NP.ndarray):
        raise TypeError('Input locs must be a numpy array')

    if pairs.shape[1] != 2:
        raise ValueError("pairs must have shape (npairs, 2)")

    # Find all unique elements and their mapping to indices
    unique_elements, inverse_map = NP.unique(pairs, return_inverse=True)

    # Number of unique elements and pairs
    npairs = pairs.shape[0]
    nelements = unique_elements.size

    # Create row and column indices for 1s in the gains matrix
    row_indices = NP.repeat(NP.arange(npairs), 2)  # Repeat each pair index twice
    col_indices = inverse_map  # Flattened indices mapping to unique elements

    # Initialize the gains amplitude matrix and fill it with 1s
    gmat_amp = NP.zeros((npairs, nelements), dtype=int)
    gmat_amp[row_indices, col_indices] = 1

    # col1 = -0.5 * locs[:,0]**2 # u**2
    # col2 = -0.5 * locs[:,0]*locs[:,1] # uv
    # col3 = -0.5 * locs[:,1]**2 # v**2

    # jMtrx = NP.concatenate([col1.reshape(-1,1), col2.reshape(-1,1), col3.reshape(-1,1), gmat_amp], axis=-1)
    # if auto:
    #     row = NP.concatenate([NP.zeros((1,3)), ])

    jMtrx = jacobian_of_pairs(locs)
    jMtrx = NP.concatenate([jMtrx, gmat_amp], axis=-1)

    return jMtrx

# ========================================================================
# Hole position generators (regular geometries)
# ========================================================================


def make_hole_locs(
    pattern: str,
    **kwargs,
) -> NDArray[NP.floating]:
    """
    Generate hole locations for a given geometric pattern, centred at origin.

    Parameters
    ----------
    pattern : str
        One of 'rectangle' or 'hexagon'.
    **kwargs :
        For 'rectangle':
            nx : int — number of elements along x
            ny : int — number of elements along y
            dx : float, optional — spacing along x (default 1.0)
            dy : float, optional — spacing along y (default 1.0)
        For 'hexagon':
            nedge : int — number of elements along the central row
            dx : float, optional — unit spacing (default 1.0)

    Returns
    -------
    hole_locs : (nholes, 2)
        Hole positions centred at origin.
    """
    if pattern == 'rectangle':
        nx = kwargs['nx']
        ny = kwargs['ny']
        dx = kwargs.get('dx', 1.0)
        dy = kwargs.get('dy', 1.0)

        xs = NP.arange(nx).astype(NP.float64) * dx
        ys = NP.arange(ny).astype(NP.float64) * dy
        xx, yy = NP.meshgrid(xs, ys)
        hole_locs = NP.column_stack([xx.ravel(), yy.ravel()])

    elif pattern == 'hexagon':
        nedge = kwargs['nedge']   # number of elements on central row
        dx    = kwargs.get('dx', 1.0)
        dy    = dx * NP.sin(NP.pi/3)  # vertical spacing for regular hexagon
        
        # Number of elements per row: nedge, nedge+1, ..., 2*nedge-1, ..., nedge+1, nedge
        # e.g. nedge=3: 3,4,5,4,3 — nedge=2: 2,3,2
        nrows = 2 * nedge - 1
        ntotal = nedge * (nedge + nrows) - nrows # Total number of elements in the hexagonal pattern
        # row_counts  = (
        #     list(range(nedge, 2 * nedge))      # ascending: nedge ... 2*nedge-1
        #     + list(range(2 * nedge - 1, nedge - 1, -1))  # descending: 2*nedge-1 ... nedge
        # )

        # Remove duplicate middle row
        # row_counts = list(range(nedge, 2 * nedge)) + list(range(2 * nedge - 1, nedge - 1, -1))
        row_counts = list(range(nedge, 2 * nedge - 1)) + [2 * nedge - 1] + list(range(2 * nedge - 2, nedge - 1, -1))

        # locs = NP.empty((ntotal, 2))
        locs_list = []
        for row_idx, count in enumerate(row_counts):
            y = (row_idx - (nrows - 1) / 2) * dy
            # Centre each row horizontally
            xs = (NP.arange(count) - (count - 1) / 2) * dx
            xyrow = NP.concatenate([xs.reshape(-1,1), y+NP.zeros((count, 1))], axis=-1)
            locs_list.append(xyrow)

        hole_locs = NP.concatenate(locs_list, axis=0)
    else:
        raise ValueError(f"Unknown pattern '{pattern}'. Choose 'rectangle' or 'hexagon'.")

    # --- Centre at origin ---
    hole_locs -= hole_locs.mean(axis=0)

    return hole_locs

def plot_hole_locs(
    hole_locs: NDArray[NP.floating],
    hole_dia: Optional[float] = None,
    fig=None,
    ax=None,
    figsize: Tuple[float, float] = (4, 4),
) -> Tuple:
    """
    Plot hole locations with index annotations.

    If hole_dia is provided, holes are drawn as empty circles scaled
    relative to the hole positions. Otherwise filled markers are used.

    Parameters
    ----------
    hole_locs : (nholes, 2)
        Hole positions in physical units.
    hole_dia : float or None, optional
        Hole diameter in the same units as hole_locs. If provided, holes
        are drawn as empty circles to scale.
    fig, ax : optional
        Existing matplotlib figure and axes.
    figsize : tuple of float, optional
        Figure size in inches. Default (4, 4).

    Returns
    -------
    fig, ax : matplotlib figure and axes.
    """

    hole_locs = NP.asarray(hole_locs)
    nholes = hole_locs.shape[0]

    if fig is None or ax is None:
        fig, ax = PLT.subplots(1, 1, figsize=figsize)

    if hole_dia is None:
        # --- Filled markers ---
        ax.scatter(hole_locs[:, 0], hole_locs[:, 1],
                   s=40, color='black', zorder=3)
    else:
        # --- Empty circles to scale ---
        radius = hole_dia / 2
        for i in range(nholes):
            circle = Circle(
                xy=(hole_locs[i, 0], hole_locs[i, 1]),
                radius=radius,
                edgecolor='black',
                facecolor='none',
                linewidth=1.0,
                zorder=3,
            )
            ax.add_patch(circle)

    # --- Annotate hole indices ---
    for i in range(nholes):
        ax.annotate(
            str(i),
            xy=(hole_locs[i, 0], hole_locs[i, 1]),
            xytext=(0, 6),
            textcoords='offset points',
            ha='center', va='bottom',
            fontsize=9,
        )

    # --- Axis limits ---
    margin = 1.2 * NP.max(NP.abs(hole_locs))
    if hole_dia is not None:
        margin = max(margin, 1.2 * (NP.max(NP.abs(hole_locs)) + hole_dia / 2))
    ax.set_xlim(-margin, margin)
    ax.set_ylim(-margin, margin)
    ax.set_aspect('equal')

    ax.set_xlabel(r'$x$')
    ax.set_ylabel(r'$y$')
    ax.axhline(0, color='gray', linewidth=0.5, linestyle=':')
    ax.axvline(0, color='gray', linewidth=0.5, linestyle=':')

    PLT.tight_layout()

    return fig, ax

# ========================================================================
# Baseline vectors from hole positions
# ========================================================================


def hole_separations(
    antpos: NDArray[NP.floating],
    auto: bool = True
) -> Tuple[NDArray[NP.floating], NDArray[NP.integer]]:
    """
    Compute separation vectors pos[i] - pos[j] for hole/antenna positions.
    Uses only the upper-triangular (i <= j if auto=True, i < j otherwise).

    Parameters
    ----------
    antpos : NDArray[np.floating]
        Array of shape (M, D) containing positions in D dimensions.
    auto : bool, optional
        If True (default), include auto-correlations (i == j), giving
        M(M+1)/2 separations. If False, use only i < j, giving M(M-1)/2.

    Returns
    -------
    seps : NDArray[np.floating]
        Separation vectors of shape (N, D), where N is as above.
    pairs : NDArray[np.integer]
        Array of shape (N, 2) containing the (i, j) index pairs.
    """
    M, D = antpos.shape

    # Choose upper-triangular indices
    if auto:
        i, j = NP.triu_indices(M, k=0)   # includes i == j
    else:
        i, j = NP.triu_indices(M, k=1)   # excludes diagonal

    # Vectorised separation computation
    # Result shape: (N, D)
    seps = antpos[i] - antpos[j]

    # Index pairs as an (N,2) array
    pairs = NP.column_stack((i, j))

    return seps, pairs

def plot_baseline_locs(
    bl_locs: NDArray[NP.floating],
    redundant_groups: Optional[List[List[int]]] = None,
    hole_dia: Optional[float] = None,
    conjugate: bool = True,
    fig=None,
    ax=None,
    figsize: Tuple[float, float] = (4, 4),
) -> Tuple:
    """
    Plot baseline (hole separation) locations on u-v axes.

    Parameters
    ----------
    bl_locs : (nbaselines, 2)
        Baseline separation vectors in physical units.
    redundant_groups : list of list of int, optional
        Each inner list contains indices into bl_locs that are redundant.
        If provided, one marker is plotted per group at the representative
        baseline location, annotated with the number of redundant baselines.
        If None, all baselines are plotted.
    hole_dia : float or None, optional
        Hole diameter in the same units as bl_locs. If provided, empty
        circles of diameter 2*hole_dia are used. Otherwise a default small
        radius is used.
    conjugate : bool, optional
        If True (default), also plot conjugate baselines at -bl_locs as
        dashed empty circles with the same redundancy annotation.
    fig, ax : optional
        Existing matplotlib figure and axes.
    figsize : tuple of float, optional
        Figure size in inches. Default (4, 4).

    Returns
    -------
    fig, ax : matplotlib figure and axes.
    """
    bl_locs = NP.asarray(bl_locs)

    if fig is None or ax is None:
        fig, ax = PLT.subplots(1, 1, figsize=figsize)

    # --- Determine which locations to plot and their annotations ---
    if redundant_groups is not None:
        plot_locs   = bl_locs[[group[0] for group in redundant_groups]]
        annotations = [str(len(group)) for group in redundant_groups]
    else:
        plot_locs   = bl_locs
        annotations = [None] * len(bl_locs)

    # --- Default radius if hole_dia not provided ---
    max_bl = NP.max(NP.abs(bl_locs))
    marker_radius = hole_dia if hole_dia is not None else 0.02 * max_bl

    # --- Plot empty circles and optionally conjugates ---
    for i, loc in enumerate(plot_locs):
        # Direct baseline — solid
        circle = Circle(
            xy=(loc[0], loc[1]),
            radius=marker_radius,
            edgecolor='black',
            facecolor='none',
            linewidth=1.0,
            linestyle='-',
            zorder=3,
        )
        ax.add_patch(circle)
        if annotations[i] is not None:
            ax.annotate(
                annotations[i],
                xy=(loc[0], loc[1]),
                xytext=(0, 6),
                textcoords='offset points',
                ha='center', va='bottom',
                fontsize=8,
            )

        # Conjugate baseline — dashed
        if conjugate:
            conj_loc = -loc
            circle_conj = Circle(
                xy=(conj_loc[0], conj_loc[1]),
                radius=marker_radius,
                edgecolor='black',
                facecolor='none',
                linewidth=1.0,
                linestyle=':',
                zorder=3,
            )
            ax.add_patch(circle_conj)
            if annotations[i] is not None:
                ax.annotate(
                    annotations[i],
                    xy=(conj_loc[0], conj_loc[1]),
                    xytext=(0, 6),
                    textcoords='offset points',
                    ha='center', va='bottom',
                    fontsize=8,
                )

    # --- Axis limits ---
    margin = 1.2 * (max_bl + marker_radius)
    ax.set_xlim(-margin, margin)
    ax.set_ylim(-margin, margin)
    ax.set_aspect('equal')

    ax.set_xlabel(r'$u$')
    ax.set_ylabel(r'$v$')
    ax.axhline(0, color='gray', linewidth=0.5, linestyle=':')
    ax.axvline(0, color='gray', linewidth=0.5, linestyle=':')

    return fig, ax

# ========================================================================
# Hole position estimation from measured baseline vectors
# ========================================================================


def fit_hole_positions(
    element_pair_locs_in_cross: NDArray[NP.floating],
    element_pairs: NDArray[NP.integer],
    nholes: int,
    ref_hole: int = 0,
    nax: int = 2,
    cov_noise: Optional[NDArray[NP.floating]] = None,
) -> NDArray[NP.floating]:
    """
    Estimate hole positions from measured cross-correlation baseline vectors
    using weighted least squares via the baseline Jacobian.

    The reference hole is pinned to the origin.  All other hole positions
    are solved for jointly.

    Parameters
    ----------
    element_pair_locs_in_cross : NDArray[np.floating], shape (..., nbl_cross, nax)
        Measured baseline vectors for cross-correlations only (i != j).
        Leading dimensions (frames, realisations, etc.) are averaged out
        before the solve; the last two axes must be (nbl_cross, nax).
    element_pairs : NDArray[np.integer], shape (nbl_cross, 2)
        Hole-index pairs (a1, a2) corresponding to the baselines in
        element_pair_locs_in_cross.  Only cross-pairs (a1 != a2) should
        be included.
    nholes : int
        Total number of holes.
    ref_hole : int, optional
        Index of the reference hole whose position is fixed at the origin
        (default 0).
    nax : int, optional
        Number of spatial axes (default 2 for u, v).
    cov_noise : NDArray[np.floating], shape (nbl_cross*nax, nbl_cross*nax) or None
        Noise covariance of the stacked baseline measurements.  If None,
        an identity matrix is used (uniform weighting).

    Returns
    -------
    hole_pos : NDArray[np.floating], shape (nholes, nax)
        Estimated hole positions.  The reference hole is at the origin.

    Notes
    -----
    The solve is a weighted least-squares problem:

        J^T C^{-1} J  x  =  J^T C^{-1} b

    where J is the baseline Jacobian (from jacobian_of_baselines),
    C is cov_noise, and b is the mean measured baseline vector stacked
    over all axes.  The solution x gives the (nholes-1)*nax free
    coordinates, which are then reshaped and the reference hole
    re-inserted at index ref_hole.
    """
    nbl_cross = element_pairs.shape[0]

    if cov_noise is None:
        cov_noise = NP.eye(nbl_cross * nax)

    # Build Jacobian: shape (nbl_cross*nax, (nholes-1)*nax)
    jbl = jacobian_of_baselines(element_pairs, nax=nax, ref_hole=ref_hole)

    # Weighted pseudo-inverse solution matrix
    cov_inv = NPLA.inv(cov_noise)
    sol_mat = NPLA.pinv(jbl.T @ cov_inv @ jbl) @ jbl.T @ cov_inv
    # sol_mat shape: ((nholes-1)*nax, nbl_cross*nax)

    # Average over all leading dimensions (frames, realisations, etc.)
    avg_axes = tuple(range(element_pair_locs_in_cross.ndim - 2))
    mean_locs = NP.mean(element_pair_locs_in_cross, axis=avg_axes)
    # mean_locs shape: (nbl_cross, nax)

    # Solve: stacked rhs is (nbl_cross*nax,) in Fortran (column-major) order
    # so that [u0, v0, u1, v1, ...] layout matches the Jacobian construction
    rhs = mean_locs.T.ravel()  # shape (nbl_cross*nax,)
    hole_pos_raveled = sol_mat @ rhs  # shape ((nholes-1)*nax,)

    # Reshape to (nholes-1, nax) and re-insert the reference hole at origin
    hole_pos = hole_pos_raveled.reshape(nax, nholes - 1).T
    hole_pos = NP.insert(hole_pos, ref_hole, NP.zeros(nax), axis=0)

    return hole_pos


# ========================================================================
# Redundancy of locations
# ========================================================================


def find_redundant_locs_kdtree(
    locs: NDArray[NP.floating], 
    redundancy_tol: float = 1e-3
) -> Tuple[List[List[int]], NDArray[NP.integer]]:
    """
    Find groups of redundant D-dimensional coordinates using a KD-tree.
    Two points are considered redundant if their Euclidean distance
    is <= redundancy_tol.

    Parameters
    ----------
    locs : NDArray[np.floating]
        Array of shape (M, D), where M is the number of points and
        D is the dimensionality of the coordinates.
    redundancy_tol : float, optional
        Euclidean distance tolerance defining redundancy, by default 1e-3

    Returns
    -------
    List[List[int]]
        A list of groups, where each group is a list of integer indices
        of redundant locations. Order of indices is preserved based on
        first appearance.
    unique_indices : NDArray[np.integer]
        Array of shape (len(groups),) containing one representative
        index per group (the first index in each group).
    """

    M = locs.shape[0]
    tree = cKDTree(locs)

    visited = NP.zeros(M, dtype=bool)
    groups: List[List[int]] = []
    unique: List[int] = []

    for i in range(M):
        if visited[i]:
            continue

        # Query neighbors in the D-dimensional KD-tree
        neighbors = tree.query_ball_point(locs[i], r=redundancy_tol)

        # Preserve sorted order of indices
        neighbors_sorted = sorted(neighbors)

        groups.append(neighbors_sorted)
        visited[neighbors_sorted] = True

        # First element is the representative
        unique.append(neighbors_sorted[0])

    return (groups, NP.array(unique, dtype=int))

# ========================================================================
# Gaussian beam parameters from quadratic form
# ========================================================================
#
# ## Estimate Gaussian beam parameters from Quadratic form,
# $ a u^2 + b uv + c v^2 = \mathbf{u}^\mathrm{T} \mathbf{Q} \mathbf{u}= d^2$,
# with $\mathbf{u}= \begin{bmatrix} u \\ v\end{bmatrix}$ and $\mathbf{Q} = \begin{bmatrix} a & b/2 \\ b/2 & c \end{bmatrix}$
#
# The eigenvalues of this are related to the ellipse major and minor axes,
# and the angle of the eigenvector with the $x$-axis gives the orientation of the ellipse
#
# $\mathbf{Q} = \mathbf{U} \mathbf{S} \mathbf{U}^\mathrm{T}$ with $\mathbf{S}=\begin{bmatrix} \lambda_1 & 0 \\ 0 & \lambda_2 \end{bmatrix}$
#
# Semi-major and semi-minor axes in the aperture plane are
# $\begin{bmatrix} \sigma_u \\ \sigma_v \end{bmatrix} = d \begin{bmatrix} 1/\sqrt{\lambda_1} \\ 1/\sqrt{\lambda_2} \end{bmatrix}$
#
# Semi-major and semi-minor axes in the image plane are
# $\begin{bmatrix} \sigma_l \\ \sigma_m \end{bmatrix} = \frac{1}{2\pi}\begin{bmatrix} \sigma_u^{-1} \\ \sigma_v^{-1} \end{bmatrix} = \frac{1}{2\pi d} \begin{bmatrix} \sqrt{\lambda_1} \\ \sqrt{\lambda_2} \end{bmatrix}$
#
# ASCII equivalent:
#   a*u^2 + b*u*v + c*v^2 = u^T Q u = d^2
#   with u = [u, v]^T  and  Q = [[a, b/2], [b/2, c]]
#
#   The eigenvalues of Q are related to the ellipse major and minor axes;
#   the eigenvector angle with the x-axis gives the orientation.
#
#   Q = U S U^T   with  S = diag(lambda_1, lambda_2)
#
#   Semi-major and semi-minor axes in the aperture plane:
#     [sigma_u, sigma_v] = d * [1/sqrt(lambda_1), 1/sqrt(lambda_2)]
#
#   Semi-major and semi-minor axes in the image plane:
#     [sigma_l, sigma_m] = (1/2*pi) * [1/sigma_u, 1/sigma_v]
#                        = (1/(2*pi*d)) * [sqrt(lambda_1), sqrt(lambda_2)]


def beam_shape_from_quadratic_form(abc, d_sqr=1.0, wl=400e-9, dist=15.0, pixscale=2.52e3, cov_abc=None):
    a = abc[...,[-3]]
    b = abc[...,[-2]]
    c = abc[...,[-1]]
    nruns_shape = a.shape[:-1]
    qMtrx = NP.concatenate([a, b/2, b/2, c], axis=-1).reshape(nruns_shape+(2,2))
    det_qMtrx = NPLA.det(qMtrx)
    if NP.any(a<0) or NP.any(det_qMtrx < 0):
        raise ValueError('Quadratic form of ellipse found to be negative-definite. Check inputs!')
    U, S, Vh = NPLA.svd(qMtrx)
    # S, U = NPLA.eigh(qMtrx)
    # Vh = NP.swapaxes(U,-2,-1).conj()
    scale_factor = wl * dist * pixscale 
    semimajax = NP.sqrt(S[...,[0]]) * scale_factor / (2*NP.pi*NP.sqrt(d_sqr))
    semiminax = NP.sqrt(S[...,[1]]) * scale_factor / (2*NP.pi*NP.sqrt(d_sqr))
    # pa = (NP.angle(U[...,0][0]+1j*U[...,0][1]) + NP.pi)%NP.pi
    pa = (NP.angle(U[...,0,0]+1j*U[...,1,0]) + NP.pi)%NP.pi
    return (semimajax, semiminax, pa[...,NP.newaxis], U, Vh)

def quadratic_form_from_beam_shape(semimajax, semiminax, pa, wl=400e-9, dist=15.0, pixscale=2.52e3):
    scale_factor = wl * dist * pixscale 
    s1 = (2 * NP.pi * NP.array(semimajax) / scale_factor)**2
    s2 = (2 * NP.pi * NP.array(semiminax) / scale_factor)**2
    S = NP.concatenate([NP.concatenate([s1[...,NP.newaxis], NP.zeros(s1.shape+(1,))], axis=-1), NP.concatenate([NP.zeros(s2.shape+(1,)), s2[...,NP.newaxis]], axis=-1)], axis=-2)
    # S = NP.concatenate([[s1, s2]], axis=-1)
    cmplx_U = NP.exp(1j*pa)
    cmplx_V = cmplx_U * NP.exp(1j*NP.pi/2)
    u1 = NP.concatenate([cmplx_U.real, cmplx_U.imag], axis=-1) 
    u2 = NP.concatenate([cmplx_V.real, cmplx_V.imag], axis=-1) 
    U = NP.concatenate([u1[...,NP.newaxis], u2[...,NP.newaxis]], axis=-1)
    qMtrx = NP.einsum('...ij,...jk,...lk->...il', U, S, U.conj())
    # qMtrx = U @ S @ U.T.conj()
    a = qMtrx[...,0,0]
    b = 2 * qMtrx[...,0,1]
    c = qMtrx[...,1,1]
    return NP.concatenate([a[...,NP.newaxis], b[...,NP.newaxis], c[...,NP.newaxis]], axis=-1)

def covariance_from_quadratic_form(abc: NP.ndarray) -> NP.ndarray:
    a = abc[...,[-3]]
    b = abc[...,[-2]]
    c = abc[...,[-1]]
    nruns_shape = a.shape[:-1]
    qMtrx = NP.concatenate([a, b/2, b/2, c], axis=-1).reshape(nruns_shape+(2,2))
    return NPLA.inv(qMtrx)  

def plot_ellipses(
    beam_params: NDArray[NP.floating],
    ref_params: Optional[NDArray[NP.floating]] = None,
    fig=None,
    ax=None,
    figsize: Tuple[float, float] = (4, 4),
) -> Tuple:
    """
    Plot ellipses from beam shape parameters across multiple frames.

    Parameters
    ----------
    beam_params : (nframes, 3)
        Each row is [semimajax, semiminax, pa] where semimajax and semiminax are half
        axis lengths in microns and pa is in degrees, anti-clockwise
        from x-axis.
    ref_params : (3,) or None
        Reference [semimajax, semiminax, pa] plotted as dashed black ellipse.
    fig, ax : optional
        Existing matplotlib figure and axes.
    figsize : tuple of float, optional
        Figure size in inches (width, height). Default (4, 4).
    Returns
    -------
    fig, ax : matplotlib figure and axes.
    """
    from matplotlib.patches import Ellipse

    beam_params = NP.asarray(beam_params)
    if beam_params.ndim == 1:
        beam_params = beam_params[NP.newaxis, :]

    nframes = beam_params.shape[0]

    if fig is None or ax is None:
        fig, ax = PLT.subplots(1, 1, figsize=figsize)

    # --- Plot per-frame ellipses in gray ---
    for i in range(nframes):
        semimajax, semiminax, pa = beam_params[i]
        ellipse = Ellipse(
            xy=(0, 0),
            width=2 * semimajax,
            height=2 * semiminax,
            angle=pa,
            edgecolor='gray',
            facecolor='none',
            alpha=0.3,
            linewidth=0.5,
        )
        ax.add_patch(ellipse)

    # --- Median ellipse in solid black ---
    med_semimajax, med_semiminax, med_pa = NP.median(beam_params, axis=0)
    ellipse_med = Ellipse(
        xy=(0, 0),
        width=2 * med_semimajax,
        height=2 * med_semiminax,
        angle=med_pa,
        edgecolor='black',
        facecolor='none',
        linewidth=1.5,
        label='Median',
    )
    ax.add_patch(ellipse_med)

    # --- Major axis line for median ellipse ---
    pa_rad = NP.deg2rad(med_pa)
    maj_dx = med_semimajax * NP.cos(pa_rad)
    maj_dy = med_semimajax * NP.sin(pa_rad)
    ax.annotate(
        '',
        xy=(maj_dx, maj_dy), xytext=(0,0),
        arrowprops=dict(arrowstyle='->', color='black', lw=1.5),
    )
    ax.text(
        0.6 * maj_dx, 0.6 * maj_dy,
        rf'$\sigma_\ell = {med_semimajax:.2f}\ \mu$m',
        fontsize=9, color='black',
        ha='center', va='bottom',
        rotation=med_pa,
        rotation_mode='anchor',
    )

    # --- Minor axis line for median ellipse ---
    min_dx = med_semiminax * NP.cos(pa_rad + NP.pi / 2)
    min_dy = med_semiminax * NP.sin(pa_rad + NP.pi / 2)
    ax.annotate(
        '',
        xy=(min_dx, min_dy), xytext=(0,0),
        arrowprops=dict(arrowstyle='->', color='black', lw=1.5),
    )
    ax.text(
        0.6 * min_dx, 0.6 * min_dy,
        rf'$\sigma_m = {med_semiminax:.2f}\ \mu$m',
        fontsize=9, color='black',
        ha='center', va='bottom',
        rotation=med_pa + 90.0,
        rotation_mode='anchor',
    )

    # --- Position angle arc ---
    arc_radius = 0.4 * med_semimajax 
    arc = Arc(
        xy=(0, 0),
        width=2 * arc_radius,
        height=2 * arc_radius,
        angle=0,
        theta1=0,
        theta2=med_pa,
        color='black',
        linewidth=1.0,
        linestyle='-',
    )
    ax.add_patch(arc)
    # Annotate pa at the midpoint of the arc
    pa_mid_rad = NP.deg2rad(med_pa/2)
    ax.annotate(
        rf'$\theta = {med_pa:.1f}^\circ$',
        xy=(arc_radius * NP.cos(pa_mid_rad), arc_radius * NP.sin(pa_mid_rad)),
        xytext=(1.05 * arc_radius * NP.cos(pa_mid_rad), 1.05 * arc_radius * NP.sin(pa_mid_rad)),
        fontsize=9, color='black', va='center', ha='left',
        rotation=med_pa/2, rotation_mode='anchor',
    )
    
    # --- Reference ellipse in dashed black ---
    if ref_params is not None:
        ref_params = NP.asarray(ref_params).ravel()
        ref_semimajax, ref_semiminax, ref_pa = ref_params
        ellipse_ref = Ellipse(
            xy=(0, 0),
            width=2 * ref_semimajax,
            height=2 * ref_semiminax,
            angle=ref_pa,
            edgecolor='black',
            facecolor='none',
            linewidth=3,
            linestyle='--',
            label='Reference',
        )
        ax.add_patch(ellipse_ref)

    # --- Axis limits based on largest ellipse ---
    max_ax = NP.max(beam_params[:, 0]) # largest semi-major axis
    if ref_params is not None:
        max_ax = max(max_ax, ref_params[0])
    margin = 1.2 * max_ax 
    ax.set_xlim(-margin, margin)
    ax.set_ylim(-margin, margin)
    ax.set_aspect('equal')

    ax.set_xlabel(r'$\ell$ [$\mu$m]')
    ax.set_ylabel(r'$m$ [$\mu$m]')
    ax.legend()
    ax.axhline(0, color='gray', linewidth=0.5, linestyle=':')
    ax.axvline(0, color='gray', linewidth=0.5, linestyle=':')

    return fig, ax

# ========================================================================
# Gain generation
# ========================================================================


def generate_complex_gains_cloud_RI(
    nframes: int,
    nholes: int,
    ref_hole: int = 0,
    mean_amp: float = 1.0,
    std_amp: float = 0.1,
    mean_phase: float = 0.0,
) -> NDArray[NP.complexfloating]:
    """
    Generate complex gains for multiple holes and frames as Gaussian clouds in the 
    complex plane, with specified amplitude and phase characteristics.

    The real and imaginary parts are sampled from Gaussian distributions such that
    the complex gains have a mean amplitude and phase:
    
        real_part ~ N(mean_amp * cos(mean_phase), (std_amp/sqrt(2))^2)
        imag_part ~ N(mean_amp * sin(mean_phase), (std_amp/sqrt(2))^2)
        complex_gain = real_part + 1j * imag_part

    The reference hole is forced to have zero phase.

    Parameters
    ----------
    nframes : int
        Number of frames to generate.
    nholes : int
        Number of holes.
    ref_hole : int, optional
        Index of reference hole whose phase is fixed at zero (default=0).
    mean_amp : float, optional
        Mean amplitude of the complex gains (default=1.0).
    std_amp : float, optional
        Standard deviation of the amplitude (default=0.1).
    mean_phase : float, optional
        Mean phase in radians (default=0.0).

    Returns
    -------
    gains : NP.ndarray, shape (nframes, nholes)
        Complex gains for each frame and hole.
    """

    mean_amp = NP.asarray(mean_amp, dtype=float)
    if mean_amp.size == 1:
        mean_amp = NP.full(nholes, float(mean_amp), dtype=float)
    elif mean_amp.size != nholes:
        raise ValueError("mean_amp must be scalar or length nholes")
    
    std_amp = NP.asarray(std_amp, dtype=float)
    if std_amp.size == 1:
        std_amp = NP.full(nholes, float(std_amp), dtype=float)
    elif std_amp.size != nholes:
        raise ValueError("std_amp must be scalar or length nholes")
    std_component = std_amp / NP.sqrt(2)
    std_component[ref_hole] = std_amp[ref_hole] 

    # Mean components
    mu_real = mean_amp * NP.cos(mean_phase)
    mu_imag = mean_amp * NP.sin(mean_phase)

    # Sample Gaussian clouds for all frames and holes
    real_part = NP.random.normal(loc=mu_real, scale=std_component, size=(nframes, nholes))
    imag_part = NP.random.normal(loc=mu_imag, scale=std_component, size=(nframes, nholes))
    imag_part[:,ref_hole] = 0.0

    gains = real_part + 1j * imag_part

    return gains

def generate_complex_gains_cloud_ricianAmps_vonmisesPhases(
    nframes: int,
    nholes: int,
    ref_hole: int = 0,
    mean_amp: float | NDArray[NP.floating] = 1.0,
    std_amp: float | NDArray[NP.floating] = 0.1,
    mean_phase: float | NDArray[NP.floating] = 0.0,
) -> NDArray[NP.complexfloating]:
    """
    Generate complex gains using a Rician amplitude distribution and
    a Von Mises phase distribution.

    Parameters
    ----------
    nframes : int
        Number of frames.
    nholes : int
        Number of holes.
    ref_hole : int, optional
        Reference hole with fixed zero phase.
    mean_amp : float or (nholes,)
        Mean gain amplitude (Rician noncentrality).
    std_amp : float or (nholes,)
        Cartesian noise standard deviation.
    mean_phase : float or (nholes,)
        Mean phase (radians).

    Returns
    -------
    gains : NDArray[NP.complexfloating], shape (nframes, nholes)
        Complex gain realizations.
    """

    # ---- Broadcast inputs ----
    mean_amp = NP.asarray(mean_amp, dtype=float)
    std_amp = NP.asarray(std_amp, dtype=float)
    mean_phase = NP.asarray(mean_phase, dtype=float)

    if mean_amp.size == 1:
        mean_amp = NP.full(nholes, mean_amp)
    if std_amp.size == 1:
        std_amp = NP.full(nholes, std_amp)
    if mean_phase.size == 1:
        mean_phase = NP.full(nholes, mean_phase)

    # ---- Rician amplitude sampling ----
    # A = sqrt((nu + X)^2 + Y^2), X,Y ~ N(0, sigma^2)
    x = NP.random.normal(scale=std_amp, size=(nframes, nholes))
    y = NP.random.normal(scale=std_amp, size=(nframes, nholes))
    amp = NP.sqrt((mean_amp + x)**2 + y**2)

    # ---- Von Mises phase sampling ----
    # kappa matched to high-SNR Gaussian phase variance
    kappa = NP.where(mean_amp > 0, 2.0 * mean_amp**2 / std_amp**2, 0.0)

    phase = NP.empty((nframes, nholes), dtype=float)
    for h in range(nholes):
        phase[:, h] = NP.random.vonmises(mean_phase[h], kappa[h], size=nframes)

    # ---- Enforce reference hole phase ----
    phase[:, ref_hole] = 0.0

    gains = amp * NP.exp(1j * phase)
    return gains

# ========================================================================
# Gain plotting
# ========================================================================


def plot_complex_gains_cloud(
    gains: NDArray[NP.complexfloating],
    ref_hole: int = 0,
    hole_labels: Optional[list[str]] = None,
    ref_marker: str = '.',
    other_marker: str = 'o',
    figsize: Tuple[int, int] = (4, 4),
    fig: Optional[PLT.Figure] = None,
    axs: Optional[PLT.Axes] = None, 
    plot_legend: bool = True
) -> Tuple[PLT.Figure, PLT.Axes]:
    """
    Plot complex gain clouds for multiple holes and frames in the complex plane.

    Each hole is plotted in a different color. The reference hole is highlighted
    with a specified marker.

    Parameters
    ----------
    gains : NDArray[NP.complexfloating], shape (nframes, nholes)
        Complex gains for each frame and hole.
    ref_hole : int, optional
        Index of the reference hole (default=0). This hole is highlighted.
    hole_labels : list of str, optional
        Optional labels for each hole. Length must match nholes.
    ref_marker : str, optional
        Marker style for reference hole (default='.').
    other_marker : str, optional
        Marker style for other holes (default='o', unfilled).
    figsize : tuple[int, int], optional
        Figure size (default=(8, 6)).
    fig : PLT.Figure, optional
        Existing figure to plot on. If None, a new figure is created.
    axs : PLT.Axes, optional
        Existing axes to plot on. If None, new axes are created.
    plot_legend : bool, optional
        Whether to display the legend (default=True).

    Returns
    -------
    fig : PLT.Figure
        The figure object containing the plot.
    axs : PLT.Axes
        The axes object containing the scatter plot.
    """
    nframes, nholes = gains.shape

    if hole_labels is None:
        hole_labels = [f"H{i}" for i in range(nholes)]
    

    if fig is None or axs is None:
        fig, axs = PLT.subplots(figsize=figsize)

    cmap = PLT.get_cmap("tab10")

    # Set of markers that are considered unfilled
    unfilled_markers = {'x', '+', '|', '_', ',', '.',  '1', '2', '3', '4'}

    for i in range(nholes):
        marker_style = ref_marker if i == ref_hole else other_marker
        is_filled = marker_style not in unfilled_markers

        scatter_kwargs = dict(
            x=gains[:, i].real,
            y=gains[:, i].imag,
            color=cmap(i % 10),
            alpha=0.6,
            label=hole_labels[i],
            s=30,
            marker=marker_style
        )

        if i == ref_hole:
            if is_filled:
                scatter_kwargs['facecolors'] = cmap(i % 10)
            scatter_kwargs['edgecolor'] = 'k'
        else:
            if is_filled:
                scatter_kwargs['facecolors'] = 'none'

        axs.scatter(**scatter_kwargs)

    axs.axhline(0, color='gray', linestyle='--', linewidth=0.8)
    axs.axvline(0, color='gray', linestyle='--', linewidth=0.8)
    axs.set_xlabel("Real")
    axs.set_ylabel("Imaginary")
    axs.set_title("Complex Gain Clouds")
    axs.set_aspect('equal', 'box')
    axs.grid(True)
    if plot_legend:
        axs.legend()

    return fig, axs

# ========================================================================
# Gain corruption and calibration
# ========================================================================


def apply_gains(
    visibilities: NDArray[NP.complex128],
    gains: NDArray[NP.complex128],
    pairs: List[Tuple[int, int]],
    inverse: bool = False,
) -> NDArray[NP.complex128]:
    """
    Apply or remove per-hole complex gains to visibilities.

    Parameters
    ----------
    visibilities : ndarray of complex, shape (..., npairs)
        The visibilities to which gains will be applied.
        The last dimension indexes baselines in the same order as ``pairs``.
    gains : ndarray of complex, shape (..., nholes)
        Complex gains for each hole. The last dimension corresponds to hole IDs.
    pairs : list of (int, int)
        List of baseline pairs (h1, h2), one for each visibility.
        Must have length equal to ``visibilities.shape[-1]``.
    inverse : bool, optional
        If False (default), apply gains:
            V_corr = g[h1] * V * conj(g[h2])
        If True, remove gains:
            V_raw = V / (g[h1] * conj(g[h2]))

    Returns
    -------
    ndarray
        Visibilities after applying (or removing) gains, same shape as input.
    """
    pairs_arr = NP.asarray(pairs, dtype=NP.int64)
    h1 = pairs_arr[:, 0]
    h2 = pairs_arr[:, 1]

    g1 = gains[..., h1]          # (..., npairs)
    g2c = gains[..., h2].conj()   # (..., npairs)

    if inverse:
        return visibilities / (g1 * g2c)
    else:
        return g1 * visibilities * g2c

# ========================================================================
# Gaussian coherence and visibility functions
# ========================================================================


def gaussian_coherence(locs: NP.ndarray, abc: NP.ndarray) -> NP.ndarray:
    jMtrx = jacobian_of_pairs(locs)
    log_Amp = NP.einsum('ij,...j->...i', jMtrx, abc)
    return NP.exp(log_Amp)

def gaussian_visibility_with_gains_AP(locs: NP.ndarray, abc_gamp_gphs: NP.ndarray) -> NP.ndarray:
    abc_gamp_gphs_ndim = abc_gamp_gphs.ndim
    if abc_gamp_gphs_ndim == 1:
        abc_gamp_gphs = abc_gamp_gphs.reshape(1,-1)
    elif abc_gamp_gphs_ndim != 2:
        raise ValueError('Input abc_gamp_gphs contains invalid shape')
    abc = abc_gamp_gphs[:,:3]

    model_coherence = gaussian_coherence(locs, abc)

    ngains_real_imag = abc_gamp_gphs.shape[1] - 3
    if ngains_real_imag % 2 != 0:
        raise ValueError('Invalid number of real and imaginary gains')
    nelements = ngains_real_imag // 2
    gamp = abc_gamp_gphs[:,3:3+nelements]
    gphs = abc_gamp_gphs[:,3+nelements:]
    gains = gamp * NP.exp(1j*gphs)

    iu = NP.triu_indices(nelements, k=0) # Include auto-correlations
    pairs = NP.column_stack(iu)  # shape (npairs, 2)
    all_vis_with_gains = apply_gains(model_coherence, gains, pairs, inverse=False)

    # Check for redundancy and sum visibilities accordingly
    redundant_groups, unique_ind = find_redundant_locs_kdtree(locs)
    summed_vis_with_gains = NP.empty(unique_ind.size, dtype=all_vis_with_gains.dtype)

    for j, idxs in enumerate(redundant_groups):
        summed_vis_with_gains[j] = NP.sum(all_vis_with_gains[idxs])    
    if abc_gamp_gphs_ndim == 1:
        summed_vis_with_gains = summed_vis_with_gains.squeeze(0)

    return summed_vis_with_gains

def gaussian_visibility_RI_with_gains_AP(locs: NP.ndarray, abc_gamp_gphs: NP.ndarray) -> NP.ndarray:
    vis_with_gains = gaussian_visibility_with_gains_AP(locs, abc_gamp_gphs)
    vis_realimag_with_gains = NP.concatenate([vis_with_gains.real, vis_with_gains.imag], axis=-1)
    return vis_realimag_with_gains

def gaussian_visibility_AP_with_gains_AP(locs: NP.ndarray, abc_gamp_gphs: NP.ndarray) -> NP.ndarray:
    vis_with_gains = gaussian_visibility_with_gains_AP(locs, abc_gamp_gphs)
    vis_AmpPhs_with_gains = NP.concatenate([NP.abs(vis_with_gains), NP.angle(vis_with_gains)], axis=-1)
    return vis_AmpPhs_with_gains

def gaussian_visibility_with_gains_RI(locs: NP.ndarray, abc_greal_gimag: NP.ndarray) -> NP.ndarray:
    abc_greal_gimag_ndim = abc_greal_gimag.ndim
    if abc_greal_gimag_ndim == 1:
        abc_greal_gimag = abc_greal_gimag.reshape(1,-1)
    elif abc_greal_gimag_ndim != 2:
        raise ValueError('Input abc_greal_gimag contains invalid shape')
    abc = abc_greal_gimag[:,:3]

    model_coherence = gaussian_coherence(locs, abc)

    ngains_real_imag = abc_greal_gimag.shape[1] - 3
    if ngains_real_imag % 2 != 0:
        raise ValueError('Invalid number of real and imaginary gains')
    nelements = ngains_real_imag // 2
    greal = abc_greal_gimag[:,3:3+nelements]
    gimag = abc_greal_gimag[:,3+nelements:]
    gains = greal + 1j * gimag 

    iu = NP.triu_indices(nelements, k=0) # Include auto-correlations
    pairs = NP.column_stack(iu)  # shape (npairs, 2)
    all_vis_with_gains = apply_gains(model_coherence, gains, pairs, inverse=False)

    # g1g2_mat = gains[:,NP.newaxis,:] * gains[:,:,NP.newaxis].conj()
    # g1g2c = g1g2_mat[:,iu[0],iu[1]]
    # all_vis_with_gains = model_coherence * g1g2c

    # Check for redundancy and sum visibilities accordingly
    redundant_groups, unique_ind = find_redundant_locs_kdtree(locs)

    summed_vis_with_gains = NP.empty((gains.shape[-2],unique_ind.size), dtype=all_vis_with_gains.dtype)

    for j, idxs in enumerate(redundant_groups):
        summed_vis_with_gains[:,j] = NP.sum(all_vis_with_gains[:,idxs], axis=-1)    
    if abc_greal_gimag_ndim == 1:
        summed_vis_with_gains = summed_vis_with_gains.squeeze(0)
        # vis_realimag_with_gains = vis_realimag_with_gains.squeeze(0)

    return summed_vis_with_gains

def gaussian_visibility_RI_with_gains_RI(locs: NP.ndarray, abc_greal_gimag: NP.ndarray) -> NP.ndarray:
    vis_with_gains = gaussian_visibility_with_gains_RI(locs, abc_greal_gimag)
    vis_realimag_with_gains = NP.concatenate([vis_with_gains.real, vis_with_gains.imag], axis=-1)
    # ind_autocorr_imag = vis_realimag_with_gains.shape[-1]//2 
    # vis_realimag_with_gains = NP.delete(vis_realimag_with_gains, ind_autocorr_imag, axis=-1)
    return vis_realimag_with_gains

def gaussian_visibility_AP_with_gains_RI(locs: NP.ndarray, abc_greal_gimag: NP.ndarray) -> NP.ndarray:
    vis_with_gains = gaussian_visibility_with_gains_RI(locs, abc_greal_gimag)
    vis_AmpPhs_with_gains = NP.concatenate([NP.abs(vis_with_gains), NP.angle(vis_with_gains)], axis=-1)
    # ind_autocorr_imag = vis_realimag_with_gains.shape[-1]//2 
    # vis_realimag_with_gains = NP.delete(vis_realimag_with_gains, ind_autocorr_imag, axis=-1)
    return vis_AmpPhs_with_gains

# ========================================================================
# Visibility diagnostics
# ========================================================================


def plot_visibility_diagnostics(
    hole_params: Dict,
    *,
    data: Optional[NDArray[NP.complex128]] = None,
    model_params: Optional[NDArray[NP.floating]] = None,
    model_type: str = 'abc',
    residuals: Optional[NDArray[NP.floating]] = None,
    fig=None,
    axs=None,
    redundancy_tol: float = 1e-3,
):
    """
    Produce a diagnostic plot of optical interferometric visibilities.

    If residuals are provided, a 3x2 panel is used:
        - Row 1: amplitude, phase
        - Row 2: real, imaginary
        - Row 3: real residuals, imaginary residuals
    Otherwise a 2x2 panel is used (rows 1 and 2 only).

    Parameters
    ----------
    hole_params : dict
        Dictionary containing:
            - 'hole_locs': ndarray, shape (nholes, 2)
            - 'gains': ndarray, shape (nholes,), optional
    data : ndarray of complex, shape (n_unique,), optional
        Measured visibilities at unique uv locations.
    model_params : (3,) or None, optional
        If model_type='abc': [a, b, c].
        If model_type='beam': [semimajax, semininax, pa].
    model_type : str, optional
        Either 'abc' (default) or 'beam'.
    residuals : (2*n_unique,) or None, optional
        Stacked real/imag residuals from compute_fit_statistics().
        If provided, adds a third row of panels.
    fig, axs : optional
        Existing matplotlib figure and axes for overplotting.

    Returns
    -------
    fig : matplotlib.figure.Figure
    axs : ndarray of matplotlib.axes.Axes, shape (3, 2) or (2, 2)
    """

    hole_locs = NP.asarray(hole_params["hole_locs"])
    nholes = hole_locs.shape[0]

    gains = hole_params.get("gains", NP.ones(nholes, dtype=NP.complex128))
    use_gains = "gains" in hole_params

    # ------------------------------------------------------------
    # Hole pairs and pair locations
    # ------------------------------------------------------------
    pair_locs, pairs = hole_separations(hole_locs, auto=True)
    npairs = pair_locs.shape[0]
    uv_dist_all = NP.linalg.norm(pair_locs, axis=1)

    # ------------------------------------------------------------
    # Setup figure
    # ------------------------------------------------------------
    nrows = 3 if residuals is not None else 2
    if fig is None or axs is None:
        fig, axs = PLT.subplots(nrows, 2, figsize=(6, 6.75), sharex=True)
    axs = NP.asarray(axs)

    # ------------------------------------------------------------
    # Colour per hole pair
    # ------------------------------------------------------------
    cmap = PLT.get_cmap("tab20")
    pair_colors = [cmap(i % cmap.N) for i in range(npairs)]

    # ------------------------------------------------------------
    # Convert model_params to abc if needed
    # ------------------------------------------------------------
    if model_params is not None:
        model_params = NP.asarray(model_params).reshape(-1, 3)
        if model_type == 'beam':
            semimaj = model_params[:, 0].reshape(-1, 1)
            semimin = model_params[:, 1].reshape(-1, 1)
            pa      = model_params[:, 2].reshape(-1, 1)
            abc = quadratic_form_from_beam_shape(semimaj, semimin, pa)
        else:
            abc = model_params

    # ------------------------------------------------------------
    # Redundant groups (needed for unique uv distances)
    # ------------------------------------------------------------
    groups, unique_idx = find_redundant_locs_kdtree(pair_locs, redundancy_tol=redundancy_tol)
    uv_dist_unique = uv_dist_all[unique_idx]

    # ------------------------------------------------------------
    # Uncorrupted Gaussian model (all pairs)
    # ------------------------------------------------------------
    if model_params is not None:
        # vis_uncorr = gaussian_coherence(pair_locs, model_params)
        vis_uncorr = gaussian_coherence(pair_locs, abc)
        vis_uncorr = NP.squeeze(vis_uncorr, axis=-2)
        axs[0, 0].scatter(uv_dist_all, NP.abs(vis_uncorr),   edgecolors=pair_colors, marker="o", facecolors='none')
        axs[0, 1].scatter(uv_dist_all, NP.angle(vis_uncorr), edgecolors=pair_colors, marker="o", facecolors='none')
        axs[1, 0].scatter(uv_dist_all, vis_uncorr.real,       edgecolors=pair_colors, marker="o", facecolors='none')
        axs[1, 1].scatter(uv_dist_all, vis_uncorr.imag,       edgecolors=pair_colors, marker="o", facecolors='none')

    # ------------------------------------------------------------
    # Corrupted model with gains + redundancy
    # ------------------------------------------------------------
    if model_params is not None and use_gains:
        vis_corr = apply_gains(vis_uncorr, gains, pairs)
        vis_corr_sum = NP.array([NP.sum(vis_corr[g]) for g in groups])
        colors_unique = [pair_colors[unique_idx[i]] for i in range(len(unique_idx))]
        axs[0, 0].scatter(uv_dist_unique, NP.abs(vis_corr_sum),   c=colors_unique, marker="x")
        axs[0, 1].scatter(uv_dist_unique, NP.angle(vis_corr_sum), c=colors_unique, marker="x")
        axs[1, 0].scatter(uv_dist_unique, vis_corr_sum.real,       c=colors_unique, marker="x")
        axs[1, 1].scatter(uv_dist_unique, vis_corr_sum.imag,       c=colors_unique, marker="x")

    # ------------------------------------------------------------
    # Data visibilities
    # ------------------------------------------------------------
    if data is not None:
        colors_unique = [pair_colors[unique_idx[i]] for i in range(len(unique_idx))]
        axs[0, 0].scatter(uv_dist_unique, NP.abs(data),   c=colors_unique, marker="+")
        axs[0, 1].scatter(uv_dist_unique, NP.angle(data), c=colors_unique, marker="+")
        axs[1, 0].scatter(uv_dist_unique, data.real,       c=colors_unique, marker="+")
        axs[1, 1].scatter(uv_dist_unique, data.imag,       c=colors_unique, marker="+")

    # ------------------------------------------------------------
    # Residuals
    # ------------------------------------------------------------
    if residuals is not None:
        n_unique = len(unique_idx)
        resid_real = residuals[:n_unique]
        resid_imag = residuals[n_unique:]
        colors_unique = [pair_colors[unique_idx[i]] for i in range(len(unique_idx))]
        axs[2, 0].scatter(uv_dist_unique, resid_real, edgecolors=colors_unique, facecolors='none', marker='^')
        axs[2, 1].scatter(uv_dist_unique, resid_imag, edgecolors=colors_unique, facecolors='none', marker='^')
        axs[2, 0].axhline(0, color='gray', linewidth=0.5, linestyle='--')
        axs[2, 1].axhline(0, color='gray', linewidth=0.5, linestyle='--')

    # ------------------------------------------------------------
    # Labels
    # ------------------------------------------------------------
    axs[0, 0].set_ylabel("Amplitude")
    axs[0, 1].set_ylabel("Phase [rad]")
    axs[1, 0].set_ylabel("Real")
    axs[1, 1].set_ylabel("Imag")

    axs[0, 1].yaxis.set_label_position("right")
    axs[0, 1].yaxis.tick_right()
    axs[1, 1].yaxis.set_label_position("right")
    axs[1, 1].yaxis.tick_right()

    if residuals is not None:
        axs[2, 0].set_ylabel("Residual Real")
        axs[2, 1].set_ylabel("Residual Imag")
        axs[2, 1].yaxis.set_label_position("right")
        axs[2, 1].yaxis.tick_right()
        axs[2, 0].set_xlabel(r"$uv$-distance")
        axs[2, 1].set_xlabel(r"$uv$-distance")
    else:
        axs[1, 0].set_xlabel(r"$uv$-distance")
        axs[1, 1].set_xlabel(r"$uv$-distance")

    axs[0, 0].set_title("Amplitude")
    axs[0, 1].set_title("Phase")
    axs[1, 0].set_title("Real")
    axs[1, 1].set_title("Imaginary")

    return fig, axs

def plot_visibility_diagnostics_with_slider(
    hole_params: Dict,
    *,
    data: Optional[NDArray[NP.complex128]] = None,
    model_params: Optional[NDArray[NP.floating]] = None,
    model_type: str = 'abc',
    residuals: Optional[NDArray[NP.floating]] = None,
    frame_axis: int = 0,
):
    """
    Wrapper around plot_visibility_diagnostics that adds a frame slider.

    Parameters
    ----------
    residuals : ndarray, shape (nframes, 2*n_unique) or (2*n_unique,), optional
        Stacked real/imag residuals from compute_fit_statistics().
        If 2D, the current frame is sliced on each slider update.
    ... (other parameters unchanged)
    """

    def n_frames_of(arr, ndim_single):
        if arr is None:
            return 1
        arr = NP.asarray(arr)
        return arr.shape[0] if arr.ndim > ndim_single else 1

    nframes = max(
        n_frames_of(data, 1),
        n_frames_of(model_params, 1),
        n_frames_of(residuals, 1),
        n_frames_of(hole_params.get("gains"), 1),
    )

    def slice_frame(arr, f, ndim_single):
        if arr is None:
            return None
        arr = NP.asarray(arr)
        if arr.ndim > ndim_single:
            return arr[f]
        return arr

    nrows = 3 if residuals is not None else 2
    fig, axs = PLT.subplots(nrows, 2, figsize=(6, 6.75), sharex=True)
    PLT.subplots_adjust(bottom=0.15)

    # --- Precompute global y-limits across all frames ---
    if data is not None and NP.asarray(data).ndim > 1:
        data_arr = NP.asarray(data)
        ylims = {
            "amp":  (NP.nanmin(NP.abs(data_arr)),   NP.nanmax(NP.abs(data_arr))),
            "phs":  (NP.nanmin(NP.angle(data_arr)), NP.nanmax(NP.angle(data_arr))),
            "real": (NP.nanmin(data_arr.real),       NP.nanmax(data_arr.real)),
            "imag": (NP.nanmin(data_arr.imag),       NP.nanmax(data_arr.imag)),
        }
        if residuals is not None:
            resid_arr = NP.asarray(residuals)
            n_unique = resid_arr.shape[-1] // 2
            ylims["resid_real"] = (NP.nanmin(resid_arr[..., :n_unique]), NP.nanmax(resid_arr[..., :n_unique]))
            ylims["resid_imag"] = (NP.nanmin(resid_arr[..., n_unique:]), NP.nanmax(resid_arr[..., n_unique:]))
    else:
        ylims = None

    def draw_frame(f):
        for ax in NP.asarray(axs).ravel():
            ax.cla()

        gains_f = slice_frame(hole_params.get("gains"), f, 1)
        hole_params_f = {**hole_params}
        if gains_f is not None:
            hole_params_f["gains"] = gains_f

        plot_visibility_diagnostics(
            hole_params_f,
            data=slice_frame(data, f, 1),
            model_params=slice_frame(model_params, f, 1),
            model_type=model_type,
            residuals=slice_frame(residuals, f, 1),
            fig=fig,
            axs=axs,
        )

        if ylims is not None:
            axs_arr = NP.asarray(axs)
            axs_arr[0, 0].set_ylim(ylims["amp"])
            axs_arr[0, 1].set_ylim(ylims["phs"])
            axs_arr[1, 0].set_ylim(ylims["real"])
            axs_arr[1, 1].set_ylim(ylims["imag"])
            if residuals is not None:
                axs_arr[2, 0].set_ylim(ylims["resid_real"])
                axs_arr[2, 1].set_ylim(ylims["resid_imag"])

        fig.suptitle(f"Frame {f}")
        fig.canvas.draw_idle()

    draw_frame(0)

    if nframes > 1:
        ax_slider = PLT.axes([0.2, 0.04, 0.6, 0.03])
        slider = Slider(ax_slider, "Frame", 0, nframes - 1, valinit=0, valstep=1)
        slider.on_changed(lambda val: draw_frame(int(val)))
    else:
        slider = None

    return fig, axs, slider

# ========================================================================
# Fitting utilities (curvefit)
# ========================================================================


def pack_params(
    nholes: int,
    ref_hole: int = 0,
    abc: Optional[NDArray[NP.floating]] = None,
    gains: Optional[NDArray[NP.complex128]] = None,
) -> NDArray[NP.floating]:
    """
    Pack abc parameters and complex gains into a flat parameter vector.

    Layout: [a, b, c, g_ref_real, g0_real, g0_imag, g1_real, g1_imag, ...]
    where the reference hole contributes only its real part (imag fixed at 0).

    Parameters
    ----------
    nholes : int
        Number of holes.
    ref_hole : int
        Index of reference hole whose imaginary gain is fixed at zero.
    abc : (3,) or None
        Gaussian parameters [a, b, c]. If None, defaults to ones.
    gains : (nholes,) complex or None
        Complex gains in hole order 0...nholes-1. If None, defaults to
        unity gains (1+0j).

    Returns
    -------
    params : (nparams,)
        Flat parameter vector.
    """
    nparams = 3 + 1 + 2 * (nholes - 1)
    params = NP.zeros(nparams)

    if abc is None:
        params[:3] = 1.0
    else:
        params[:3] = NP.asarray(abc)

    if gains is None:
        params[3] = 1.0       # g_ref_real
        params[4::2] = 1.0    # all other g_real
        params[5::2] = 0.0    # all other g_imag
    else:
        gains = NP.asarray(gains)
        params[3] = gains[ref_hole].real
        other_holes = [h for h in range(nholes) if h != ref_hole]
        for k, h in enumerate(other_holes):
            params[4 + 2*k]     = gains[h].real
            params[4 + 2*k + 1] = gains[h].imag

    return params

def unpack_params(
    params: NDArray[NP.floating],
    nholes: int,
    ref_hole: int = 0,
) -> Tuple[NDArray[NP.floating], NDArray[NP.complex128]]:
    """
    Unpack a flat parameter vector into abc and complex gains.

    Parameters
    ----------
    params : (nparams,)
        Flat parameter vector in the layout produced by pack_params.
    nholes : int
        Number of holes.
    ref_hole : int
        Index of reference hole whose imaginary gain is fixed at zero.

    Returns
    -------
    abc : (3,)
        Gaussian parameters [a, b, c].
    gains : (nholes,)
        Complex gains in hole order 0...nholes-1.
    """
    abc = params[:3]

    other_holes = [h for h in range(nholes) if h != ref_hole]
    gains = NP.empty(nholes, dtype=NP.complex128)
    gains[ref_hole] = params[3] + 0j
    for k, h in enumerate(other_holes):
        gains[h] = params[4 + 2*k] + 1j * params[4 + 2*k + 1]

    return abc, gains

def predict_vis(
    locs: NDArray[NP.floating],
    abc: NDArray[NP.floating],
    gains: NDArray[NP.complex128],
    src_model_func: Callable[[NDArray[NP.floating], NDArray[NP.floating]], NDArray[NP.complex128]] = gaussian_coherence,
    redundancy_tol: float = 1e-3,
) -> NDArray[NP.complex128]:
    """
    Predict complex visibilities at unique baseline locations given
    source model parameters and per-hole complex gains.

    Parameters
    ----------
    locs : (n_unique, 2)
        Unique baseline locations.
    abc : (3,)
        Gaussian parameters [a, b, c].
    gains : (nholes,) complex
        Complex gains in hole order 0...nholes-1.
    src_model_func : callable, optional
        Function with signature src_model_func(locs, abc) -> (npairs,) complex
        returning the ungained visibilities. Defaults to gaussian_coherence.

    Returns
    -------
    model_vis : (n_unique,) complex
        Predicted complex visibilities at unique baselines.
    """
    nholes = gains.shape[0]

    redundant_groups, unique_ind = find_redundant_locs_kdtree(locs, redundancy_tol=redundancy_tol)
    iu = NP.triu_indices(nholes, k=0)
    pairs = NP.column_stack(iu)

    coherence = src_model_func(locs, abc)
    all_vis = apply_gains(coherence, gains, pairs, inverse=False)
    # model_vis = NP.array([NP.sum(all_vis[idxs]) for idxs in redundant_groups])
    model_vis = NP.stack([all_vis[..., idxs].sum(axis=-1) for idxs in redundant_groups], axis=-1)

    return model_vis

def predict_vis_fast(locs, abc, gains, src_model_func):
    coherence = src_model_func(locs, abc)
    all_vis = apply_gains(coherence, gains, pairs, inverse=False) # redundant_groups, iu and pairs precomputed outside
    return NP.array([NP.sum(all_vis[idxs]) for idxs in redundant_groups]) # redundant_groups, iu and pairs precomputed outside

def fit_visibilities_curvefit(
    locs: NDArray[NP.floating],
    obs_vis: NDArray[NP.complex128],
    nholes: int,
    ref_hole: int = 0,
    p0: Optional[NDArray[NP.floating]] = None,
    cov_data: Optional[NDArray[NP.floating]] = None,
    src_model_func: Callable[[NDArray[NP.floating], NDArray[NP.floating]], NDArray[NP.complex128]] = gaussian_coherence,
    redundancy_tol: float = 1e-3,
) -> Tuple[NDArray[NP.floating], NDArray[NP.floating]]:
    """
    Fit Gaussian source parameters (a, b, c) and per-hole complex gains
    to observed visibilities using scipy curve_fit.

    The reference hole's imaginary gain is fixed at zero.
    Free parameters: a, b, c, g_ref_real, g0_real, g0_imag, g1_real, g1_imag, ...

    Parameters
    ----------
    locs : (n_unique, 2)
        Unique baseline locations.
    obs_vis : (n_unique,)
        Observed complex visibilities at unique baselines.
    nholes : int
        Number of holes.
    ref_hole : int
        Index of reference hole whose imaginary gain is fixed at zero.
    p0 : (nparams,) or None
        Initial parameter vector. If None, defaults to ones for abc
        and (1, 0) per hole (unity gains).
    cov_data : (2*n_unique, 2*n_unique) or None
        Full covariance matrix for stacked real/imag data. If None,
        no weighting is applied.
    src_model_func : callable, optional
        Function with signature src_model_func(locs, abc) -> (npairs,) complex
        returning the uncorrupted individual visibilities. Defaults to gaussian_coherence.

    Returns
    -------
    abc : (3,)
        Fitted Gaussian parameters [a, b, c].
    gains : (nholes,)
        Fitted complex gains in hole order 0...nholes-1.
    popt : (nparams,)
        Full optimised parameter vector in flat layout:
        [a, b, c, g_ref_real, g0_real, g0_imag, g1_real, g1_imag, ...]
        Can be unpacked into abc_err and gains_err via unpack_perr().
    pcov : (nparams, nparams)
        Full parameter covariance matrix from curve_fit. Diagonal entries
        give parameter variances; off-diagonal entries give covariances.
        1-sigma uncertainties can be recovered as NP.sqrt(NP.diag(pcov)).
        The full matrix can be used for correlated sampling or error
        propagation on derived quantities.
    """

    nparams = 3 + 1 + 2 * (nholes - 1)

    if p0 is None:
        p0 = pack_params(nholes, ref_hole)

    # --- Precompute redundant groups once ---
    redundant_groups, unique_ind = find_redundant_locs_kdtree(locs, redundancy_tol=redundancy_tol)
    iu = NP.triu_indices(nholes, k=0)
    pairs = NP.column_stack(iu)

    # --- Precompute whitening matrix if covariance provided ---
    obs_stacked = NP.concatenate([obs_vis.real, obs_vis.imag])
    n2 = obs_stacked.size
    if cov_data is not None:
        cov = NP.asarray(cov_data, dtype=float)
        if cov.shape != (n2, n2):
            raise ValueError(f"cov_data must have shape {(n2, n2)}, got {cov.shape}")
        sqrt_inv_cov = MO.sqrt_matrix_factorization(NPLA.inv(cov))
        obs_fit = sqrt_inv_cov @ obs_stacked
    else:
        sqrt_inv_cov = None
        obs_fit = obs_stacked

    # --- Model function ---
    def model_func(x_dummy, *params):
        params = NP.array(params)
        abc, gains = unpack_params(params, nholes, ref_hole)

        coherence = src_model_func(locs, abc)  # src_model_func from closure
        all_vis = apply_gains(coherence, gains, pairs, inverse=False) # pairs used from precomputation from parent scope
        summed = NP.array([NP.sum(all_vis[idxs]) for idxs in redundant_groups]) # redundant_groups used from precomputation from parent scope
        model_stacked = NP.concatenate([summed.real, summed.imag])

        if sqrt_inv_cov is not None:
            return sqrt_inv_cov @ model_stacked
        else:
            return model_stacked

    # lower_bounds = NP.full(nparams, -NP.inf)
    # upper_bounds = NP.full(nparams, NP.inf)
    # lower_bounds[3] = 0.0
    p0[3] = NP.abs(p0[3])

    x_dummy = NP.zeros(obs_fit.size)
    popt, pcov = curve_fit(model_func, x_dummy, obs_fit, p0=p0,
                           method='trf', x_scale='jac', max_nfev=10000)

    popt[3:] *= NP.sign(popt[3])

    return popt, pcov

def compute_fit_statistics(
    obs_vis: NDArray[NP.complex128],
    popt: NDArray[NP.floating],
    nholes: int,
    locs: NDArray[NP.floating],
    ref_hole: int = 0,
    cov_data: Optional[NDArray[NP.floating]] = None,
    src_model_func: Callable[[NDArray[NP.floating], NDArray[NP.floating]], NDArray[NP.complex128]] = gaussian_coherence,
) -> Dict:
    """
    Compute goodness-of-fit statistics from a curve_fit result,
    analogous to those returned by lmfit.

    Parameters
    ----------
    obs_vis : (n_unique,) complex
        Observed complex visibilities.
    popt : (nparams,)
        Optimised parameter vector from fit_visibilities_curvefit.
    nholes : int
        Number of holes.
    locs : (n_unique, 2)
        Unique baseline locations.
    ref_hole : int
        Index of reference hole whose imaginary gain was fixed at zero.
    cov_data : (2*n_unique, 2*n_unique) or None
        Full covariance matrix for stacked real/imag data. If None,
        unweighted residuals are used.
    src_model_func : callable, optional
        Function with signature src_model_func(locs, abc) -> (npairs,) complex.
        Defaults to gaussian_coherence.

    Returns
    -------
    stats : dict with keys:
        ndata    : int   — number of data points (2 * n_unique for real/imag)
        nvarys   : int   — number of free parameters
        nfree    : int   — degrees of freedom (ndata - nvarys)
        chisqr   : float — sum of squared (weighted) residuals
        redchi   : float — reduced chi-square (chisqr / nfree)
        aic      : float — Akaike information criterion
        bic      : float — Bayesian information criterion
        residuals: (2*n_unique,) — stacked real/imag residuals
    """
    abc, gains = unpack_params(popt, nholes, ref_hole)

    # --- Predict model visibilities using provided function ---
    model_vis = predict_vis(locs, abc, gains, src_model_func)
    model_stacked = NP.concatenate([model_vis.real, model_vis.imag])

    # --- Stack observed visibilities ---
    obs_stacked = NP.concatenate([obs_vis.real, obs_vis.imag])

    # --- Residuals ---
    residuals = obs_stacked - model_stacked

    # --- Degrees of freedom ---
    ndata  = obs_stacked.size
    nvarys = popt.size
    nfree  = ndata - nvarys

     # --- Chi-square ---
    if cov_data is not None:
        cov = NP.asarray(cov_data, dtype=float)
        sqrt_inv_cov = MO.sqrt_matrix_factorization(NPLA.inv(cov))
        chisqr = NP.sum((sqrt_inv_cov @ residuals)**2)
    else:
        chisqr = NP.sum(residuals**2)

    redchisqr = chisqr / nfree

    # --- Information criteria ---
    log_term = ndata * NP.log(chisqr / ndata)
    aic = 2 * nvarys + log_term
    bic = nvarys * NP.log(ndata) + log_term

    return dict(
        ndata=ndata,
        nvarys=nvarys,
        nfree=nfree,
        chisqr=chisqr,
        redchisqr=redchisqr,
        aic=aic,
        bic=bic,
        residuals=residuals,
    )

# ========================================================================
# Fitting utilities (lmfit)
# ========================================================================


def fit_visibilities_lmfit(
    locs: NDArray[NP.floating],
    obs_vis: NDArray[NP.complex128],
    nholes: int,
    ref_hole: int = 0,
    p0: Optional[NDArray[NP.floating]] = None,
    cov_data: Optional[NDArray[NP.floating]] = None,
    src_model_func: Callable[[NDArray[NP.floating], NDArray[NP.floating]], NDArray[NP.complex128]] = gaussian_coherence,
    param_vary: Optional[Dict[str, bool]] = None,
    param_bounds: Optional[Dict[str, Tuple[float, float]]] = None,
    flags: Optional[NDArray[NP.bool_]] = None,
    redundancy_tol: float = 1e-3,
) -> Tuple[NDArray[NP.floating], NDArray[NP.floating]]:
    """
    Fit Gaussian source parameters (a, b, c) and per-hole complex gains
    to observed visibilities using lmfit.

    The reference hole's imaginary gain is fixed at zero.
    Free parameters: a, b, c, g_ref_real, g0_real, g0_imag, g1_real, g1_imag, ...

    Parameters
    ----------
    locs : (n_unique, 2)
        Unique baseline locations.
    obs_vis : (n_unique,) complex
        Observed complex visibilities at unique baselines.
    nholes : int
        Number of holes.
    ref_hole : int
        Index of reference hole whose imaginary gain is fixed at zero.
    p0 : (nparams,) or None
        Initial parameter vector. If None, defaults to ones for abc
        and (1, 0) per hole (unity gains).
    cov_data : (2*n_unique, 2*n_unique) or None
        Full covariance matrix for stacked real/imag data. If None,
        no weighting is applied.
    src_model_func : callable, optional
        Function with signature src_model_func(locs, abc) -> (npairs,) complex.
        Defaults to gaussian_coherence.
    param_vary : dict or None, optional
        Dictionary mapping parameter names to bool indicating whether they
        should be varied. E.g. {'a': False, 'g0_real': True}.
        Parameters not listed default to vary=True (i.e. freed).
        g{ref_hole}_imag is always fixed at zero regardless of this input.    
    param_bounds : dict or None, optional
        Dictionary mapping parameter names to (min, max) tuples.
        E.g. {'a': (0, NP.inf), 'g0_real': (-2.0, 2.0)}.
        Parameters not listed retain default bounds of (-inf, inf).
    flags : (n_unique,) bool or None, optional
        Boolean array indicating which unique baselines to flag (True=flagged,
        excluded from fit). If None, all baselines are used.

    Returns
    -------
    popt : (nparams,)
        Full optimised parameter vector in flat layout:
        [a, b, c, g_ref_real, g0_real, g0_imag, g1_real, g1_imag, ...]
    pcov : (nparams, nparams)
        Full parameter covariance matrix. Diagonal entries give variances.
        1-sigma uncertainties recovered as NP.sqrt(NP.diag(pcov)).
        Rows/columns for fixed parameters are zero.
    """

    nparams = 3 + 1 + 2 * (nholes - 1)

    if p0 is None:
        p0 = pack_params(nholes, ref_hole)

    if param_vary is None:
        param_vary = {}
    if param_bounds is None:
        param_bounds = {}

    # --- Precompute once, captured by closure ---
    redundant_groups, unique_ind = find_redundant_locs_kdtree(locs, redundancy_tol=redundancy_tol)
    iu = NP.triu_indices(nholes, k=0)
    pairs = NP.column_stack(iu)

    # --- Apply flags to obs ---
    obs_stacked = NP.concatenate([obs_vis.real, obs_vis.imag])
    n_unique = obs_vis.size
    if flags is not None:
        flags = NP.asarray(flags, dtype=bool)
        unflagged_stacked = NP.concatenate([~flags, ~flags])
        obs_stacked = obs_stacked[unflagged_stacked]
    else:
        unflagged_stacked = None

    # --- Precompute whitening matrix ---
    n2 = obs_stacked.size
    if cov_data is not None:
        cov = NP.asarray(cov_data, dtype=float)
        if unflagged_stacked is not None:
            cov = cov[NP.ix_(unflagged_stacked, unflagged_stacked)]
        if cov.shape != (n2, n2):
            raise ValueError(f"cov_data must have shape {(n2, n2)}, got {cov.shape}")
        sqrt_inv_cov = MO.sqrt_matrix_factorization(NPLA.inv(cov))
        obs_fit = sqrt_inv_cov @ obs_stacked
    else:
        sqrt_inv_cov = None
        obs_fit = obs_stacked

    # --- Build lmfit Parameters ---
    other_holes = [h for h in range(nholes) if h != ref_hole]
    canonical_names = (
        ['a', 'b', 'c', f'g{ref_hole}_real'] +
        [f'g{h}_{part}' for h in other_holes for part in ('real', 'imag')]
    )
    param_names_full = (
        ['a', 'b', 'c', f'g{ref_hole}_real', f'g{ref_hole}_imag'] +
        [f'g{h}_{part}' for h in other_holes for part in ('real', 'imag')]
    )
    p0_full = NP.concatenate([p0[:4], [0.0], p0[4:]])

    params = lmfit.Parameters()
    for idx, name in enumerate(param_names_full):
        is_ref_imag = (name == f'g{ref_hole}_imag')
        vary = False if is_ref_imag else param_vary.get(name, True)
        bounds = param_bounds.get(name, (-NP.inf, NP.inf))
        params.add(name, value=p0_full[idx], vary=vary,
                   min=bounds[0], max=bounds[1])

    # --- Residual function ---
    def residual_func(p: lmfit.Parameters) -> NDArray[NP.floating]:
        vec = NP.array(
            [p['a'].value, p['b'].value, p['c'].value,
             p[f'g{ref_hole}_real'].value] +
            [p[f'g{h}_{part}'].value
             for h in other_holes for part in ('real', 'imag')]
        )
        abc, gains = unpack_params(vec, nholes, ref_hole)

        coherence = src_model_func(locs, abc)
        all_vis = apply_gains(coherence, gains, pairs, inverse=False)
        summed = NP.array([NP.sum(all_vis[idxs]) for idxs in redundant_groups])
        model_stacked = NP.concatenate([summed.real, summed.imag])

        # Apply same flags as obs_stacked
        if unflagged_stacked is not None:
            model_stacked = model_stacked[unflagged_stacked]

        if sqrt_inv_cov is not None:
            return sqrt_inv_cov @ (model_stacked - obs_fit)
        else:
            return model_stacked - obs_fit

    # --- Run minimisation ---
    minimizer = lmfit.Minimizer(residual_func, params)
    result = minimizer.minimize(method='least_squares',
                                gtol=1e-10, ftol=1e-10, xtol=1e-10)

    # --- Extract popt in canonical layout ---
    popt = NP.array(
        [result.params['a'].value,
         result.params['b'].value,
         result.params['c'].value,
         result.params[f'g{ref_hole}_real'].value] +
        [result.params[f'g{h}_{part}'].value
         for h in other_holes for part in ('real', 'imag')]
    )

    # --- Reconstruct pcov in canonical layout ---
    free_names = [name for name in param_names_full
                  if name != f'g{ref_hole}_imag' and result.params[name].vary]
    if result.covar is not None:
        pcov_free = result.covar
        pcov = NP.zeros((nparams, nparams))
        free_indices = [canonical_names.index(name) for name in free_names]
        for ii, i in enumerate(free_indices):
            for jj, j in enumerate(free_indices):
                pcov[i, j] = pcov_free[ii, jj]
    else:
        pcov = NP.full((nparams, nparams), NP.nan)

    # --- Sign flip if g_ref_real is negative ---
    popt[3:] *= NP.sign(popt[3])

    return popt, pcov
