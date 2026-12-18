# This file is part of SMARTIES.
# Copyright (C) 2024-2026 Members of the Simons Observatory collaboration.
# Please refer to the LICENSE file in the root of this repository.

import logging
import numpy as np
from numba import jit, prange
from scipy.interpolate import griddata
from scipy.spatial import Delaunay

from smarties.hn import Spin_maps

logger = logging.getLogger(__name__)

__all__ = [
    'perform_interpolation_scipy',
    'get_linear_interpolation_weights',
    '_numba_apply_interpolation_weights',
]

def get_linear_interpolation_weights(
    positions_known: tuple[np.ndarray, np.ndarray],
    positions_to_interpolate: tuple[np.ndarray, np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    """
    Weights of the linear interpolation of
    [`perform_interpolation_scipy`][smarties.utils.interpolation.perform_interpolation_scipy]
    (``method_interpolation='linear'``, the positions outside the convex hull of the known
    positions taking the value of the nearest one), which depend only on the positions: the
    interpolated value at the position ``u`` is
    ``sum_j weights[u, j] * known_values[vertices[u, j]]``.

    The weights are those of scipy's griddata, obtained by interpolating the identity, and
    the vertices are ordered as in the Delaunay simplex used by griddata.

    Parameters
    ----------
    positions_known : tuple[np.ndarray, np.ndarray]
        Positions ``(x, y)`` of the known values, each of shape ``(n_known,)``.
    positions_to_interpolate : tuple[np.ndarray, np.ndarray]
        Positions ``(x, y)`` to interpolate to, each of shape ``(n_unknown,)``.

    Returns
    -------
    vertices : np.ndarray
        Indices of the known positions, shape ``(n_unknown, 3)``.
    weights : np.ndarray
        Weights, shape ``(n_unknown, 3)``: barycentric coordinates in the Delaunay simplex
        containing the position, or ``(1, 0, 0)`` for the nearest known position outside
        their convex hull.
    """
    positions_known = tuple(np.asarray(position, dtype=float) for position in positions_known)
    positions_to_interpolate = tuple(np.asarray(position, dtype=float) for position in positions_to_interpolate)
    number_known = positions_known[0].size

    # Weights of the known values: interpolation of the identity
    weights_dense = griddata(positions_known, np.eye(number_known), positions_to_interpolate, method="linear")
    nearest = griddata(positions_known, np.arange(number_known), positions_to_interpolate, method="nearest").astype(np.int64)
    outside = np.isnan(weights_dense).any(axis=1)
    if outside.any():
        logger.warning(
            f"{np.sum(outside)} positions to interpolate are outside the convex hull of the known positions: they take the value of the nearest one."
        )

    # Vertices of the simplex containing each position, in the order of the simplex
    triangulation = Delaunay(np.column_stack(positions_known))
    simplices = triangulation.simplices
    vertices = simplices[triangulation.find_simplex(np.column_stack(positions_to_interpolate))]
    for u in np.flatnonzero(~outside):
        if np.count_nonzero(weights_dense[u, vertices[u]]) != np.count_nonzero(weights_dense[u]):
            # Position on the boundary of the simplex found: one containing all its non-zero weights
            non_zero = set(np.flatnonzero(weights_dense[u]))
            vertices[u] = next(simplex for simplex in simplices if non_zero <= set(simplex))

    weights = np.take_along_axis(np.nan_to_num(weights_dense), vertices, axis=1)
    vertices[outside] = nearest[outside, None]
    weights[outside] = (1., 0., 0.)
    return vertices, weights

@jit(nopython=True, parallel=True, cache=True)
def _numba_apply_interpolation_weights(maps, rows, vertices, weights, zero):
    """
    ``maps[rows[u], p] = sum_j weights[u, j] * maps[vertices[u, j], p]``, summed from ``zero``
    (``0.`` or ``0j``, of the precision of the sum) in the order of ``j``.
    The rows written must not be among the rows read (vertices).
    """
    n_pix = maps.shape[1]
    for u in prange(rows.size):
        for p in range(n_pix):
            acc = zero
            for j in range(vertices.shape[1]):
                acc += weights[u, j] * maps[vertices[u, j], p]
            maps[rows[u], p] = acc

def perform_interpolation_scipy(
    dictionary_detector_to_interpolate: dict,
    dictionary_known_values: dict,
    slice_known_values: slice | None = None,
    slice_output: slice | None = None,
    method_interpolation: str = "linear",
    position_x_key: str = "wafer_x_mm",
    position_y_key: str = "wafer_y_mm",
    return_as_spin_maps: bool = True,
    stack_output_with_known_values: bool = False,
) -> dict | Spin_maps:
    """
    Interpolate values from known some detector positions on a focal plane and the known quantity values at those positions, 
    to the unknown quantity values related to some other positions on the focal plane, using scipy's griddata.

    Parameters
    ----------
    dictionary_detector_to_interpolate : dict
        Dictionary containing the detector positions position_x_key and position_y_key to interpolate to.
    dictionary_known_values : dict
        Dictionary containing the detector positions position_x_key and position_y_key related to the known values to interpolate from,
        as well as the known values themselves.
    slice_known_values : slice, optional
        Slice to apply to the known values before interpolation. Default is None (no slicing).
    slice_output : slice, optional
        Slice to apply to the output values after interpolation. Default is None (no slicing).
    method_interpolation : str, optional
        Interpolation method to use. Options are 'nearest', 'linear', or 'cubic. Default is 'linear'.
    position_x_key : str, optional
        Key in the dictionaries for the x positions. Default is 'wafer_x_mm'.
    position_y_key : str, optional
        Key in the dictionaries for the y positions. Default is 'wafer_y_mm'.
    return_as_spin_maps : bool, optional
        If True, return the results as a Spin_maps object. If False, return as a dictionary. Default is True.
    stack_output_with_known_values : bool, optional
        If True, stack the known values on top of the interpolated values in the output. Default is False.

    Returns
    -------
    dict or Spin_maps
        Interpolated values as a dictionary or Spin_maps object, depending on the return_as_spin_maps parameter.

    Notes
    -----
    If the chosen as linear or cubic leads to NaN values, the nearest interpolation will be used to (silently) fill those NaNs.

    WARNING: If stack_output_with_known_values is True, the output will have the known values stacked on top of the interpolated values.

    """

    assert position_x_key in dictionary_known_values, (
        f"{position_x_key} not found in dictionary_known_values"
    )
    assert position_y_key in dictionary_known_values, (
        f"{position_y_key} not found in dictionary_known_values"
    )
    assert position_x_key in dictionary_detector_to_interpolate, (
        f"{position_x_key} not found in dictionary_detector_to_interpolate"
    )
    assert position_y_key in dictionary_detector_to_interpolate, (
        f"{position_y_key} not found in dictionary_detector_to_interpolate"
    )

    assert method_interpolation in ["nearest", "linear", "cubic"], (
        f"method_interpolation must be one of 'nearest', 'linear', or 'cubic', got {method_interpolation}"
    )

    if slice_known_values is None:
        _slice = ...
    else:
        _slice = ..., slice_known_values

    if slice_output is None or np.any(np.array(slice_output) == np.array(...)):
        _slice_output = ...
    else:
        _slice_output = ..., slice_output

    keys_values_to_fit = list(dictionary_known_values.keys())
    keys_values_to_fit.remove(position_x_key)
    keys_values_to_fit.remove(position_y_key)

    results = dict() if not return_as_spin_maps else Spin_maps.from_dictionary(dict())

    for key in keys_values_to_fit:

        interpolated_values = griddata(
            (
                dictionary_known_values[position_x_key],
                dictionary_known_values[position_y_key],
            ),
            dictionary_known_values[key][_slice],
            (
                dictionary_detector_to_interpolate[position_x_key],
                dictionary_detector_to_interpolate[position_y_key],
            ),
            method=method_interpolation,
        )
        # Replace possible nans with nearest interpolation values
        values_to_replace = np.isnan(interpolated_values)
        if values_to_replace.any():
            logger.warning(
                f"Warning: {np.sum(values_to_replace)} NaN values found in the interpolated values for key '{key}' using method '{method_interpolation}'. Replacing them with nearest interpolation values."
            )
            nearest_values = griddata(
                (
                    dictionary_known_values[position_x_key],
                    dictionary_known_values[position_y_key],
                ),
                dictionary_known_values[key][_slice],
                (
                    dictionary_detector_to_interpolate[position_x_key],
                    dictionary_detector_to_interpolate[position_y_key],
                ),
                method="nearest",
            )
            interpolated_values[values_to_replace] = nearest_values[values_to_replace]

        if not stack_output_with_known_values:
            results[key] = interpolated_values[_slice_output]
        else:
            results[key] = np.vstack(
                (
                    dictionary_known_values[key][_slice_output],
                    interpolated_values[_slice_output],
                )
            )
    return results
