# This file is part of SMARTIES.
# Copyright (C) 2024-2026 Members of the Simons Observatory collaboration.
# Please refer to the LICENSE file in the root of this repository.

from copy import deepcopy
import logging
import numpy as np
from numba import jit, prange
from pixell import enmap

from smarties.hn import Spin_maps, Spin_nm

logger = logging.getLogger(__name__)

__all__ = [
    "_numba_spin_convolution_contract",
    "_numba_apply_pixel_matrix",
    "get_coupled_spin",
    "get_row_mapmaking_matrix",
    "get_rotation_matrix",
    "transform_array_maps_into_spin_maps",
    "transform_spin_maps_into_array_maps",
    "convert_ellipticities_conventions",
    "flatten_CAR_maps",
    "unflatten_CAR_maps",
    "reweight_hmaps_by_hits",
    "list_conventions",
]

list_conventions = [
    "Third flattening",
    "Third eccentricity",
    "Modified second flattening",
    "Plus-Cross ellipticity",
]


@jit(nopython=True, parallel=True, cache=True)
def _numba_spin_convolution_contract(
    h_maps,
    systematics_maps,
    sky_maps,
    polar_efficiency_coeff,
    polar_angle_coeff_sky,
    polar_angle_coeff_mapmaker,
    prefactor,
    zero,
    output,
    projector_h_n,
    conjugate_h_maps,
    conjugate_systematics_maps,
    conjugate_sky_maps,
):
    """
    Replaces the call to contract: accumulates ``prefactor * sum_j ...`` into ``output``

    zero must be a zero of the same type as the output, e.g. 0.0 for float, 0.0j for complex,
    as if zero is double precision and the other inputs are provided as single precision,
    the output might be cast to double precision

    The h-map of the output pixel i is the column projector_h_n[i] of h_maps, conjugated if
    conjugate_h_maps: the h-maps are read through their indices, never copied.

    The systematics and sky maps are conjugated on the fly when conjugate_systematics_maps
    or conjugate_sky_maps is set, i.e. when the caller only has the positive spin and would
    otherwise have to build a full conjugated copy of the map for every coupled pair.
    """

    npix = output.shape[0]
    ndet = h_maps.shape[0]

    has_systematics = systematics_maps is not None
    sky_is_zero = sky_maps is None

    for i in prange(npix):
        column = projector_h_n[i]
        acc = zero
        for j in range(ndet):
            h_map = h_maps[j, column]
            if conjugate_h_maps:
                    h_map = np.conj(h_map)
            elem = (
                polar_efficiency_coeff[j]
                * polar_angle_coeff_mapmaker[j]
                * h_map
            )
            spin_map = zero
            if has_systematics:
                if conjugate_systematics_maps:
                    spin_map += np.conj(systematics_maps[j, i])
                else:
                    spin_map += systematics_maps[j, i]
            if not sky_is_zero:
                if conjugate_sky_maps:
                    spin_map += polar_angle_coeff_sky[j] * np.conj(sky_maps[i])
                else:
                    spin_map += polar_angle_coeff_sky[j] * sky_maps[i]

            acc += elem * spin_map
        output[i] += prefactor * acc

@jit(nopython=True, parallel=True, cache=True)
def _numba_apply_pixel_matrix(
    matrix_line: np.ndarray,
    vector: np.ndarray,
    output: np.ndarray,
    zero: float | complex = 0.0
):
    """
    Apply a matrix to a vector and accumulate the result into an output vector.

    Parameters
    ----------
    matrix_line: np.ndarray
        Matrix line of shape (n_cols,)
    vector: np.ndarray
        Vector of shape (n_cols,)
    output: np.ndarray
        Output vector of shape (n_rows,)

    Notes
    -----
    The output vector is modified in place.
    """
    npix = matrix_line.shape[0]
    n_cols = matrix_line.shape[1]

    for i in prange(npix):
        acc = zero
        for j in range(n_cols):
            acc += matrix_line[i,j] * vector[i,j]
        output[i] += acc

@jit(nopython=True, parallel=True, cache=True)
def _numba_max_abs_imaginary_sum(maps, other_maps, output):
    """
    ``output[d] = max_p |maps[d, p].imag + other_maps[d, p].imag|`` (``|maps[d, p].imag|``
    if ``other_maps`` is None), computed without temporary arrays; NaN if any value is NaN,
    as np.max.
    """
    has_other = other_maps is not None
    for d in prange(maps.shape[0]):
        maximum = 0.
        for p in range(maps.shape[1]):
            value = maps[d, p].imag
            if has_other:
                value = value + other_maps[d, p].imag
            value = abs(value)
            if value > maximum or value != value:
                maximum = value
        output[d] = maximum


def _max_abs_imaginary_sum(
    maps: np.ndarray, 
    other_maps: np.ndarray = None
) -> float:
    """
    ``np.max(np.abs(maps.imag + other_maps.imag))`` (``np.max(np.abs(maps.imag))`` if
    ``other_maps`` is None), computed in parallel with numba, the real maps being ignored.
    """
    complex_maps = [np.asarray(array) for array in (maps, other_maps) if array is not None and np.iscomplexobj(array)]
    if len(complex_maps) == 0:
        return 0.
    complex_maps = [array.reshape(-1, array.shape[-1]) for array in complex_maps]
    output = np.zeros(complex_maps[0].shape[0])
    _numba_max_abs_imaginary_sum(
        maps=complex_maps[0], 
        other_maps=complex_maps[1] if len(complex_maps) == 2 else None, 
        output=output
    )
    return np.max(output)

@jit(nopython=True, parallel=True, cache=True)
def _numba_systematics_maps_chunk(
    maps,
    conjugate_maps,
    parameters,
    templates,
    conjugate_templates,
    pixel_patch,
    output,
):
    """
    Systematics maps on some pixels, for each detector ``d`` and pixel ``p``:

        ``output[d, p] = maps[d, pixel_patch[p]] + sum_t parameters[t, d] * templates[t, pixel_patch[p]]``

    ``maps`` (shape ``(n_det, n_pix)``) or ``parameters`` and ``templates`` (shapes
    ``(n_templates, n_det)`` and ``(n_templates, n_pix)``) may be None. ``maps`` and
    ``templates`` are conjugated on the fly if ``conjugate_maps`` or ``conjugate_templates``.

    The pixels are processed in parallel, ``output`` being preferably column-major (Fortran
    order): the layout of ``maps[..., pixel_patch]`` read by ``_numba_spin_convolution_contract``
    along the detectors.
    """
    n_det, n_pix_patch = output.shape
    has_maps = maps is not None
    has_templates = templates is not None

    for p in prange(n_pix_patch):
        pixel = pixel_patch[p]
        for d in range(n_det):
            if has_templates:
                template = templates[0, pixel]
                if conjugate_templates:
                    template = np.conj(template)
                from_templates = parameters[0, d] * template
                for t in range(1, templates.shape[0]):
                    template = templates[t, pixel]
                    if conjugate_templates:
                        template = np.conj(template)
                    from_templates += parameters[t, d] * template
            if has_maps:
                value = maps[d, pixel]
                if conjugate_maps:
                    value = np.conj(value)
                if has_templates:
                    value = value + from_templates
                output[d, p] = value
            elif has_templates:
                output[d, p] = from_templates

def get_coupled_spin(reference_spin: int, available_h_n_spin: list[int], available_signal_spins: list[int]) -> list[tuple]:
    r"""
    Get the coupled spins for a reference spin $k$ given a set of $h$-maps and signal spin maps, involved in a typical sum:
        $ sum_{k' = -\infty}^{\infty} h_{k-k'} S_{k'}$

    Parameters
    ----------
    reference_spin: int
        Reference spin $k$
    available_h_n_spin: list[int]
        List of available $h$-maps spins
    available_signal_spins: list[int]
        List of available signal spins

    Returns
    -------
    coupled_spin: list[tuple]
        List of available coupled spins, each tuple being the coupled spins $(k-k', k')$

    Notes
    -----
    No checks are performed to verify that the provided spin lists are consistent and 
    contain positive spins and their negative counterparts, as well as the spin 0. 
    """

    minimum_spin = np.min(list(available_h_n_spin) + list(available_signal_spins))
    maximum_spin = np.max(list(available_h_n_spin) + list(available_signal_spins))

    coupled_spin = []
    for spin in range(minimum_spin, maximum_spin + 1):
        if (
            reference_spin - spin in available_h_n_spin
            and spin in available_signal_spins
        ):
            coupled_spin.append((reference_spin - spin, spin))
    return coupled_spin


@jit(nopython=True, parallel=True, cache=True)
def _numba_sum_detectors_mapmaking_matrix(
    h_map, 
    conjugate, 
    polar_angle_coeff, 
    polar_efficiency_coeff, 
    output
):
    """
    Accumulates into output[p] the sum over the detectors d (in their order) of
    polar_angle_coeff[d] * (h_map[d, p] * polar_efficiency_coeff[d]), with h_map conjugated if conjugate.

    The pixels are processed in blocks in parallel, each block reading the rows of the detectors
    one after the other, so that h_map is read once without any intermediate array.
    """
    n_det, n_pix = h_map.shape
    block_size = 1024
    for block in prange((n_pix + block_size - 1) // block_size):
        start = block * block_size
        stop = min(start + block_size, n_pix)
        for d in range(n_det):
            for p in range(start, stop):
                value = np.conj(h_map[d, p]) if conjugate else h_map[d, p]
                output[p] += polar_angle_coeff[d] * (value * polar_efficiency_coeff[d])


def get_row_mapmaking_matrix(
    reference_spin: int,
    h_n_spin_dict: Spin_maps,
    list_spin_input: list[int],
    polar_angle_coeff: dict[int, np.ndarray] = None,
    polar_efficiency_coeff: dict[int, np.ndarray] = None,
    dtype: type = complex,
    slice_to_apply: slice = None,
) -> np.ndarray:
    """
    Build a row of the mapmaking matrix for a given reference spin $k$ and a set of $h$-maps. 

    The $h$-maps dictionary must have the following structure:
        h_n_spin_dict = {spin: np.array([n_det, n_pix])} 
    And the $h$-maps will be summed over the detectors in the mapmaking matrix, so that the mapmaking matrix will be of shape [n_spin, n_pix] 
    with n_spin the number of spins involved in list_spin_input and n_pix the number of pixels in the $h$-maps.

    Parameters
    ----------
    reference_spin: int
        Reference spin $k$ for the mapmaking matrix
    h_n_spin_dict: Spin_maps
        Dictionary of the summed $h$-maps, with the keys being the spins and the values the $h$-maps
    list_spin_input: list[int]
        List of spins involved in the input signal maps
    polar_angle_coeff: dict[int, np.ndarray], optional
        Dictionary of detector polarization angle coefficients for each spin, with the keys being the spins 
        and the values the polarization angle coefficients. If None, no polarization angle coefficients are applied. 
        Default is None.
    polar_efficiency_coeff: dict[int, np.ndarray], optional
        Dictionary of detector polarization efficiency coefficients for each spin, with the keys being the spins
        and the values the polarization efficiency coefficients. If None, no polarization efficiency coefficients are applied.
        Default is None.
    dtype: type, optional
        Data type of the mapmaking matrix. Default is complex.
    slice_to_apply: slice, optional
        Slice to apply to the $h$-maps before building the mapmaking matrix. Default is None (no slicing).

    Returns
    -------
    mapmaking_matrix_row: np.ndarray
        Row of the mapmaking matrix of shape [n_pix, n_spin] with n_spin the number of spins involved in list_spin_input and n_pix the number of pixels in the $h$-maps.
        The row is given by list_spin_input.
    """
    if polar_angle_coeff is None:
        polar_angle_coeff = {
            spin: np.ones(h_n_spin_dict[0].shape[0]) for spin in h_n_spin_dict.spins
        }
    if slice_to_apply is None:
        slice_to_apply = ...

    factor_func = lambda x: 1 if x == 0 else 0.5

    def polar_efficiency_func(spin):
        if spin in [-2, 2]:
            return polar_efficiency_coeff
        else:
            return np.ones_like(polar_efficiency_coeff, dtype=int)

    if polar_efficiency_coeff is None:
        polar_efficiency_coeff = np.ones(h_n_spin_dict[0].shape[0])

    def get_h_map(spin):
        # Sliced, and whether it is to be conjugated (only -spin is stored), the conjugation being done when summing over the detectors: no conjugated copy
        if spin in h_n_spin_dict:
            return h_n_spin_dict[spin][slice_to_apply], False
        return h_n_spin_dict[-spin][slice_to_apply], True

    mapmaking_matrix_row = None
    for i, spin_name in enumerate(list_spin_input):
        h_map, conjugate = get_h_map(spin_name - reference_spin)
        polar_angle = polar_angle_coeff[spin_name - reference_spin]
        polar_efficiency = polar_efficiency_func(spin_name) * polar_efficiency_func(reference_spin)

        row = np.zeros(h_map.shape[1:], dtype=np.result_type(polar_angle, h_map, polar_efficiency))

        _numba_sum_detectors_mapmaking_matrix(h_map, conjugate, polar_angle, polar_efficiency, row)

        row = factor_func(reference_spin) * factor_func(spin_name) * row
        
        if mapmaking_matrix_row is None:
            mapmaking_matrix_row = np.zeros(np.shape(row) + (len(list_spin_input),), dtype=dtype)
        mapmaking_matrix_row[:, i] = row
    return mapmaking_matrix_row


def get_rotation_matrix(angle: np.ndarray) -> np.ndarray:
    """
    Get the rotation matrix for a given angle.

    Parameters
    ----------
    angle: np.ndarray
        Angle in radians

    Returns
    -------
    rotation_matrix: np.ndarray
        Rotation matrix of shape (angle.shape, 2, 2), with the first dimension being the same as the input angle
    """

    angle = np.asarray(angle)

    rotation_matrix = np.zeros(angle.shape + (2, 2))
    rotation_matrix[..., 0, 0] = np.cos(angle)
    rotation_matrix[..., 0, 1] = np.sin(angle)
    rotation_matrix[..., 1, 0] = -np.sin(angle)
    rotation_matrix[..., 1, 1] = np.cos(angle)

    return rotation_matrix



def transform_array_maps_into_spin_maps(
    array_maps: np.ndarray | enmap.ndmap, 
    n_stokes_output: int = None, 
    dtype: type = complex
) -> Spin_maps:
    """
    Transform an array of maps into a Spin_maps object,
    inheriting from the dictionary structure as
      {key:element} being the spin and the corresponding map, respectively.
    The transformation is done as follows:
        * The spin 0 field is the first Stokes parameter (temperature) if n_stokes = 1 or 3.
        * The spin 2 field is $0.5 (Q + iU)$, where Q and U are the last two Stokes
          parameters, if n_stokes = 2 or 3.
    The spin -2 field, $0.5 (Q - iU)$, is not stored: the Spin_maps returns it as the
    conjugate of the spin 2 field.

    Parameters
    ----------
    array_maps: np.ndarray | enmap.ndmap
        Array of maps of shape (..., n_stokes, n_pix) with
        * if n_stokes = 1, the temperature field [T] is assumed to be provided (spin 0)
        * if n_stokes = 2, the polarization field [Q,U] is assumed to be provided (spin 2)
        * if n_stokes = 3, the full Stokes parameters [T,Q,U] are assumed to be provided (spins 0, 2)
    n_stokes_output: int, optional
        Number of Stokes parameters of the output, 1, 2 or 3: the missing fields are set to
        zero (temperature only to polarization is not possible). Default: n_stokes of the input.
    dtype: type, optional
        Data type of the zero fields added for n_stokes_output. Default is complex.

    Returns
    -------
    spin_maps: Spin_maps
        Spin_maps object with keys being the spins and values being the corresponding maps,
        either in healpix or CAR pixelization, depending on the input array_maps type.

    """

    n_stokes = array_maps.shape[-2] if array_maps.ndim > 1 else 1
    dimension_stokes = -2

    assert n_stokes in [1, 2, 3], (
        "The number of Stokes parameters must be 1 (only temperature), 2 (only polarization) or 3 (both temperature and polarization)"
    )

    if n_stokes_output is not None:
        assert n_stokes_output in [1, 2, 3], (
            "The number of Stokes parameters must be 1 (only temperature), 2 (only polarization) or 3 (both temperature and polarization)"
        )
        assert not ((n_stokes_output == 1) and (n_stokes == 2)), (
            "Incompatible Stokes parameter configurations"
        )
    else:
        n_stokes_output = n_stokes

    output_spin_maps = Spin_maps()

    if n_stokes == 1 or n_stokes == 3:
        if array_maps.ndim == 1:
            # Only temperature field is provided
            index_T = (...,)
        else:
            index_T = tuple(array_maps.shape[:dimension_stokes]) + (0,)
        output_spin_maps[0] = array_maps[*index_T]  # [spin=0]

    if n_stokes >= 2:
        # output_spin_maps[-2] = 0.5 * (
        #     array_maps[..., dimension_stokes, :]
        #     - 1j * array_maps[..., dimension_stokes + 1, :]
        # )  # [spin=-2]
        output_spin_maps[2] = 0.5 * (
            array_maps[..., dimension_stokes, :]
            + 1j * array_maps[..., dimension_stokes + 1, :]
        )  # [spin=2]

    if n_stokes_output != n_stokes:
        if n_stokes == 1:
            output_spin_maps[2] = np.zeros_like(output_spin_maps[0], dtype=dtype)
            # output_spin_maps[-2] = np.zeros_like(output_spin_maps[0], dtype=dtype)
        elif n_stokes == 2:
            output_spin_maps[0] = np.zeros_like(output_spin_maps[2], dtype=dtype)

    if type(array_maps) == enmap.ndmap:
        for spin in output_spin_maps.spins:
            output_spin_maps[spin] = enmap.ndmap(
                output_spin_maps[spin], wcs=array_maps.wcs
            )

    return output_spin_maps


def transform_spin_maps_into_array_maps(spin_maps: Spin_maps) -> np.ndarray | enmap.ndmap:
    """
    Transform a Spin_maps object into an array of maps,
    as:
        * the spin 0 field is assumed to be the first Stokes parameter (temperature).
        * the spin -2 field is assumed to be given by $0.5 * (Q - iU)$
        * the spin 2 field is assumed to be given by $0.5 * (Q + iU)$
    where Q and U are the second and third Stokes parameters, respectively, if n_stokes = 2 or 3.
    One of the spins 2 and -2 is enough, the other being its conjugate.

    Parameters
    ----------
    spin_maps: Spin_maps
        Spin_maps object to transform each with keys being the spins and values being the corresponding maps
        associated to the dimension (..., n_pix) where n_pix is the number of pixels in the maps.

    Returns
    -------
    array_maps: np.ndarray
        Array of maps of shape (..., n_stokes, n_pix)

    Notes
    -----
    If the input spin_maps is of type enmap.ndmap, the output array_maps will also be of type enmap.ndmap, inheriting the same WCS information,
    and they will be assumed to contain two spatial dimensions.
    """

    assert isinstance(spin_maps, Spin_maps), "The input spin_maps must be of type Spin_maps"

    n_stokes = 0
    if 0 in spin_maps:
        n_stokes += 1
        first_spin = 0
    if -2 in spin_maps or 2 in spin_maps:
        n_stokes += 2
        first_spin = 2
    assert n_stokes in [1, 2, 3], (
        "The number of Stokes parameters must be 1 (only temperature), 2 (only polarization) or 3 (both temperature and polarization)"
    )
    boolean_car_pixelization = type(spin_maps[first_spin]) == enmap.ndmap
    dimension_pixels = -1 if not boolean_car_pixelization else -2

    shape_pix = (spin_maps[first_spin].shape[dimension_pixels:],)
    dtype = spin_maps[first_spin].dtype

    array_maps = np.zeros(
        spin_maps[first_spin].shape[:dimension_pixels] + (n_stokes,) + (np.prod(shape_pix).astype(int),),
        dtype=dtype,
    )

    if n_stokes == 1 or n_stokes == 3:
        # Only temperature field is provided
        array_maps[..., 0, :] = spin_maps[0]
    if n_stokes >= 2:
        array_maps[..., -2, :] = spin_maps[-2] + spin_maps[2]  # [Q, U] -> spin -2 and 2
        array_maps[..., -1, :] = -1j * (spin_maps[2] - spin_maps[-2])

    if boolean_car_pixelization:
        array_maps = enmap.ndmap(array_maps.reshape(-1, *array_maps.shape[-2:]), wcs=spin_maps[first_spin].wcs)
    return array_maps


def convert_ellipticities_conventions(
    dictionary_ellipticities: dict[str, float | np.ndarray],
    sigma_fwhm: float | np.ndarray,  # arcmin
    input_ellipticity_convention: str = "Third flattening",
    output_ellipticity_convention: str = "Third flattening",
):
    """
    Convert ellipticity parameters from one convention to another.
    The current supported conventions are:
        * 'Third flattening': f = (a-b)/(a+b) = (sigma_maj - sigma_min)/(sigma_maj + sigma_min)
        * 'Third eccentricity': e = sqrt((a^2 - b^2)/a^2) = sqrt(sigma_maj^2 - sigma_min^2)/(sigma_maj^2 + sigma_min^2)
        * 'Modified second flattening': e = a/b = sigma_maj / sigma_min
        * 'Plus-Cross ellipticity': dp = 2 f cos (2 theta), dc = 2 f sin (2 theta), with f the third flattening and theta the ellipticity angle.


    Parameters
    ----------
    dictionary_ellipticities: dict
        Dictionary containing the ellipticity parameters to convert.
        The keys must be:
            * 'ellipticity_value' and 'ellipticity_angle' for 'Third flattening',
            'Third eccentricity' and 'Modified second flattening' conventions.
            * 'dp' and 'dc' for 'Plus-Cross ellipticity' convention.
    sigma_fwhm: float or np.ndarray
        Beam full-width at half-maximum (FWHM) in arcminutes.
    input_ellipticity_convention: str
        Convention of the input ellipticity parameters. Must be one of the following:
            * 'Third flattening'
            * 'Third eccentricity'
            * 'Modified second flattening'
            * 'Plus-Cross ellipticity'
    output_ellipticity_convention: str
        Convention of the output ellipticity parameters. Must be one of the following:
            * 'Third flattening'
            * 'Third eccentricity'
            * 'Modified second flattening'
            * 'Plus-Cross ellipticity'

    Returns
    -------
    converted_ellipticities: dict
        Dictionary containing the converted ellipticity parameters in the desired convention.
    """
    assert input_ellipticity_convention in list_conventions, (
        "ellipticity_parameter_convention must be an element of the list of supported conventions {list_conventions}"
    )
    assert output_ellipticity_convention in list_conventions, (
        "ellipticity_parameter_convention must be an element of the list of supported conventions {list_conventions}"
    )

    sigma_cs = np.asarray(sigma_fwhm) / ((8 * np.log(2)) ** 0.5) * np.pi / (180 * 60)

    for key, item in dictionary_ellipticities.items():
        dictionary_ellipticities[key] = np.asarray(item)

    # if input_ellipticity_convention == output_ellipticity_convention:
    #     return dictionary_ellipticities

    if input_ellipticity_convention == "Plus-Cross ellipticity":
        delta_sigma = (
            np.sqrt(
                dictionary_ellipticities["dc"] ** 2
                + dictionary_ellipticities["dp"] ** 2
            )
            * sigma_cs
            / 2.0
        )

        ellipticity_angle = (
            np.arctan2(dictionary_ellipticities["dc"], dictionary_ellipticities["dp"])
            / 2.0
        )

    elif input_ellipticity_convention == "Modified second flattening":
        # Modified second flattening
        # e = a/b = sigma_maj / sigma_min

        assert np.all(dictionary_ellipticities["ellipticity_value"] >= 1), (
            "For the Modified second flattening convention, ellipticity_value must be >= 1, with value 1 corresponding to a circular beam."
        )

        delta_sigma = (
            sigma_cs
            * (dictionary_ellipticities["ellipticity_value"] - 1)
            / (dictionary_ellipticities["ellipticity_value"] + 1)
        )

        ellipticity_angle = dictionary_ellipticities["ellipticity_angle"]

    elif input_ellipticity_convention == "Third flattening":
        # Third flattening
        # f = (a-b)/(a+b) = (sigma_maj - sigma_min)/(sigma_maj + sigma_min)

        assert np.all(
            np.logical_and(
                dictionary_ellipticities["ellipticity_value"] >= 0,
                dictionary_ellipticities["ellipticity_value"] <= 1,
            )
        ), (
            "For the Third flattening convention, ellipticity_value must be between 0 and 1, with value 0 corresponding to a circular beam."
        )

        delta_sigma = dictionary_ellipticities["ellipticity_value"] * sigma_cs
        ellipticity_angle = dictionary_ellipticities["ellipticity_angle"]

    elif input_ellipticity_convention == "Third eccentricity":
        # Third eccentricity
        # e = sqrt((a^2 - b^2)/a^2) = sqrt(sigma_maj^2 - sigma_min^2)/(sigma_maj^2 + sigma_min^2)j

        assert np.all(
            np.logical_and(
                dictionary_ellipticities["ellipticity_value"] >= 0,
                dictionary_ellipticities["ellipticity_value"] < 1,
            )
        ), (
            "For the Third eccentricity convention, ellipticity_value must be between 0 and 1, with value 0 corresponding to a circular beam."
        )

        delta_sigma = (
            np.where(
                dictionary_ellipticities["ellipticity_value"] != 0,
                2
                * sigma_cs
                * (1 - np.sqrt(1 - dictionary_ellipticities["ellipticity_value"] ** 2))
                / dictionary_ellipticities["ellipticity_value"],
                0,
            )
            / 2.0
        )  # the formula is not defined for ellipticity = 0, which correspond to a circular beam where the deviation is 0
        ellipticity_angle = dictionary_ellipticities["ellipticity_angle"]
    else:
        raise ValueError(
            "input_ellipticity_convention must be an element of the list of supported conventions {list_conventions}"
        )

    if output_ellipticity_convention == "Plus-Cross ellipticity":
        ellipticity_value_dp = (delta_sigma * 2.0 / sigma_cs) * np.cos(
            2 * ellipticity_angle
        )
        ellipticity_value_dc = (delta_sigma * 2.0 / sigma_cs) * np.sin(
            2 * ellipticity_angle
        )

        return {
            "dc": ellipticity_value_dc,
            "dp": ellipticity_value_dp,
            "ellipticity_parameter_convention": "Plus-Cross ellipticity",
        }
    elif output_ellipticity_convention == "Modified second flattening":
        ellipticity_value = (sigma_cs + delta_sigma) / (sigma_cs - delta_sigma)
        return {
            "ellipticity_value": ellipticity_value,
            "ellipticity_angle": ellipticity_angle,
            "ellipticity_parameter_convention": "Modified second flattening",
        }
    elif output_ellipticity_convention == "Third flattening":
        ellipticity_value = delta_sigma / sigma_cs
        return {
            "ellipticity_value": ellipticity_value,
            "ellipticity_angle": ellipticity_angle,
            "ellipticity_parameter_convention": "Third flattening",
        }
    elif output_ellipticity_convention == "Third eccentricity":
        ellipticity_value = (
            (sigma_cs + delta_sigma) ** 2 - (sigma_cs - delta_sigma) ** 2
        ) / ((sigma_cs + delta_sigma) ** 2 + (sigma_cs - delta_sigma) ** 2)
        return {
            "ellipticity_value": ellipticity_value,
            "ellipticity_angle": ellipticity_angle,
            "ellipticity_parameter_convention": "Third eccentricity",
        }
    else:
        raise ValueError(
            "output_ellipticity_convention must be an element of the list of supported conventions {list_conventions}"
        )


def flatten_CAR_maps(maps_CAR: enmap.ndmap) -> enmap.ndmap:
    """
    Flatten a CAR map of shape (..., ny, nx) into a 1D map of shape (..., ny*nx).

    Parameters
    ----------
    maps_CAR: enmap.ndmap
        CAR maps of shape ``(..., ny, nx)``; a leading dimension of size 1 is dropped.

    Returns
    -------
    enmap.ndmap
        Maps of shape ``(..., ny*nx)``.
    """
    first_dimensions = maps_CAR.shape[:-2] if maps_CAR.shape[:-2] != (1,) else tuple()
    return maps_CAR.reshape(first_dimensions + (np.prod(maps_CAR.shape[-2:]),))



def unflatten_CAR_maps(maps_CAR_flatten: enmap.ndmap, original_shape_pixels: tuple[int, int]) -> enmap.ndmap:
    """
    Unflatten a CAR map of shape (..., ny*nx) into a 2D map of shape (..., ny, nx).

    Parameters
    ----------
    maps_CAR_flatten: enmap.ndmap
        Flattened CAR maps of shape ``(..., ny*nx)``.
    original_shape_pixels: tuple[int, int]
        Shape ``(ny, nx)`` of the CAR maps.

    Returns
    -------
    enmap.ndmap
        Maps of shape ``(..., ny, nx)``.
    """
    return maps_CAR_flatten.reshape(maps_CAR_flatten.shape[:-1] + original_shape_pixels)

@jit(nopython=True, parallel=True, cache=True)
def _numba_sum_weighted_hits(hits, weights, output):
    """
    ``output[p] += sum_d hits[d, p] * weights[d]``, summed over the detectors in increasing
    order (as numpy along the first axis), by blocks of pixels read contiguously.
    """
    n_det, n_pix = hits.shape
    block = 1024
    for b in prange((n_pix + block - 1) // block):
        for d in range(n_det):
            for p in range(b * block, min((b + 1) * block, n_pix)):
                output[p] += hits[d, p] * weights[d]

@jit(nopython=True, parallel=True, cache=True)
def _numba_multiply_by_normalised_hits(maps, hits, weights, sum_hits, normalise_hits):
    """
    Where ``hits[d, p] != 0``, multiply ``maps[d, p]`` by the normalised hits
    ``hits[d, p] * weights[d] / sum_hits[p]``, or replace ``hits[d, p]`` by them if
    ``normalise_hits`` (``maps`` being then ignored). np.divide follows the numpy division of
    complex numbers.
    """
    n_det, n_pix = hits.shape
    for d in prange(n_det):
        for p in range(n_pix):
            if hits[d, p] != 0:
                normalised_hits = np.divide(hits[d, p] * weights[d], sum_hits[p])
                if normalise_hits:
                    hits[d, p] = normalised_hits
                else:
                    maps[d, p] *= normalised_hits
 
def reweight_hmaps_by_hits(
        h_dictionary: Spin_maps,
        in_place: bool = False,
        spin_0: int | Spin_nm = 0,
        list_weights: np.ndarray = None
) -> None| dict| Spin_maps:
    r"""
    Normalise the $h$-maps by the hits of the detectors.

    The spin-0 maps hold the hits of the detectors, and the maps of spin $n \ne 0$ the averages
    $\langle e^{in\psi}\rangle_d$. With the weights $w_d$ of ``list_weights``, they become
    $h^d_0 = w_d\,\mathrm{hits}_d / \sum_{d'} w_{d'}\,\mathrm{hits}_{d'}$ and
    $h^d_n = h^d_0 \langle e^{in\psi}\rangle_d$ (zero where the detector has no hits), and
    ``total_hits_map`` is set to $\sum_d w_d\,\mathrm{hits}_d$.

    Parameters
    ----------
    h_dictionary: Spin_maps
        $h$-maps ``spin -> (n_det, n_pix)``, the spin 0 holding the hits. Modified in place.
    in_place: bool, optional
        If False (default), ``h_dictionary`` is also returned; it is modified in place in
        both cases.
    spin_0: int | Spin_nm, optional
        Key of the hits, ``0`` or ``Spin_nm((0, 0))``. A ValueError is raised if the
        $h$-maps do not contain it. Default is 0.
    list_weights: np.ndarray, optional
        Weights of the detectors, shape ``(n_det,)``, normalised to a sum of 1. Default: 1 for
        every detector.

    Returns
    -------
    Spin_maps or None
        ``h_dictionary`` if ``in_place`` is False, None otherwise.
    """
    assert isinstance(h_dictionary, Spin_maps), (
        "h_dictionary must be a Spin_maps object, with keys being the spins and values being the corresponding maps for each detector."
    )

    n_det = h_dictionary[spin_0].shape[0]
    if list_weights is None:
        list_weights = np.ones(n_det, dtype=float) 
    else:
        list_weights = np.asarray(list_weights, dtype=float)
        assert list_weights.shape[0] == n_det, (
            "list_weights must be a 1D array of size n_det"
        )
        if np.sum(list_weights) != 1:
            list_weights = list_weights / np.sum(list_weights)

    
    if spin_0 not in h_dictionary.spins:
        raise ValueError(
            "Spin 0 is not present in the h-maps dictionary, re-weighting cannot be applied."
        )
    
    if not in_place:
        h_dictionary_output = deepcopy(h_dictionary)
    else:
        h_dictionary_output = h_dictionary


    spin_0 = 0 if 0 in h_dictionary.spins else Spin_nm((0, 0))
    logger.info("--Spin 0 in h maps dictionary, re-weighting applied.")


    hits = h_dictionary_output[spin_0]
    sum_hits = np.zeros(hits.shape[1:], dtype=np.result_type(hits.dtype, list_weights.dtype))
    _numba_sum_weighted_hits(hits, list_weights, sum_hits)

    h_dictionary_output.total_hits_map = sum_hits

    for spin in h_dictionary.spins:
        if spin != spin_0:
            _numba_multiply_by_normalised_hits(
                maps=h_dictionary_output[spin], 
                hits=hits, 
                weights=list_weights, 
                sum_hits=sum_hits, 
                normalise_hits=False
            )

    _numba_multiply_by_normalised_hits(
        maps=hits, 
        hits=hits, 
        weights=list_weights, 
        sum_hits=sum_hits, 
        normalise_hits=True
    )
    if not in_place:  
        return h_dictionary_output
