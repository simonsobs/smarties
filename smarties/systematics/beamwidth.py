# This file is part of SMARTIES.
# Copyright (C) 2024-2026 Members of the Simons Observatory collaboration.
# Please refer to the LICENSE file in the root of this repository.

import logging
import healpy as hp
import numpy as np
from opt_einsum import contract
from pixell import enmap

from smarties.external.s4cmb import (
    get_first_spin_derivative,
    get_second_spin_derivative,
    multiply_tan_theta_power,
)
from smarties.hn import Spin_maps
from smarties.utils.harmonics import map2alm_anypix

logger = logging.getLogger(__name__)

__all__ = [
    'create_beamwidth_mismatch_spin_leakage_map',
    'create_dict_template_beamwidth_leakage_map_BICEP'
]

def _build_central_term_beamwidth_leakage(
        intensity_sky_map: np.ndarray | enmap.ndmap,
        lmax: int | None = None,
        mask: np.ndarray | enmap.ndmap | None = None,
        spherical_derivatives: dict[str, np.ndarray] | None = None,
        shape_car: tuple[int, int] | None = None,
        shape_fullsky_car: tuple[int, int] | None = None
    ) -> np.ndarray | enmap.ndmap:
    """
    Build the central term of the beamwidth leakage maps from T, corresponding
    to a partial Laplacian applied to the intensity sky map 
    $$\nabla I$$

    Parameters
    ----------
    intensity_sky_map: np.ndarray | enmap.ndmap
        Intensity sky map already convolved with Gaussian circularly-symmetric beam 
    lmax: int (optional)
        Maximum multipole for the computation of the spin derivatives of the 
        intensity sky map (if spherical_derivatives is not provided)
    mask: np.ndarray | enmap.ndmap (optional)
        Mask to apply to the maps, of the same dimension as the intensity_sky_map map
        If output maps will be flattened and only containing the pixels where the mask is not zero
        If None, the output maps will be of the same shape as the input intensity_sky_map map
    spherical_derivatives: dict (optional)
        Dictionary containing the spherical derivatives of the intensity sky map, 
        must contain keys being 'theta_theta' and 'phi_phi' for the derivatives 
        with respect to theta and phi respectively (including the factor of 1/sin theta)
        If not provided, the spherical derivatives will be re-computed from the 
        provided intensity_sky_map map.
    shape_car: tuple (optional)
        Shape of the cut masked CAR maps if the provided intensity_sky_map map is in 
        CAR pixelization, needed to compute the spherical derivatives if not provided
    shape_fullsky_car:
        Shape of the full sky CAR maps if the provided intensity_sky_map map is in 
        CAR pixelization, needed to compute the spherical derivatives if not provided

    Returns
    -------
    central_term: np.ndarray | enmap.ndmap
        Central term of the beamwidth leakage maps, of shape (npix,) where npix is
        the number of pixels in the output maps (after masking if mask is provided)


    """

    if mask is None:
        mask_bool = ...
    else:
        mask_bool = ..., mask != 0

    if spherical_derivatives is None:
        logger.info("Computing spherical derivatives from the temperature map")

        if type(intensity_sky_map) == np.ndarray:
            # HEALPIX pixelization expected
            assert intensity_sky_map.ndim == 1, 'The intensity_sky_map map must be a 1D array compatible with a full sky healpy map'
            assert np.log(np.sqrt(intensity_sky_map.size/12)) / np.log(2) % 1 == 0, 'The intensity_sky_map map dimension must be compatible with a full sky healpy map'
            shape_car = None
            take_box_function = lambda x: x
        elif type(intensity_sky_map) == enmap.ndmap:
            # CAR pixelization expected
            assert shape_car is not None, (
                "The shape_car must be provided if the intensity map is provided as enmap.ndmap"
            )

            if shape_fullsky_car is None:
                shape_fullsky_car = intensity_sky_map.shape if intensity_sky_map.ndim == 2 else None
            assert shape_fullsky_car is not None

            assert type(mask) == enmap.ndmap, (
                "The provided mask must be of type ndmap if the intensity map is as well provided with this type"
            )
            box_coordinates = mask.reshape(shape_car).corners()

            take_box_function = lambda x: (
                x.reshape(shape_fullsky_car).submap(box_coordinates).ravel()
            )

        else:
            raise ValueError("The intensity_sky_map map must be either a 1D array compatible with a full sky healpy map or a 2D array compatible with a CAR array")

        alms_I = map2alm_anypix(
            intensity_sky_map,
            spin=0,
            lmax=lmax, 
            niter=10,
            shape_car=shape_fullsky_car
        )

        input_spin = 0
        intensity_spin_2_derivatives = get_second_spin_derivative(
            -np.vstack([alms_I, np.zeros_like(alms_I)]),
            shape_pixels_output=(intensity_sky_map.size,),
            input_spin=input_spin,
        )
        intensity_spin_1_derivatives = get_first_spin_derivative(
            -np.vstack([alms_I, np.zeros_like(alms_I)]),
            shape_pixels_output=(intensity_sky_map.size,),
            input_spin=input_spin,
        )

        central_term = (
            take_box_function(
                intensity_spin_2_derivatives["+1-1"],
            )[mask_bool]
            - take_box_function(
                multiply_tan_theta_power(
                    -0.5
                    * (
                        intensity_spin_1_derivatives[input_spin + 1]
                        + intensity_spin_1_derivatives[input_spin - 1]
                    ),  # d/dtheta I
                    power=-1,
                    shape_car=shape_car,
                )
            )[mask_bool]
        )

    else:
        logger.info("Using provided spherical derivatives")
        assert "theta_theta" in spherical_derivatives, (
            "The provided spherical_derivatives dictionnary must contain the 'theta_theta' key for the second derivative with respect to theta"
        )
        assert "phi_phi" in spherical_derivatives, (
            "The provided spherical_derivatives dictionnary must contain the 'phi_phi' key for the second derivative with respect to phi"
        )

        logger.info("Computing central term ...")
        if shape_car is not None:
            for spin in spherical_derivatives:
                if spherical_derivatives[spin].shape != np.prod(shape_car):
                    raise ValueError(
                        f"The provided spherical_derivatives for spin {spin} have a shape {spherical_derivatives[spin].shape} that is not compatible with the expected shape of the flattened CAR maps {np.prod(shape_car)}"
                    )

        central_term = (
            spherical_derivatives["theta_theta"][mask_bool]
            + spherical_derivatives["phi_phi"][mask_bool]
        )

    return central_term


def _build_central_term_beamwidth_leakage_covariant(
        intensity_sky_map: np.ndarray | enmap.ndmap,
        lmax: int | None = None,
        mask: np.ndarray | enmap.ndmap | None = None,
        spherical_derivatives: dict[str, np.ndarray] | None = None,
        shape_car: tuple[int, int] | None = None,
        shape_fullsky_car: tuple[int, int] | None = None
    ) -> np.ndarray | enmap.ndmap:
    """
    Build the central term of the beamwidth leakage maps from T, corresponding
    to a partial Laplacian applied to the intensity sky map 
    $$\nabla I$$

    Parameters
    ----------
    intensity_sky_map: np.ndarray | enmap.ndmap
        Intensity sky map already convolved with Gaussian circularly-symmetric beam 
    lmax: int (optional)
        Maximum multipole for the computation of the spin derivatives of the 
        intensity sky map (if spherical_derivatives is not provided)
    mask: np.ndarray | enmap.ndmap (optional)
        Mask to apply to the maps, of the same dimension as the intensity_sky_map map
        If output maps will be flattened and only containing the pixels where the mask is not zero
        If None, the output maps will be of the same shape as the input intensity_sky_map map
    spherical_derivatives: dict (optional)
        Dictionary containing the spherical derivatives of the intensity sky map, 
        must contain keys being 'theta_theta' and 'phi_phi' for the derivatives 
        with respect to theta and phi respectively (including the factor of 1/sin theta)
        If not provided, the spherical derivatives will be re-computed from the 
        provided intensity_sky_map map.
    shape_car: tuple (optional)
        Shape of the cut masked CAR maps if the provided intensity_sky_map map is in 
        CAR pixelization, needed to compute the spherical derivatives if not provided
    shape_fullsky_car:
        Shape of the full sky CAR maps if the provided intensity_sky_map map is in 
        CAR pixelization, needed to compute the spherical derivatives if not provided

    Returns
    -------
    central_term: np.ndarray | enmap.ndmap
        Central term of the beamwidth leakage maps, of shape (npix,) where npix is
        the number of pixels in the output maps (after masking if mask is provided)


    """

    if mask is None:
        mask_bool = ...
    else:
        mask_bool = ..., mask != 0

    if spherical_derivatives is None:
        logger.info("Computing spherical derivatives from the temperature map")

        if type(intensity_sky_map) == np.ndarray:
            # HEALPIX pixelization expected
            assert intensity_sky_map.ndim == 1, 'The intensity_sky_map map must be a 1D array compatible with a full sky healpy map'
            assert np.log(np.sqrt(intensity_sky_map.size/12)) / np.log(2) % 1 == 0, 'The intensity_sky_map map dimension must be compatible with a full sky healpy map'
            shape_car = None
            take_box_function = lambda x: x
        elif type(intensity_sky_map) == enmap.ndmap:
            # CAR pixelization expected
            assert shape_car is not None, (
                "The shape_car must be provided if the intensity map is provided as enmap.ndmap"
            )

            if shape_fullsky_car is None:
                shape_fullsky_car = intensity_sky_map.shape if intensity_sky_map.ndim == 2 else None
            assert shape_fullsky_car is not None

            assert type(mask) == enmap.ndmap, (
                "The provided mask must be of type ndmap if the intensity map is as well provided with this type"
            )
            box_coordinates = mask.reshape(shape_car).corners()

            take_box_function = lambda x: (
                x.reshape(shape_fullsky_car).submap(box_coordinates).ravel()
            )

        else:
            raise ValueError("The intensity_sky_map map must be either a 1D array compatible with a full sky healpy map or a 2D array compatible with a CAR array")

        alms_I = map2alm_anypix(
            intensity_sky_map,
            spin=0,
            lmax=lmax, 
            niter=10,
            shape_car=shape_fullsky_car
        )

        input_spin = 0
        intensity_spin_2_derivatives = get_second_spin_derivative(
            -np.vstack([alms_I, np.zeros_like(alms_I)]),
            shape_pixels_output=(intensity_sky_map.size,),
            input_spin=input_spin,
        )

        central_term = (
            take_box_function(
                intensity_spin_2_derivatives["+1-1"],
            )[mask_bool]
        )

    else:
        # raise NotImplementedError("The use of provided spherical derivatives is not yet implemented for the v2 of the central term computation")
        logger.info("Using provided spherical derivatives")
        assert "theta_theta" in spherical_derivatives, (
            "The provided spherical_derivatives dictionnary must contain the 'theta_theta' key for the second derivative with respect to theta"
        )
        assert "phi_phi" in spherical_derivatives, (
            "The provided spherical_derivatives dictionnary must contain the 'phi_phi' key for the second derivative with respect to phi"
        )

        logger.info("Computing central term ...")
        if shape_car is not None:
            for spin in spherical_derivatives:
                if spherical_derivatives[spin].shape != np.prod(shape_car):
                    raise ValueError(
                        f"The provided spherical_derivatives for spin {spin} have a shape {spherical_derivatives[spin].shape} that is not compatible with the expected shape of the flattened CAR maps {np.prod(shape_car)}"
                    )

        central_term = (
            spherical_derivatives["theta_theta"][mask_bool]
            + spherical_derivatives["phi_phi"][mask_bool]
            + multiply_tan_theta_power(
                spherical_derivatives["theta"][mask_bool],
                power=-1,
                shape_car=shape_car,
            )
        )

    return central_term


def create_beamwidth_mismatch_spin_leakage_map(
        intensity_sky_map: np.ndarray | enmap.ndmap, 
        delta_sigma: np.ndarray | float,
        sigma_fwhm: float,
        lmax: int | None = None,
        mask: np.ndarray | enmap.ndmap | None = None,
        spherical_derivatives: dict[str, np.ndarray] | None = None,
        shape_car: tuple[int, int] | None = None,
        shape_fullsky_car: tuple[int, int] | None = None,
        central_function_to_use: callable = _build_central_term_beamwidth_leakage
    ) -> Spin_maps:
    """
    Get the differential beamwidth maps for a given intensity sky map and 
    differential beamwidth parameters using BICEP templates as described in the 
    formalism described in BICEP2 III: INSTRUMENTAL SYSTEMATICS, arXiv:1502.00608, 
    with the derivatives being computed directly from the spherical derivatives of 
    the provided intensity sky map. 

    The x and y directions are assumed to be respectively along -theta and -phi
    at a rest position of the detector, and rotated when scanned.

    Parameters
    ----------
    intensity_sky_map: np.ndarray
        Intensity sky map already convolved with Gaussian circularly-symmetric 
        beam
    delta_sigma: np.ndarray | float
        Angular fwhm mismatch for each detector in radians
    sigma_fwhm: float
        Full width at half maximum of the beam in arcmin, assumed to have been used to compute 
        the circularly-symmetric beam smoothing the intensity_sky_map map, and around which the 
        Taylor expansion of the beamwidth mismatch is performed in the BICEP formalism. 
    lmax: int (optional)
        Maximum multipole for the computation of the spin derivatives of the 
        intensity sky map if spherical_derivatives is not provided
    mask: np.ndarray (optional)
        Mask to apply to the maps, of the same dimension as the intensity_sky_map map
        If output maps will be flattened and only containing the pixels where the mask is not zero 
        If None, the output maps will be of the same shape as the input intensity_sky_map map
    spherical_derivatives: dict (optional)
        Dictionary containing the spherical derivatives of the intensity sky map, 
        must contain keys being 'theta' and 'phi' for the derivatives with respect 
        to theta and phi respectively (including the factor of 1/sin theta)
        If not provided, the spherical derivatives will be re-computed from the 
        provided intensity_sky_map map.
    shape_car: tuple (optional)
        Shape of the cut masked CAR maps if the provided intensity_sky_map map is 
        in CAR pixelization
    shape_fullsky_car: tuple (optional)
        Shape of the full sky CAR maps if the provided intensity_sky_map map is 
        in CAR pixelization, needed to compute the spherical derivatives

    Returns
    -------
    beamwidth_leakage_spin_maps: dictionary 
        Dictionary of beamwidth leakage maps, each of shape (npix,), with keys 
        being spin=0

    Note
    ----
    Only the temperature leakage is considered here, the polarization leakage
    is not implemented.
    """

    delta_sigma = np.asarray(delta_sigma)

    assert np.array(delta_sigma).ndim == 1, (
        "The dimension of the delta_sigma must be (n_det,)"
    )

    sigma_cs = np.asarray(sigma_fwhm) / ((8 * np.log(2)) ** 0.5) * np.pi / (180 * 60)
    # convert from FWHM to sigma_cs, in radians

    central_term = central_function_to_use(
        intensity_sky_map,
        lmax=lmax,
        mask=mask,
        spherical_derivatives=spherical_derivatives,
        shape_car=shape_car,
        shape_fullsky_car=shape_fullsky_car,
    )

    beamwidth_leakage_spin_maps = Spin_maps()

    # Spin 0
    beamwidth_leakage_spin_maps[0] = contract(
        "d,p->dp", sigma_cs * delta_sigma, central_term
    )

    return beamwidth_leakage_spin_maps

def create_dict_template_beamwidth_mismatch(
        intensity_sky_map: np.ndarray | enmap.ndmap, 
        delta_sigma: np.ndarray | float,
        sigma_fwhm: float,
        lmax: int | None = None,
        mask: np.ndarray | enmap.ndmap | None = None,
        spherical_derivatives: dict[str, np.ndarray] | None = None,
        shape_car: tuple[int, int] | None = None,
        shape_fullsky_car: tuple[int, int] | None = None,
        central_function_to_use: callable = _build_central_term_beamwidth_leakage
    ) -> tuple[dict[int, np.ndarray], Spin_maps]:
    """
    Get the differential beamwidth maps for a given intensity sky map and 
    differential beamwidth parameters using BICEP templates as described in the 
    formalism described in BICEP2 III: INSTRUMENTAL SYSTEMATICS, arXiv:1502.00608, 
    with the derivatives being computed directly from the spherical derivatives of 
    the provided intensity sky map. 

    The x and y directions are assumed to be respectively along -theta and -phi
    at a rest position of the detector, and rotated when scanned. 

    Parameters
    ----------
    intensity_sky_map: np.ndarray | enmap.ndmap
        Intensity sky map already convolved with Gaussian circularly-symmetric 
        beam
    delta_sigma: np.ndarray | float
        Angular fwhm mismatch for each detector in radians 
    sigma_fwhm: float
        Full width at half maximum of the beam in arcmin, assumed to have been used to compute 
        the circularly-symmetric beam smoothing the intensity_sky_map map, and around which the 
        Taylor expansion of the beamwidth mismatch is performed in the BICEP formalism. 
    lmax: int (optional)
        Maximum multipole for the computation of the spin derivatives of the 
        intensity sky map if spherical_derivatives is not provided
    mask: np.ndarray | enmap.ndmap (optional)
        Mask to apply to the maps, of the same dimension as the intensity_sky_map map
        If output maps will be flattened and only containing the pixels where 
        the mask is not zero 
    spherical_derivatives: dict (optional)
        Dictionary containing the spherical derivatives of the intensity sky map, 
        must contain keys being 'theta' and 'phi' for the derivatives with respect 
        to theta and phi respectively (including the factor of 1/sin theta)
        If not provided, the spherical derivatives will be re-computed from the 
        provided intensity_sky_map map.
    shape_car: tuple (optional)
        Shape of the cut masked CAR maps if the provided intensity_sky_map map is 
        in CAR pixelization
    shape_fullsky_car: tuple (optional)
        Shape of the full sky CAR maps if the provided intensity_sky_map map is 
        in CAR pixelization, needed to compute the spherical derivatives

    Returns
    -------
    parameter_systematics: dictionary 
        Dictionary of beamwidth leakage systematics parameter with key being spin=0
    beamwidth_leakage_spin_maps: dictionary
        Spin_maps instance of beamwidth leakage maps, each of shape (npix,), with key
        being spin=0

    Note
    ----
    Only the temperature leakage is considered here, the polarization leakage 
    is not implemented. 
    """

    delta_sigma = np.asarray(delta_sigma)

    assert np.array(delta_sigma).ndim == 1, 'The dimension of the delta_sigma must be (n_det,)'

    sigma_cs = np.asarray(sigma_fwhm) / ((8 * np.log(2)) ** 0.5) * np.pi/(180*60)  
    # convert from FWHM to sigma_cs, in radians

    beamwidth_leakage_spin_maps = Spin_maps()
    beamwidth_leakage_spin_maps[0] = central_function_to_use(
        intensity_sky_map,
        lmax=lmax,
        mask=mask,
        spherical_derivatives=spherical_derivatives,
        shape_car=shape_car,
        shape_fullsky_car=shape_fullsky_car
    ).squeeze()

    parameter_systematics = {0: sigma_cs * delta_sigma}

    return parameter_systematics, beamwidth_leakage_spin_maps
