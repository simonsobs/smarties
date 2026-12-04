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
    get_second_spherical_derivatives_from_spin_derivatives,
    get_second_spin_derivative,
    multiply_tan_theta_power,
)
from smarties.hn import Spin_maps
from smarties.utils.harmonics import map2alm_anypix
from smarties.utils.tools import convert_ellipticities_conventions, get_rotation_matrix

logger = logging.getLogger(__name__)

__all__ = [
    'get_differential_ellipticity',
    'get_differential_ellipticity_no_calibration',
    'create_dict_template_differential_ellipticity'
]

def _build_central_term_differential_ellipticity_BICEP(
        intensity_sky_map: np.ndarray | enmap.ndmap,
        lmax: int | None = None,
        mask: np.ndarray | enmap.ndmap | None = None,
        spherical_derivatives: dict[str, np.ndarray] | None = None,
        shape_car: tuple[int, int] | None = None,
        shape_fullsky_car: tuple[int, int] | None = None
    ) -> np.ndarray | enmap.ndmap:
    """
    Get the central term of the differential ellipticity maps for a given intensity sky map,
    defined by:
    central_term = (1/sin^2(theta) d^2 I / d phi^2 - d^2 I / d theta^2) - i * (cot(theta)/sin(theta) dI/dphi - 2/sin(theta) d^2 I / d theta d phi)
                 = -(eth_bar eth_bar I - cot(theta) eth_bar I)

    where the derivatives are computed from the spherical derivatives of the provided intensity sky map,
    and which is independent of the ellipticity parameters, and can be used to compute the differential ellipticity maps for any set of ellipticity parameters.
    
    Parameters
    ----------
    intensity_sky_map: np.ndarray | enmap.ndmap
        Full sky intensity sky map assumed to be already convolved with Gaussian 
        circularly-symmetric beam of the parameter sigma_FWHP, the output maps 
        will have the same dimension
    lmax: int (optional)
        Maximum multipole for the computation of the spin derivatives of the intensity sky map
    mask: np.ndarray (optional)
        Mask to define the area of the sky to compute the differential systematics maps.
        If None, the full sky is used.
    spherical_derivatives: dict (optional)
        Dictionary of the spherical derivatives of the intensity sky map, 
        with keys 'phi_phi', 'theta_phi', 'theta_theta' for the second derivatives, 
        and 'phi' for the first derivative with respect to phi, including the 
        factor 1/sin^2(theta) for the derivatives with respect to phi. If not 
        provided, the spherical derivatives will be computed from the intensity 
        sky map using the spin-derivative formalism. If provided, they will be 
        used directly to compute the differential ellipticity maps, which can 
        save time if multiple systematics maps are computed from the same intensity sky map.
    shape_car: tuple[int, int], optional
        Shape of the output CAR map, if the intensity_sky_map is provided as an enmap.ndmap.
    shape_fullsky_car: tuple[int, int], optional
        Shape of the full sky CAR map, if the intensity_sky_map is provided as an enmap.ndmap.

    Returns
    -------
    differential_ellipticity_spin_maps: dictionary
        Dictionary of differential ellipticity maps, each of shape (n_det,npix),
        with keys being spin=0, 2, -2

    Notes
    -----
    Currently, the input intensity_sky_map map is assumed to be a full sky map, 
    i.e. it must have a dimension of 12 * nside^2 or the full sky car dimension, 
    and smoothed with the circularly-symmetric beam defined by the sigma_fwhm parameter. 
    """

    if mask is None:
        mask_bool = ...
    else:
        mask_bool = ..., mask != 0
    
    take_box_function = lambda x: x#[mask_bool]

    
    if spherical_derivatives is None:
        logger.info("Computing spherical derivatives from the temperature map")

        if type(intensity_sky_map) == np.ndarray:
            # HEALPIX pixelization expected
            assert intensity_sky_map.ndim == 1, 'The intensity_sky_map map must be a 1D array compatible with a full sky healpy map'
            assert np.log(np.sqrt(intensity_sky_map.size/12)) / np.log(2) % 1 == 0, 'The intensity_sky_map map dimension must be compatible with a full sky healpy map'
            shape_car = None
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
            )  # [mask_bool]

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
        intensity_spin_1_derivatives = get_first_spin_derivative(
            -np.vstack([alms_I, np.zeros_like(alms_I)]),
            shape_pixels_output=(intensity_sky_map.size,),
            input_spin=input_spin,
        )
        intensity_spin_2_derivatives = get_second_spin_derivative(
            -np.vstack([alms_I, np.zeros_like(alms_I)]),
            shape_pixels_output=(intensity_sky_map.size,),
            input_spin=input_spin,
        )

        central_term = take_box_function(
            -(
                intensity_spin_2_derivatives[input_spin - 2]
                - multiply_tan_theta_power(
                    intensity_spin_1_derivatives[input_spin - 1],
                    power=-1,
                    shape_car=shape_car,
                )
            )
        )[mask_bool]

    else:
        logger.info("Using provided spherical derivatives")
        assert "phi_phi" in spherical_derivatives, (
            "The provided spherical_derivatives dictionnary must contain the 'phi_phi' key for the second derivative with respect to phi (including factor 1/sin^2(theta))"
        )
        assert "theta_phi" in spherical_derivatives, (
            "The provided spherical_derivatives dictionnary must contain the 'theta_phi' key for the second derivative with respect to theta and phi"
        )
        assert "theta_theta" in spherical_derivatives, (
            "The provided spherical_derivatives dictionnary must contain the 'theta_theta' key for the second derivative with respect to theta"
        )
        assert "phi" in spherical_derivatives, (
            "The provided spherical_derivatives dictionnary must contain the 'phi' key for the first derivative with respect to phi"
        )

        logger.info("Computing central term ...")
        for spin in spherical_derivatives:
            if spherical_derivatives[spin].shape != np.prod(shape_car):
                spherical_derivatives[spin] = take_box_function(
                    spherical_derivatives[spin]
                )

        central_term = (
            spherical_derivatives['phi_phi'][mask_bool] 
            - spherical_derivatives['theta_theta'][mask_bool]
        ) - 1j*(multiply_tan_theta_power(
                spherical_derivatives['phi'],
                power=-1,
                shape_car=shape_car
            )[mask_bool]  
            - 2 * spherical_derivatives['theta_phi'][mask_bool] 
        )

    return central_term


def _build_central_term_differential_ellipticity_covariant(
        intensity_sky_map: np.ndarray | enmap.ndmap,
        lmax: int | None = None,
        mask: np.ndarray | enmap.ndmap | None = None,
        spherical_derivatives: dict[str, np.ndarray] | None = None,
        shape_car: tuple[int, int] | None = None,
        shape_fullsky_car: tuple[int, int] | None = None
    ) -> np.ndarray | enmap.ndmap:
    """
    Get the central term of the differential ellipticity maps for a given intensity sky map,
    defined by:
    central_term = -(eth_bar eth_bar I )

    where the derivatives are computed from the spherical derivatives of the provided intensity sky map,
    and which is independent of the ellipticity parameters, and can be used to compute the differential ellipticity maps for any set of ellipticity parameters.
    
    Parameters
    ----------
    intensity_sky_map: np.ndarray | enmap.ndmap
        Full sky intensity sky map assumed to be already convolved with Gaussian 
        circularly-symmetric beam of the parameter sigma_FWHP, the output maps 
        will have the same dimension
    lmax: int (optional)
        Maximum multipole for the computation of the spin derivatives of the intensity sky map
    mask: np.ndarray (optional)
        Mask to define the area of the sky to compute the differential systematics maps.
        If None, the full sky is used.
    spherical_derivatives: dict (optional)
        Dictionary of the spherical derivatives of the intensity sky map, 
        with keys 'phi_phi', 'theta_phi', 'theta_theta' for the second derivatives, 
        and 'phi' for the first derivative with respect to phi, including the 
        factor 1/sin^2(theta) for the derivatives with respect to phi. If not 
        provided, the spherical derivatives will be computed from the intensity 
        sky map using the spin-derivative formalism. If provided, they will be 
        used directly to compute the differential ellipticity maps, which can 
        save time if multiple systematics maps are computed from the same intensity sky map.
    shape_car: tuple[int, int], optional
        Shape of the output CAR map, if the intensity_sky_map is provided as an enmap.ndmap.
    shape_fullsky_car: tuple[int, int], optional
        Shape of the full sky CAR map, if the intensity_sky_map is provided as an enmap.ndmap.

    Returns
    -------
    differential_ellipticity_spin_maps: dictionary
        Dictionary of differential ellipticity maps, each of shape (n_det,npix),
        with keys being spin=0, 2, -2

    Notes
    -----
    Currently, the input intensity_sky_map map is assumed to be a full sky map, 
    i.e. it must have a dimension of 12 * nside^2 or the full sky car dimension, 
    and smoothed with the circularly-symmetric beam defined by the sigma_fwhm parameter. 
    """

    if mask is None:
        mask_bool = ...
    else:
        mask_bool = ..., mask != 0
    
    take_box_function = lambda x: x#[mask_bool]

    
    if spherical_derivatives is None:
        logger.info("Computing spherical derivatives from the temperature map")

        if type(intensity_sky_map) == np.ndarray:
            # HEALPIX pixelization expected
            assert intensity_sky_map.ndim == 1, 'The intensity_sky_map map must be a 1D array compatible with a full sky healpy map'
            assert np.log(np.sqrt(intensity_sky_map.size/12)) / np.log(2) % 1 == 0, 'The intensity_sky_map map dimension must be compatible with a full sky healpy map'
            shape_car = None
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
            )  # [mask_bool]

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

        central_term = take_box_function(
            -(
                intensity_spin_2_derivatives[input_spin - 2]
            )
        )[mask_bool]

    else:
        # raise NotImplementedError("The use of provided spherical derivatives is not yet implemented for the v2 of the central term computation")
        logger.info("Using provided spherical derivatives")
        assert "phi_phi" in spherical_derivatives, (
            "The provided spherical_derivatives dictionnary must contain the 'phi_phi' key for the second derivative with respect to phi (including factor 1/sin^2(theta))"
        )
        assert "theta_phi" in spherical_derivatives, (
            "The provided spherical_derivatives dictionnary must contain the 'theta_phi' key for the second derivative with respect to theta and phi"
        )
        assert "theta_theta" in spherical_derivatives, (
            "The provided spherical_derivatives dictionnary must contain the 'theta_theta' key for the second derivative with respect to theta"
        )
        assert "phi" in spherical_derivatives, (
            "The provided spherical_derivatives dictionnary must contain the 'phi' key for the first derivative with respect to phi"
        )

        logger.info("Computing central term ...")
        for spin in spherical_derivatives:
            if spherical_derivatives[spin].shape != np.prod(shape_car):
                spherical_derivatives[spin] = take_box_function(
                    spherical_derivatives[spin]
                )

        central_term = (
            spherical_derivatives['phi_phi'][mask_bool] 
            - spherical_derivatives['theta_theta'][mask_bool]
        ) - 2 * 1j*(multiply_tan_theta_power(
                spherical_derivatives['phi'],
                power=-1,
                shape_car=shape_car
            )[mask_bool]  
            - spherical_derivatives['theta_phi'][mask_bool] 
        ) + multiply_tan_theta_power(
                spherical_derivatives['theta'],
                power=-1,
                shape_car=shape_car
            )[mask_bool]
    return central_term


def get_differential_ellipticity(
        intensity_sky_map: np.ndarray | enmap.ndmap,
        ellipticity_parameters_dict: dict[str, float],
        sigma_fwhm: np.ndarray | float,
        lmax: int | None = None,
        mask: np.ndarray | enmap.ndmap | None = None,
        spherical_derivatives: dict[str, np.ndarray] | None = None,
        shape_car: tuple[int, int] | None = None,
        shape_fullsky_car: tuple[int, int] | None = None,
        central_function_to_use: callable = _build_central_term_differential_ellipticity_BICEP
    ) -> Spin_maps:
    """
    Get the differential ellipticity maps for a given intensity sky map and 
    ellipticity parameters using BICEP templates as described in the formalism 
    described in BICEP2 III: INSTRUMENTAL SYSTEMATICS, arXiv:1502.00608, with 
    the derivatives being computed directly from the spherical derivatives of 
    the provided intensity sky map. 
    
    Parameters
    ----------
    intensity_sky_map: np.ndarray | enmap.ndmap
        Full sky intensity sky map assumed to be already convolved with Gaussian 
        circularly-symmetric beam of the parameter sigma_FWHP, the output maps 
        will have the same dimension
    ellipticity_parameters_dict: dict
        Dictionary of the ellipticity parameters provided for each detector, see
        must contain keys 'ellipticity_parameter_convention', see the function
        `convert_ellipticities_conventions` in `tools.py` for more details
    sigma_fwhm: np.ndarray | float
        Full width at half maximum of the beam in arcmin, provided for each detector
        or as a float, assumed to have been used to compute the circularly-symmetric 
        beam smoothing the intensity_sky_map map, and around which the Taylor expansion 
        of the beam ellipticity is performed in the BICEP formalism
    lmax: int (optional)
        Maximum multipole for the computation of the spin derivatives of the intensity sky map
    mask: np.ndarray (optional)
        Mask to define the area of the sky to compute the differential systematics maps. 
        If None, the full sky is used.
    spherical_derivatives: dict (optional)
        Dictionary of the spherical derivatives of the intensity sky map, 
        with keys 'phi_phi', 'theta_phi', 'theta_theta' for the second derivatives, 
        and 'phi' for the first derivative with respect to phi, including the 
        factor 1/sin^2(theta) for the derivatives with respect to phi. If not 
        provided, the spherical derivatives will be computed from the intensity 
        sky map using the spin-derivative formalism. If provided, they will be 
        used directly to compute the differential ellipticity maps, which can 
        save time if multiple systematics maps are computed from the same intensity sky map.
    shape_car: tuple[int, int], optional
        Shape of the output CAR map, if the intensity_sky_map is provided as an enmap.ndmap.
    shape_fullsky_car: tuple[int, int], optional
        Shape of the full sky CAR map, if the intensity_sky_map is provided as an enmap.ndmap.

    Returns
    -------
    differential_ellipticity_spin_maps: dictionary 
        Dictionary of differential ellipticity maps, each of shape (n_det,npix), 
        with keys being spin=0, 2, -2 

    Notes
    -----
    Currently, the input intensity_sky_map map is assumed to be a full sky map, 
    i.e. it must have a dimension of 12 * nside^2 or the full sky car dimension, 
    and smoothed with the circularly-symmetric beam defined by the sigma_fwhm parameter. 
    """

    assert 'ellipticity_parameter_convention' in ellipticity_parameters_dict or ('dp' in ellipticity_parameters_dict and 'dc' in ellipticity_parameters_dict), "The provided ellipticity_parameters_dict must contain the 'ellipticity_parameter_convention' key to specify the ellipticity parameter convention used to compute the dp and dc parameters"
    if 'ellipticity_parameter_convention' not in ellipticity_parameters_dict:
        ellipticity_parameters_dict['ellipticity_parameter_convention'] = 'Plus-Cross ellipticity'

    p_c_parameters_dict = convert_ellipticities_conventions(
        ellipticity_parameters_dict,
        sigma_fwhm=sigma_fwhm,
        input_ellipticity_convention=ellipticity_parameters_dict['ellipticity_parameter_convention'],
        output_ellipticity_convention='Plus-Cross ellipticity',
    )

    parameter_p = p_c_parameters_dict['dp']
    parameter_c = p_c_parameters_dict['dc']
    assert parameter_p.ndim == 1, 'The parameter p provided must have shape (n_det)'
    assert parameter_c.ndim == 1, 'The parameter c provided must have shape (n_det)'
    assert parameter_p.shape == parameter_c.shape, 'The parameter p and c provided must have the same shape'

    sigma_cs = np.asarray(sigma_fwhm) / ((8 * np.log(2)) ** 0.5) * np.pi/(180*60)  # convert from FWHM to sigma_cs, in radians

    central_term = central_function_to_use(
        intensity_sky_map,
        lmax=lmax,
        mask=mask,
        spherical_derivatives=spherical_derivatives,
        shape_car=shape_car,
        shape_fullsky_car=shape_fullsky_car
    )

    differential_ellipticity_spin_maps = Spin_maps()

    # Spin -2
    logger.info("Computing spin -2 differential ellipticity map ...")

    differential_ellipticity_spin_maps[-2] = contract(
        "d,...->d...",
        sigma_cs**2 / 2 * (parameter_p - 1j * parameter_c),
        central_term,
        memory_limit="max_input",
    )

    # Spin 2
    logger.info("Computing spin 2 differential ellipticity map ...")
    differential_ellipticity_spin_maps[2] = np.conj(
        differential_ellipticity_spin_maps[-2]
    )

    differential_ellipticity_spin_maps[0] = np.zeros_like(
        differential_ellipticity_spin_maps[-2]
    )

    if type(intensity_sky_map) == enmap.ndmap:
        for spin in differential_ellipticity_spin_maps.spins:
            differential_ellipticity_spin_maps[spin] = enmap.ndmap(
                differential_ellipticity_spin_maps[spin],
                wcs=intensity_sky_map.wcs
            )
    else:
        for spin in differential_ellipticity_spin_maps.spins:
            differential_ellipticity_spin_maps[spin] = (
                differential_ellipticity_spin_maps[spin].squeeze()
            )

    return differential_ellipticity_spin_maps

def create_dict_template_differential_ellipticity(
        intensity_sky_map: np.ndarray | enmap.ndmap,
        ellipticity_parameters_dict: dict[str, float],
        sigma_fwhm: np.ndarray | float,
        lmax: int | None = None,
        mask: np.ndarray | enmap.ndmap | None = None,
        spherical_derivatives: dict[str, np.ndarray] | None = None,
        shape_car: tuple[int, int] | None = None,
        shape_fullsky_car: tuple[int, int] | None = None,
        central_function_to_use: callable = _build_central_term_differential_ellipticity_BICEP
    ) -> tuple[dict[int, np.ndarray], Spin_maps]:
    """
    Get the differential ellipticity maps for a given intensity sky map and 
    ellipticity parameters using BICEP templates as described in the formalism 
    described in BICEP2 III: INSTRUMENTAL SYSTEMATICS, arXiv:1502.00608, with 
    the derivatives being computed directly from the spherical derivatives of 
    the provided intensity sky map. 
    
    Parameters
    ----------
    intensity_sky_map: np.ndarray | enmap.ndmap
        Full sky intensity sky map assumed to be already convolved with Gaussian 
        circularly-symmetric beam of the parameter sigma_FWHP, the output maps 
        will have the same dimension
    ellipticity_parameters_dict: dict
        Dictionary of the ellipticity parameters provided for each detector, see
        must contain keys 'ellipticity_parameter_convention', see the function
        `convert_ellipticities_conventions` in `tools.py` for more details
    sigma_fwhm: np.ndarray | float
        Full width at half maximum of the beam in arcmin, provided for each detector
        or as a float, assumed to have been used to compute the circularly-symmetric 
        beam smoothing the intensity_sky_map map, and around which the Taylor expansion 
        of the beam ellipticity is performed in the BICEP formalism
    lmax: int (optional)
        Maximum multipole for the computation of the spin derivatives of the intensity sky map
    mask: np.ndarray (optional)
        Mask to define the area of the sky to compute the differential systematics maps.
        If None, the full sky is used.
    spherical_derivatives: dict (optional)
        Dictionary of the spherical derivatives of the intensity sky map, 
        with keys 'phi_phi', 'theta_phi', 'theta_theta' for the second derivatives, 
        and 'phi' for the first derivative with respect to phi, including the 
        factor 1/sin^2(theta) for the derivatives with respect to phi. If not 
        provided, the spherical derivatives will be computed from the intensity 
        sky map using the spin-derivative formalism. If provided, they will be 
        used directly to compute the differential ellipticity maps, which can 
        save time if multiple systematics maps are computed from the same intensity sky map.
    shape_car: tuple[int, int], optional
        Shape of the output CAR map, if the intensity_sky_map is provided as an enmap.ndmap.
    shape_fullsky_car: tuple[int, int], optional
        Shape of the full sky CAR map, if the intensity_sky_map is provided as an enmap.ndmap.

    Returns
    -------
    differential_ellipticity_spin_maps: dictionary 
        Dictionary of differential ellipticity maps, each of shape (n_det,npix), 
        with keys being spin=0, 2, -2 

    Notes
    -----
    Currently, the input intensity_sky_map map is assumed to be a full sky map, 
    i.e. it must have a dimension of 12 * nside^2 or the full sky car dimension, 
    and smoothed with the circularly-symmetric beam defined by the sigma_fwhm parameter. 
    """

    assert 'ellipticity_parameter_convention' in ellipticity_parameters_dict or ('dp' in ellipticity_parameters_dict and 'dc' in ellipticity_parameters_dict), "The provided ellipticity_parameters_dict must contain the 'ellipticity_parameter_convention' key to specify the ellipticity parameter convention used to compute the dp and dc parameters"
    if 'ellipticity_parameter_convention' not in ellipticity_parameters_dict:
        ellipticity_parameters_dict['ellipticity_parameter_convention'] = 'Plus-Cross ellipticity'

    p_c_parameters_dict = convert_ellipticities_conventions(
        ellipticity_parameters_dict,
        sigma_fwhm=sigma_fwhm,
        input_ellipticity_convention=ellipticity_parameters_dict[
            "ellipticity_parameter_convention"
        ],
        output_ellipticity_convention="Plus-Cross ellipticity",
    )

    parameter_p = p_c_parameters_dict['dp']
    parameter_c = p_c_parameters_dict['dc']
    assert parameter_p.ndim == 1, 'The parameter p provided must have shape (n_det)'
    assert parameter_c.ndim == 1, 'The parameter c provided must have shape (n_det)'
    assert parameter_p.shape == parameter_c.shape, 'The parameter p and c provided must have the same shape'

    sigma_cs = np.asarray(sigma_fwhm) / ((8 * np.log(2)) ** 0.5) * np.pi/(180*60)  # convert from FWHM to sigma_cs, in radians

    central_term = central_function_to_use(
        intensity_sky_map,
        lmax=lmax,
        mask=mask,
        spherical_derivatives=spherical_derivatives,
        shape_car=shape_car,
        shape_fullsky_car=shape_fullsky_car
    )

    differential_ellipticity_spin_maps = Spin_maps()

    differential_ellipticity_spin_maps[-2] = central_term
    differential_ellipticity_spin_maps[2] = np.conj(central_term)


    parameter_systematics = {-2: sigma_cs**2 *(parameter_p - 1j * parameter_c) / 2.}
    parameter_systematics[2] = np.conj(parameter_systematics[-2])

    if type(intensity_sky_map) == enmap.ndmap:
        for spin in differential_ellipticity_spin_maps.spins:
            differential_ellipticity_spin_maps[spin] = enmap.ndmap(
                differential_ellipticity_spin_maps[spin],
                wcs=intensity_sky_map.wcs
            )
    # else:
    for spin in differential_ellipticity_spin_maps.spins:
        differential_ellipticity_spin_maps[spin] = differential_ellipticity_spin_maps[spin].squeeze()

    return parameter_systematics, differential_ellipticity_spin_maps


def get_differential_ellipticity_no_calibration(
        intensity_sky_map: np.ndarray | enmap.ndmap,
        ellipticity_parameters_dict: dict[str, float],
        sigma_fwhm: np.ndarray | float,
        lmax: int | None = None,
        mask: np.ndarray | enmap.ndmap | None = None,
        spherical_derivatives: dict[str, np.ndarray] | None = None,
        shape_car: tuple[int, int] | None = None,
        shape_fullsky_car: tuple[int, int] | None = None,
        single_precision: bool = False,
    ) -> Spin_maps:
    """
    Get the differential ellipticity maps for a given intensity sky map and ellipticity parameters 
    as described in the formalism describe in arXiv:2011.13910, with output spins 0, 2, -2,
    following a different approach than the BICEP formalism.
    
    Parameters
    ----------
    intensity_sky_map: np.ndarray | enmap.ndmap
        Full sky intensity sky map already convolved with Gaussian circularly-symmetric beam (as assumed in the formalism), the output maps will have the same dimension
    ellipticity_parameters_dict: dict[str, float]
        Dictionary containing the ellipticity parameters for each detector, must contain keys 'ellipticity_parameter_convention', see the function `convert_ellipticities_conventions` in `tools.py` for more details
    sigma_fwhm: np.ndarray
        Full width at half maximum of the beam in arcmin, for each detector
    lmax: int
        Maximum multipole for the computation of the spin derivatives of the intensity sky map
    mask: np.ndarray | enmap.ndmap, optional
        Mask defining the area of the sky to output the computation of the differential systematics maps. If None, the full sky is used.
    spherical_derivatives: dict[str, np.ndarray], optional
        Dictionary of the spherical derivatives of the intensity sky map, with keys 'phi_phi', 'theta_phi', 'theta_theta' for the second derivatives, and 'phi' for the first derivative with respect to phi, including the factor 1/sin^2(theta) for the derivatives with respect to phi. If not provided, the spherical derivatives will be computed from the intensity sky map using the spin-derivative formalism. 
    shape_car: tuple[int, int], optional
        Shape of the output CAR map, if the intensity_sky_map is provided as an enmap.ndmap.
    shape_fullsky_car: tuple[int, int], optional
        Shape of the full sky CAR map, if the intensity_sky_map is provided as an enmap.ndmap.
    single_precision: bool, optional
        If True, the output maps will be in single precision (np.complex64), otherwise they will be in double precision (np.complex128). Default is False.

    Returns
    -------
    differential_ellipticity_spin_maps: dictionary
        Dictionary of differential ellipticity maps, each of shape (n_det,npix), with keys being spin=0, 2, -2

    Notes
    -----
    Currently, the input intensity_sky_map map is assumed to be a full sky map, i.e. it must have a dimension of 12 * nside^2, where nside is the HEALPix nside parameter, and smooth with the circularly-symmetric beam defined by the sigma_fwhm parameter. 
    """

    dtype = np.complex64 if single_precision else np.complex128

    assert "ellipticity_parameter_convention" in ellipticity_parameters_dict or (
        "dp" in ellipticity_parameters_dict and "dc" in ellipticity_parameters_dict
    ), (
        "The provided ellipticity_parameters_dict must contain the 'ellipticity_parameter_convention' key to specify the ellipticity parameter convention used to compute the dp and dc parameters"
    )
    if "ellipticity_parameter_convention" not in ellipticity_parameters_dict:
        ellipticity_parameters_dict["ellipticity_parameter_convention"] = (
            "Plus-Cross ellipticity"
        )

    sigma_cs = np.asarray(sigma_fwhm) * np.pi / (180 * 60) / ((8 * np.log(2)) ** 0.5)

    parameters_elliptical = convert_ellipticities_conventions(
        ellipticity_parameters_dict,
        sigma_fwhm=sigma_fwhm,
        input_ellipticity_convention=ellipticity_parameters_dict[
            "ellipticity_parameter_convention"
        ],
        output_ellipticity_convention="Third flattening",
    )

    delta_sigma = parameters_elliptical["ellipticity_value"] * sigma_cs
    ellipticity_angle = parameters_elliptical["ellipticity_angle"]
    assert delta_sigma.ndim == 1, (
        "The parameter delta_sigma rebuilt provided must have shape (n_det)"
    )
    assert ellipticity_angle.ndim == 1, (
        "The parameter ellipticity_angle provided must have shape (n_det)"
    )
    assert delta_sigma.shape == ellipticity_angle.shape, (
        "The parameter p and c provided must have the same shape"
    )

    rotation_matrix_ellipse_angle = get_rotation_matrix(ellipticity_angle)
    propagation_perturbation_ellipse = np.einsum(
        "dxy, xz, dza->dya",
        rotation_matrix_ellipse_angle,
        np.diag([1, -1]),
        rotation_matrix_ellipse_angle,
    )

    ratio_term = delta_sigma / sigma_cs
    prefactor = 1 / (sigma_cs**2 - delta_sigma**2)
    alpha_2 = 0.5 * (
        np.broadcast_to(
            sigma_cs**4
            * ratio_term**2
            * (ratio_term**2 - 3)
            / (ratio_term**2 - 1) ** 2
            * prefactor,
            (2, 2, sigma_cs.size),
        ).T
        * np.eye(2)
        + contract(
            "d, dxy->dxy",
            sigma_cs**4 * 2 * ratio_term / (ratio_term**2 - 1) ** 2 * prefactor,
            propagation_perturbation_ellipse,
        )
    )

    alpha_0 = 0.5 * (sigma_cs**2 + np.linalg.trace(alpha_2)) * prefactor

    if mask is None:
        mask_bool = ...
    else:
        mask_bool = ..., mask != 0

    npix = mask[mask_bool].size

    take_box_function = lambda x: x  # [mask_bool]

    if spherical_derivatives is None:
        logger.info("Computing spherical derivatives from the temperature map")

        if type(intensity_sky_map) == np.ndarray:
            # HEALPIX pixelization expected
            assert intensity_sky_map.ndim == 1, 'The intensity_sky_map map must be a 1D array compatible with a full sky healpy map'
            assert np.log(np.sqrt(intensity_sky_map.size/12)) / np.log(2) % 1 == 0, 'The intensity_sky_map map dimension must be compatible with a full sky healpy map'
            nside = hp.npix2nside(intensity_sky_map.size)
            shape_car = None
        elif type(intensity_sky_map) == enmap.ndmap:
            # CAR pixelization expected
            assert shape_car is not None, (
                "The shape_car must be provided if the intensity map is provided as enmap.ndmap"
            )

            nside = None
            if shape_fullsky_car is None:
                shape_fullsky_car = intensity_sky_map.shape if intensity_sky_map.ndim == 2 else None
            assert shape_fullsky_car is not None

            assert type(mask) == enmap.ndmap, (
                "The provided mask must be of type ndmap if the intensity map is as well provided with this type"
            )
            box_coordinates = mask.reshape(shape_car).corners()

            take_box_function = lambda x: (
                x.reshape(shape_fullsky_car).submap(box_coordinates).ravel()
            )  # [mask_bool]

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
        spherical_derivatives = get_second_spherical_derivatives_from_spin_derivatives(
            input_map=intensity_sky_map,
            spin_derivatives_dict=intensity_spin_2_derivatives,
            shape_pixels_output=(intensity_sky_map.size,),
            lmax=lmax,
            input_spin=input_spin,
        )
    else:
        logger.info("Using provided spherical derivatives")
        assert "phi_phi" in spherical_derivatives, (
            "The provided spherical_derivatives dictionnary must contain the 'phi_phi' key for the second derivative with respect to phi (including factor 1/sin^2(theta))"
        )
        assert "theta_phi" in spherical_derivatives, (
            "The provided spherical_derivatives dictionnary must contain the 'theta_phi' key for the second derivative with respect to theta and phi"
        )
        assert "theta_theta" in spherical_derivatives, (
            "The provided spherical_derivatives dictionnary must contain the 'theta_theta' key for the second derivative with respect to theta"
        )

        for spin in spherical_derivatives:
            if spherical_derivatives[spin].shape != np.prod(shape_car):
                spherical_derivatives[spin] = take_box_function(
                    spherical_derivatives[spin]
                )

    d2phi_minus_d2theta = (
        spherical_derivatives["phi_phi"][mask_bool]
        - spherical_derivatives["theta_theta"][mask_bool]
    )
    crossed_derivatives_imaginary_part = (
        2 * 1j * spherical_derivatives["theta_phi"][mask_bool]
    )

    derivatives_maps = {f"{i}{j}": Spin_maps() for i in ["x", "y"] for j in ["x", "y"]}

    derivatives_maps["xx"][-2] = (
        d2phi_minus_d2theta + crossed_derivatives_imaginary_part
    ) / 4
    derivatives_maps["xx"][0] = 0.5 * (
        spherical_derivatives["phi_phi"][mask_bool]
        + spherical_derivatives["theta_theta"][mask_bool]
    )

    derivatives_maps["yy"][-2] = (
        -d2phi_minus_d2theta - crossed_derivatives_imaginary_part
    ) / 4
    derivatives_maps["yy"][0] = 0.5 * (
        spherical_derivatives["phi_phi"][mask_bool]
        + spherical_derivatives["theta_theta"][mask_bool]
    )

    derivatives_maps["xy"][-2] = (
        -d2phi_minus_d2theta - crossed_derivatives_imaginary_part
    ) / (4 * 1j)
    derivatives_maps["yx"][-2] = derivatives_maps["xy"][-2]

    for key in derivatives_maps:
        derivatives_maps[key][2] = np.conj(derivatives_maps[key][-2])

    differential_ellipticity_spin_maps = Spin_maps()

    for spin in [-2, 0, 2]:
        differential_ellipticity_spin_maps[spin] = np.zeros(
            (delta_sigma.size, npix), dtype=dtype
        )
        for idx_0, key_0 in enumerate(["x", "y"]):
            for idx_1, key_1 in enumerate(["x", "y"]):
                if spin not in derivatives_maps[key_0 + key_1]:
                    continue
                differential_ellipticity_spin_maps[spin] += contract(
                    "d,p->dp",
                    alpha_2[:, idx_0, idx_1],
                    derivatives_maps[key_0 + key_1][spin].squeeze(),
                    memory_limit="max_input",
                )

    if 0 not in differential_ellipticity_spin_maps:
        differential_ellipticity_spin_maps[0] = np.zeros_like(
            differential_ellipticity_spin_maps[2]
        )

    if type(intensity_sky_map) == enmap.ndmap:
        for spin in differential_ellipticity_spin_maps.spins:
            differential_ellipticity_spin_maps[spin] = enmap.ndmap(
                differential_ellipticity_spin_maps[spin],
                wcs=intensity_sky_map.wcs
            )
    else:
        for spin in differential_ellipticity_spin_maps.spins:
            differential_ellipticity_spin_maps[spin] = (
                differential_ellipticity_spin_maps[spin].squeeze()
            )

    return differential_ellipticity_spin_maps
