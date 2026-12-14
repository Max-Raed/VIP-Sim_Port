"""Optional optical calibration and prosthetic/retinal bridge to ``eyemodel``.

``vipsim`` operates in 2-D screen space on RGB images calibrated against the
Unity VIP-Sim shaders, whereas ``tlangerak/eyemodel`` (installed as ``vision``)
traces spectral rays through a 4-surface Navarro eye onto cone/RGC mosaics.

Importing ``vipsim`` or ``vipsim.eyemodel`` never imports ``torch`` or
``vision``.  Functions that invoke ``eyemodel`` load it lazily at call time and
raise an actionable :class:`ImportError` pointing to
``requirements-eyemodel.txt`` when it is not installed.

Scope & assumptions
-------------------
* :func:`blur_severity_from_diopters` maps physical spherical refractive error
  (diopters) and pupil diameter (mm) at a declared camera/display horizontal
  field-of-view onto ``apply_blur(..., severity=...)`` (where Unity's shader
  uses ``radius_px = severity * 15``).  ``mode="paraxial"`` uses the Smith
  (1982) geometric blur-circle formula in plain NumPy; ``mode="wave"`` uses
  ``eyemodel``'s Fraunhofer ``diffraction="wave"`` PSF encircled-energy radius.
* :func:`split_preset_by_locus` partitions any ``vipsim`` preset or filter list
  into pre-chiasmal optical/retinal effects vs cortical/post-retinal screen
  filters so hybrid pipelines do not double-count blur or cataract tinting.
* :func:`render_prosthetic_percept` projects an RGB image onto a fronto-parallel
  display mesh in ``eyemodel``, runs ``ImpairmentFilter`` + ``RGCLayer`` +
  ``ProstheticEncoder`` (epiretinal, subretinal, or cortical V1 phosphenes),
  and optionally applies ``vipsim`` cortical post-filters (e.g. ``teichopsia``,
  ``noise``, ``flickering_stars``, ``bcg``).  The impairment and phosphene
  constants in ``eyemodel`` are illustrative model defaults, not fits to
  individual patient data.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Sequence
from importlib import import_module
from typing import Any, Literal

import numpy as np
from PIL import Image

from .filters import (
    _FILTER_DISPATCH,
    PRESETS,
    _srgb_to_linear,
    _to_uint8,
    apply_blur,
    apply_cataracts,
)

_OPTICAL_RETINAL_FILTERS: frozenset[str] = frozenset(
    {
        "blur",
        "cataracts",
        "bloom",
        "floaters",
        "cvd",
        "field_loss",
        "foveal_darkness",
        "distortion",
        "vignette",
    }
)

_CORTICAL_OR_DISPLAY_FILTERS: frozenset[str] = frozenset(
    {
        "bcg",
        "detail_loss",
        "double_vision",
        "nystagmus",
        "pixelation",
        "led",
        "vortex",
        "wiggle",
        "noise",
        "glitch",
        "teichopsia",
        "flickering_stars",
    }
)


def _import_eyemodel_module(mod_name: str) -> Any:
    """Lazily import a ``vision.*`` submodule with an actionable install message."""
    try:
        return import_module(mod_name)
    except ModuleNotFoundError as exc:
        root = (exc.name or "").split(".")[0]
        if root not in ("vision", "torch", "warp", "h5py"):
            raise
        raise ImportError(
            f"vipsim.eyemodel requires the optional eyemodel package ({exc}): "
            "from a source checkout, run "
            "python -m pip install -r requirements-eyemodel.txt"
        ) from exc


@dataclasses.dataclass(frozen=True)
class LocusSplit:
    """Partition of a ``vipsim`` filter chain by anatomical stage."""

    optical_retinal: tuple[tuple[str, dict[str, Any]], ...]
    cortical_post_retinal: tuple[tuple[str, dict[str, Any]], ...]


FilterStep = tuple[str, dict[str, Any]]


def split_preset_by_locus(
    preset_or_filters: str | Sequence[FilterStep],
) -> LocusSplit:
    """Split a preset name or ``[(filter_name, kwargs), ...]`` chain by locus.

    Pre-chiasmal optical/retinal filters belong upstream in ``eyemodel``;
    cortical/post-retinal and display-stage filters can be chained downstream
    with :func:`apply_filter_chain` without double-counting optical blur.
    """
    if isinstance(preset_or_filters, str):
        if preset_or_filters not in PRESETS:
            raise KeyError(f"Unknown preset {preset_or_filters!r}")
        chain = PRESETS[preset_or_filters]["filters"]
    else:
        chain = list(preset_or_filters)

    upstream: list[tuple[str, dict[str, Any]]] = []
    downstream: list[tuple[str, dict[str, Any]]] = []
    for name, kwargs in chain:
        if name not in _FILTER_DISPATCH:
            raise ValueError(f"Unknown vipsim filter {name!r}")
        entry = (name, dict(kwargs))
        if name in _OPTICAL_RETINAL_FILTERS:
            upstream.append(entry)
        else:
            downstream.append(entry)
    return LocusSplit(
        optical_retinal=tuple(upstream),
        cortical_post_retinal=tuple(downstream),
    )


def apply_filter_chain(
    img: Image.Image,
    filters_chain: list[tuple[str, dict[str, Any]]] | tuple[tuple[str, dict[str, Any]], ...],
) -> Image.Image:
    """Apply an explicit sequence of ``(filter_name, kwargs)`` steps to *img*."""
    out = img.copy()
    for name, kwargs in filters_chain:
        if name not in _FILTER_DISPATCH:
            raise ValueError(f"Unknown vipsim filter {name!r}")
        out = _FILTER_DISPATCH[name](out, **kwargs)
    return out


def blur_radius_px_from_diopters(
    defocus_D: float,
    *,
    image_width_px: int,
    horizontal_fov_deg: float,
    pupil_diameter_mm: float = 3.0,
    mode: Literal["paraxial", "wave"] = "paraxial",
    wavelength_nm: float = 550.0,
) -> float:
    """Gaussian blur radius (px) for spherical refractive error *defocus_D*.

    * ``mode="paraxial"``: pure NumPy Smith (1982, *Ophthalmic Physiol. Opt.*
      2:5-23) geometric blur circle ``theta_deg = (180/pi) * 1e-3 * p_mm * |D|``
      converted to its second-moment 1-D Gaussian SD ``theta_deg / 4``.
    * ``mode="wave"``: queries ``eyemodel``'s ``NavarroEye`` Fraunhofer wave PSF
      (``diffraction="wave"``) via
      ``vision.integrations.low_vision.calibrate_screen_blur_radius_px``.
    """
    d_val = float(defocus_D)
    w_px = int(image_width_px)
    fov = float(horizontal_fov_deg)
    p_mm = float(pupil_diameter_mm)
    wl = float(wavelength_nm)
    if not math.isfinite(d_val):
        raise ValueError("defocus_D must be finite")
    if w_px <= 0:
        raise ValueError("image_width_px must be positive")
    if not math.isfinite(fov) or fov <= 0.0:
        raise ValueError("horizontal_fov_deg must be finite and positive")
    if not math.isfinite(p_mm) or p_mm <= 0.0:
        raise ValueError("pupil_diameter_mm must be finite and positive")
    if not math.isfinite(wl) or wl <= 0.0:
        raise ValueError("wavelength_nm must be finite and positive")

    if mode == "paraxial":
        disc_deg = (180.0 / math.pi) * 1e-3 * p_mm * abs(d_val)
        sigma_deg = 0.25 * disc_deg
        return float(sigma_deg * (w_px / fov))
    if mode == "wave":
        lv = _import_eyemodel_module("vision.integrations.low_vision")
        return float(
            lv.calibrate_screen_blur_radius_px(
                abs(d_val),
                image_width_px=w_px,
                horizontal_fov_deg=fov,
                pupil_diameter_mm=p_mm,
                mode="wave",
                wavelength_nm=wl,
            )
        )
    raise ValueError(f"mode must be 'paraxial' or 'wave', got {mode!r}")


def blur_severity_from_diopters(
    defocus_D: float,
    *,
    image_width_px: int,
    horizontal_fov_deg: float,
    pupil_diameter_mm: float = 3.0,
    mode: Literal["paraxial", "wave"] = "paraxial",
    wavelength_nm: float = 550.0,
) -> float:
    """Map physical refractive error (diopters) to ``apply_blur`` ``severity`` in ``[0, 1]``."""
    radius_px = blur_radius_px_from_diopters(
        defocus_D,
        image_width_px=image_width_px,
        horizontal_fov_deg=horizontal_fov_deg,
        pupil_diameter_mm=pupil_diameter_mm,
        mode=mode,
        wavelength_nm=wavelength_nm,
    )
    return float(np.clip(radius_px / 15.0, 0.0, 1.0))


def apply_calibrated_blur(
    img: Image.Image,
    defocus_D: float,
    *,
    horizontal_fov_deg: float,
    pupil_diameter_mm: float = 3.0,
    mode: Literal["paraxial", "wave"] = "paraxial",
    wavelength_nm: float = 550.0,
) -> Image.Image:
    """Apply ``vipsim.apply_blur`` with severity calibrated from diopters and FOV."""
    sev = blur_severity_from_diopters(
        defocus_D,
        image_width_px=img.width,
        horizontal_fov_deg=horizontal_fov_deg,
        pupil_diameter_mm=pupil_diameter_mm,
        mode=mode,
        wavelength_nm=wavelength_nm,
    )
    return apply_blur(img, severity=sev)


def straylight_parameter_from_age_and_locs(
    age_years: float = 32.0,
    locs_iii_grade: float = 1.0,
    *,
    pigmentation: float = 0.5,
    mode: Literal["analytic", "eyemodel"] = "analytic",
) -> float:
    """CIE 135/1 intraocular straylight parameter ``s`` (``deg^2 / sr``).

    Follows Vos & van den Berg (1999) and van den Berg et al. (2007).
    ``mode="analytic"`` evaluates the CIE equation in plain Python/NumPy without
    importing ``eyemodel``; ``mode="eyemodel"`` queries
    ``vision.empirical.cie_straylight_parameter``.
    """
    age = float(age_years)
    locs = float(locs_iii_grade)
    pig = float(pigmentation)
    if not math.isfinite(age) or age < 5.0 or age > 110.0:
        raise ValueError(f"age_years must lie in [5, 110], got {age_years}")
    if not math.isfinite(locs) or locs < 0.0 or locs > 7.0:
        raise ValueError(f"locs_iii_grade must lie in [0, 7], got {locs_iii_grade}")
    if not math.isfinite(pig) or not 0.0 <= pig <= 1.0:
        raise ValueError(f"pigmentation must lie in [0, 1], got {pigmentation}")

    if mode == "analytic":
        log10_s = (
            0.90
            + math.log10(1.0 + (age / 65.0) ** 4)
            + 0.18 * max(locs - 1.0, 0.0)
            + 0.04 * (0.5 - pig)
        )
        return float(10.0**log10_s)
    if mode == "eyemodel":
        emp = _import_eyemodel_module("vision.empirical")
        return float(
            emp.cie_straylight_parameter(
                age_years=age, locs_iii_grade=locs, pigmentation=pig
            )
        )
    raise ValueError(f"mode must be 'analytic' or 'eyemodel', got {mode!r}")


def cataract_severity_from_age_and_locs(
    age_years: float = 32.0,
    locs_iii_grade: float = 1.0,
    *,
    pigmentation: float = 0.5,
    mode: Literal["analytic", "eyemodel"] = "analytic",
) -> float:
    """Map CIE 135/1 age & LOCS-III cataract grade to ``severity`` in ``[0, 1]``."""
    s_val = straylight_parameter_from_age_and_locs(
        age_years=age_years,
        locs_iii_grade=locs_iii_grade,
        pigmentation=pigmentation,
        mode=mode,
    )
    return float(np.clip((math.log10(max(s_val, 1e-6)) - 0.92) / 1.05, 0.0, 1.0))


def apply_calibrated_cataracts(
    img: Image.Image,
    *,
    age_years: float = 32.0,
    locs_iii_grade: float = 1.0,
    pigmentation: float = 0.5,
    mode: Literal["analytic", "eyemodel"] = "analytic",
) -> Image.Image:
    """Apply ``vipsim.apply_cataracts`` with severity calibrated from age and LOCS-III."""
    sev = cataract_severity_from_age_and_locs(
        age_years=age_years,
        locs_iii_grade=locs_iii_grade,
        pigmentation=pigmentation,
        mode=mode,
    )
    return apply_cataracts(img, severity=sev)


def _build_display_scene(
    rgb_img: Image.Image,
    *,
    fov_deg: float,
    distance_mm: float,
    luminance_cd_m2: float,
    max_grid: int = 64,
) -> Any:
    """Project an sRGB ``PIL.Image`` onto an emissive display mesh in ``eyemodel``."""
    geom_mod = _import_eyemodel_module("vision.scene.geometry")
    upsample_mod = _import_eyemodel_module("vision.scene.spectral_upsampling")

    w0, h0 = rgb_img.size
    scale = min(1.0, float(max_grid) / float(max(w0, h0, 1)))
    gw = max(2, round(w0 * scale))
    gh = max(2, round(h0 * scale))
    small = rgb_img.convert("RGB").resize((gw, gh), Image.Resampling.BILINEAR)
    srgb = np.asarray(small, dtype=np.float64) / 255.0
    lin = np.clip(_srgb_to_linear(srgb), 0.0, 1.0)  # (gh, gw, 3)

    half_w = float(distance_mm) * math.tan(math.radians(0.5 * float(fov_deg)))
    half_h = half_w * (gh / gw)
    xs = np.linspace(-half_w, half_w, gw + 1, dtype=np.float32)
    # Row 0 of PIL image is top (+y in eyemodel world coordinates).
    ys = np.linspace(half_h, -half_h, gh + 1, dtype=np.float32)
    xx, yy = np.meshgrid(xs, ys)
    nv_x = gw + 1
    vertices = np.column_stack(
        [
            xx.ravel(),
            yy.ravel(),
            np.full(xx.size, -float(distance_mm), dtype=np.float32),
        ]
    )

    rows, cols = np.meshgrid(
        np.arange(gh, dtype=np.int32), np.arange(gw, dtype=np.int32), indexing="ij"
    )
    i00 = (rows * nv_x + cols).ravel()
    i10 = i00 + 1
    i01 = i00 + nv_x
    i11 = i01 + 1
    # Winding facing +Z (toward the eye at z = 0).
    tri_a = np.stack([i00, i01, i11], axis=1)
    tri_b = np.stack([i00, i11, i10], axis=1)
    indices = np.empty((2 * gh * gw, 3), dtype=np.int32)
    indices[0::2] = tri_a
    indices[1::2] = tri_b

    pix_rgb = lin.reshape(-1, 3)
    face_rgb = np.repeat(pix_rgb, 2, axis=0).astype(np.float32)
    wl_nm = np.linspace(400.0, 700.0, 16, dtype=np.float64)
    face_spec = upsample_mod.rgb_to_spectrum_smits(face_rgb, wl_nm)
    face_luma = (
        0.2126 * face_rgb[:, 0] + 0.7152 * face_rgb[:, 1] + 0.0722 * face_rgb[:, 2]
    ).astype(np.float32)
    ambient = float(geom_mod.luminance_to_spectral_radiance(float(luminance_cd_m2)))

    return geom_mod.Scene(
        vertices=vertices,
        indices=indices.ravel(),
        face_albedos=face_luma,
        light_dir=np.array([0.0, 0.0, 1.0], dtype=np.float32),
        light_intensity=0.0,
        ambient=ambient,
        face_spectral_albedos=face_spec,
        albedo_wavelengths_nm=wl_nm.astype(np.float32),
        face_colors_rgb=face_rgb,
        nominal_luminance_cd_m2=float(luminance_cd_m2),
    )


def _build_impairment_and_prosthesis(
    *,
    lv_mod: Any,
    implant_type: Literal["epiretinal", "subretinal", "cortical_v1"],
    grid_shape: tuple[int, int],
    fov_deg: float,
    cataract_severity: float,
    age_years: float | None,
    locs_iii_grade: float | None,
    scotoma_mode: Literal["none", "central", "tunnel", "arcuate"],
    scotoma_radius_deg: float,
    rgc_dropout_fraction: float,
    prl_offset_deg: tuple[float, float],
    microperimetry_xy_deg: np.ndarray | None,
    microperimetry_db: np.ndarray | None,
    normal_sensitivity_db: float,
    electrode_xy_deg: np.ndarray | None,
    thresholds_uA: np.ndarray | None,
    max_current_uA: float,
    crosstalk_decay_deg: float,
    crosstalk_matrix: np.ndarray | None,
    fading_tau_s: float,
    persistence_tau_s: float,
    recovery_tau_s: float,
    fading_strength: float,
    device: str,
    seed: int,
) -> tuple[Any, Any]:
    """Construct ``ImpairmentFilter`` and ``ProstheticEncoder`` with Tier-P1..P3 clinical args."""
    eff_cataract = float(cataract_severity)
    if age_years is not None or locs_iii_grade is not None:
        base_cfg = lv_mod.VisualImpairmentConfig.from_age_and_locs(
            age_years=32.0 if age_years is None else float(age_years),
            locs_iii_grade=1.0 if locs_iii_grade is None else float(locs_iii_grade),
        )
        eff_cataract = max(eff_cataract, float(base_cfg.cataract_severity))

    imp_cfg = lv_mod.VisualImpairmentConfig(
        cataract_severity=eff_cataract,
        scotoma_mode=scotoma_mode,
        scotoma_radius_deg=float(scotoma_radius_deg),
        rgc_dropout_fraction=float(rgc_dropout_fraction),
        prl_offset_deg=(float(prl_offset_deg[0]), float(prl_offset_deg[1])),
        microperimetry_xy_deg=microperimetry_xy_deg,
        microperimetry_db=microperimetry_db,
        normal_sensitivity_db=float(normal_sensitivity_db),
        seed=int(seed),
    )
    impairment = lv_mod.ImpairmentFilter(imp_cfg)

    pros_cfg = lv_mod.ProstheticConfig(
        implant_type=implant_type,
        grid_shape=grid_shape,
        fov_deg=float(fov_deg),
        output_resolution=128,
        electrode_xy_deg=electrode_xy_deg,
        thresholds_uA=thresholds_uA,
        max_current_uA=float(max_current_uA),
        crosstalk_decay_deg=float(crosstalk_decay_deg),
        crosstalk_matrix=crosstalk_matrix,
        fading_tau_s=float(fading_tau_s),
        persistence_tau_s=float(persistence_tau_s),
        recovery_tau_s=float(recovery_tau_s),
        fading_strength=float(fading_strength),
    )
    prosthesis = lv_mod.ProstheticEncoder(pros_cfg, device=device)
    return impairment, prosthesis


def render_prosthetic_percept(
    img: Image.Image,
    *,
    implant_type: Literal["epiretinal", "subretinal", "cortical_v1"] = "epiretinal",
    grid_shape: tuple[int, int] = (10, 10),
    fov_deg: float = 10.0,
    cataract_severity: float = 0.0,
    age_years: float | None = None,
    locs_iii_grade: float | None = None,
    scotoma_mode: Literal["none", "central", "tunnel", "arcuate"] = "none",
    scotoma_radius_deg: float = 3.0,
    rgc_dropout_fraction: float = 0.0,
    prl_offset_deg: tuple[float, float] = (0.0, 0.0),
    microperimetry_xy_deg: np.ndarray | None = None,
    microperimetry_db: np.ndarray | None = None,
    normal_sensitivity_db: float = 30.0,
    electrode_xy_deg: np.ndarray | None = None,
    thresholds_uA: np.ndarray | None = None,
    max_current_uA: float = 500.0,
    crosstalk_decay_deg: float = 0.0,
    crosstalk_matrix: np.ndarray | None = None,
    cortical_filters: Sequence[FilterStep] = (),
    distance_mm: float = 1000.0,
    display_luminance_cd_m2: float = 120.0,
    output_size: tuple[int, int] | None = None,
    device: str = "cpu",
    seed: int = 0,
) -> Image.Image:
    """Simulate an ``eyemodel`` retinal/V1 prosthetic percept + ``vipsim`` cortical filters.

    Supports CIE 135/1 age/LOCS-III cataract straylight, MAIA/MP-3 microperimetry
    sensitivity maps, eccentric PRL fixation offsets, per-electrode thresholds,
    and pairwise electric-field crosstalk.

    Returns an RGB :class:`PIL.Image.Image` of size ``output_size`` (defaults to
    ``img.size``).
    """
    if fov_deg <= 0.0 or not math.isfinite(fov_deg):
        raise ValueError("fov_deg must be finite and positive")
    if distance_mm <= 0.0 or not math.isfinite(distance_mm):
        raise ValueError("distance_mm must be finite and positive")
    if display_luminance_cd_m2 <= 0.0 or not math.isfinite(display_luminance_cd_m2):
        raise ValueError("display_luminance_cd_m2 must be finite and positive")

    eye_mod = _import_eyemodel_module("vision.optics.eye_model")
    mosaic_mod = _import_eyemodel_module("vision.retina.mosaic")
    rgc_mod = _import_eyemodel_module("vision.retina.rgc")
    render_mod = _import_eyemodel_module("vision.scene.render")
    lv_mod = _import_eyemodel_module("vision.integrations.low_vision")
    torch_mod = _import_eyemodel_module("torch")

    accomm_d = 1000.0 / float(distance_mm)
    eye = eye_mod.load_navarro(accommodation_D=accomm_d)
    mosaic = mosaic_mod.generate_mosaic(eye, fov_deg=float(fov_deg), seed=int(seed))
    scene = _build_display_scene(
        img,
        fov_deg=float(fov_deg),
        distance_mm=float(distance_mm),
        luminance_cd_m2=float(display_luminance_cd_m2),
    )

    res = render_mod.render_spectral_batched(
        eye,
        scene,
        mosaic,
        n_rays_per_cone=4,
        hero_wavelengths=4,
        device=device,
        seed=int(seed),
        return_torch=True,
    )
    exc = res.as_torch().to(dtype=torch_mod.float32, device=device)

    impairment, prosthesis = _build_impairment_and_prosthesis(
        lv_mod=lv_mod,
        implant_type=implant_type,
        grid_shape=grid_shape,
        fov_deg=fov_deg,
        cataract_severity=cataract_severity,
        age_years=age_years,
        locs_iii_grade=locs_iii_grade,
        scotoma_mode=scotoma_mode,
        scotoma_radius_deg=scotoma_radius_deg,
        rgc_dropout_fraction=rgc_dropout_fraction,
        prl_offset_deg=prl_offset_deg,
        microperimetry_xy_deg=microperimetry_xy_deg,
        microperimetry_db=microperimetry_db,
        normal_sensitivity_db=normal_sensitivity_db,
        electrode_xy_deg=electrode_xy_deg,
        thresholds_uA=thresholds_uA,
        max_current_uA=max_current_uA,
        crosstalk_decay_deg=crosstalk_decay_deg,
        crosstalk_matrix=crosstalk_matrix,
        fading_tau_s=0.6,
        persistence_tau_s=0.08,
        recovery_tau_s=0.8,
        fading_strength=0.75,
        device=device,
        seed=seed,
    )
    exc_imp = impairment.apply_to_excitations(exc, mosaic)
    xy, ecc, ct = rgc_mod.mosaic_positions_deg(mosaic, eye)
    rgc = rgc_mod.RGCLayer(xy, ecc, ct, max_rgc_per_pathway=256, device=device)
    rgc_out = impairment.apply_to_rgc(rgc(exc_imp), rgc)

    if implant_type == "cortical_v1":
        cmap_mod = _import_eyemodel_module("vision.rl.cortical_map")
        cmap = cmap_mod.CorticalMap.from_rgc_layer(
            rgc, n_angles=32, device=torch_mod.device(device)
        )
        pulses = prosthesis.encode_from_cortical_map(cmap(rgc.all_responses(rgc_out)), cmap)
    else:
        pulses = prosthesis.encode_from_rgc(rgc, rgc_out)

    percept_2d = prosthesis.render_phosphene_map(pulses).detach().cpu().numpy()
    gray_u8 = _to_uint8(percept_2d)
    rgb_u8 = np.stack([gray_u8, gray_u8, gray_u8], axis=-1)
    out_img = Image.fromarray(rgb_u8, mode="RGB")
    target_wh = output_size if output_size is not None else img.size
    if out_img.size != target_wh:
        out_img = out_img.resize(target_wh, Image.Resampling.BILINEAR)
    if cortical_filters:
        out_img = apply_filter_chain(out_img, cortical_filters)
    return out_img


def render_prosthetic_sequence(
    frames: Sequence[Image.Image],
    *,
    dt_s: float = 0.05,
    implant_type: Literal["epiretinal", "subretinal", "cortical_v1"] = "epiretinal",
    grid_shape: tuple[int, int] = (10, 10),
    fov_deg: float = 10.0,
    cataract_severity: float = 0.0,
    age_years: float | None = None,
    locs_iii_grade: float | None = None,
    scotoma_mode: Literal["none", "central", "tunnel", "arcuate"] = "none",
    scotoma_radius_deg: float = 3.0,
    rgc_dropout_fraction: float = 0.0,
    prl_offset_deg: tuple[float, float] = (0.0, 0.0),
    microperimetry_xy_deg: np.ndarray | None = None,
    microperimetry_db: np.ndarray | None = None,
    normal_sensitivity_db: float = 30.0,
    electrode_xy_deg: np.ndarray | None = None,
    thresholds_uA: np.ndarray | None = None,
    max_current_uA: float = 500.0,
    crosstalk_decay_deg: float = 0.0,
    crosstalk_matrix: np.ndarray | None = None,
    fading_tau_s: float = 0.6,
    persistence_tau_s: float = 0.08,
    recovery_tau_s: float = 0.8,
    fading_strength: float = 0.75,
    cortical_filters: Sequence[FilterStep] = (),
    distance_mm: float = 1000.0,
    display_luminance_cd_m2: float = 120.0,
    output_size: tuple[int, int] | None = None,
    device: str = "cpu",
    seed: int = 0,
) -> list[Image.Image]:
    """Render a temporal sequence of prosthetic percepts with fading & persistence.

    Invokes ``ProstheticEncoder.init_state`` and ``step_temporal`` across
    *frames* (spaced by *dt_s* seconds), modelling transient phosphene
    brightness persistence, continuous pulse-train desensitization/fading, and
    recovery following stimulus offset or gaze shifts.
    """
    if not frames:
        return []
    if dt_s <= 0.0 or not math.isfinite(dt_s):
        raise ValueError("dt_s must be finite and positive")
    if fov_deg <= 0.0 or not math.isfinite(fov_deg):
        raise ValueError("fov_deg must be finite and positive")
    if distance_mm <= 0.0 or not math.isfinite(distance_mm):
        raise ValueError("distance_mm must be finite and positive")
    if display_luminance_cd_m2 <= 0.0 or not math.isfinite(display_luminance_cd_m2):
        raise ValueError("display_luminance_cd_m2 must be finite and positive")

    eye_mod = _import_eyemodel_module("vision.optics.eye_model")
    mosaic_mod = _import_eyemodel_module("vision.retina.mosaic")
    rgc_mod = _import_eyemodel_module("vision.retina.rgc")
    render_mod = _import_eyemodel_module("vision.scene.render")
    lv_mod = _import_eyemodel_module("vision.integrations.low_vision")
    torch_mod = _import_eyemodel_module("torch")

    accomm_d = 1000.0 / float(distance_mm)
    eye = eye_mod.load_navarro(accommodation_D=accomm_d)
    mosaic = mosaic_mod.generate_mosaic(eye, fov_deg=float(fov_deg), seed=int(seed))
    xy, ecc, ct = rgc_mod.mosaic_positions_deg(mosaic, eye)
    rgc = rgc_mod.RGCLayer(xy, ecc, ct, max_rgc_per_pathway=256, device=device)

    impairment, prosthesis = _build_impairment_and_prosthesis(
        lv_mod=lv_mod,
        implant_type=implant_type,
        grid_shape=grid_shape,
        fov_deg=fov_deg,
        cataract_severity=cataract_severity,
        age_years=age_years,
        locs_iii_grade=locs_iii_grade,
        scotoma_mode=scotoma_mode,
        scotoma_radius_deg=scotoma_radius_deg,
        rgc_dropout_fraction=rgc_dropout_fraction,
        prl_offset_deg=prl_offset_deg,
        microperimetry_xy_deg=microperimetry_xy_deg,
        microperimetry_db=microperimetry_db,
        normal_sensitivity_db=normal_sensitivity_db,
        electrode_xy_deg=electrode_xy_deg,
        thresholds_uA=thresholds_uA,
        max_current_uA=max_current_uA,
        crosstalk_decay_deg=crosstalk_decay_deg,
        crosstalk_matrix=crosstalk_matrix,
        fading_tau_s=fading_tau_s,
        persistence_tau_s=persistence_tau_s,
        recovery_tau_s=recovery_tau_s,
        fading_strength=fading_strength,
        device=device,
        seed=seed,
    )

    cmap: Any = None
    if implant_type == "cortical_v1":
        cmap_mod = _import_eyemodel_module("vision.rl.cortical_map")
        cmap = cmap_mod.CorticalMap.from_rgc_layer(
            rgc, n_angles=32, device=torch_mod.device(device)
        )

    state = prosthesis.init_state()
    outputs: list[Image.Image] = []
    for frame in frames:
        scene = _build_display_scene(
            frame,
            fov_deg=float(fov_deg),
            distance_mm=float(distance_mm),
            luminance_cd_m2=float(display_luminance_cd_m2),
        )
        res = render_mod.render_spectral_batched(
            eye,
            scene,
            mosaic,
            n_rays_per_cone=4,
            hero_wavelengths=4,
            device=device,
            seed=int(seed),
            return_torch=True,
        )
        exc = res.as_torch().to(dtype=torch_mod.float32, device=device)
        exc_imp = impairment.apply_to_excitations(exc, mosaic)
        rgc_out = impairment.apply_to_rgc(rgc(exc_imp), rgc)
        if implant_type == "cortical_v1":
            pulses = prosthesis.encode_from_cortical_map(cmap(rgc.all_responses(rgc_out)), cmap)
        else:
            pulses = prosthesis.encode_from_rgc(rgc, rgc_out)

        percept_t, state = prosthesis.step_temporal(pulses, state, dt_s=float(dt_s))
        percept_2d = percept_t.detach().cpu().numpy()
        gray_u8 = _to_uint8(percept_2d)
        rgb_u8 = np.stack([gray_u8, gray_u8, gray_u8], axis=-1)
        out_img = Image.fromarray(rgb_u8, mode="RGB")
        target_wh = output_size if output_size is not None else frame.size
        if out_img.size != target_wh:
            out_img = out_img.resize(target_wh, Image.Resampling.BILINEAR)
        if cortical_filters:
            out_img = apply_filter_chain(out_img, cortical_filters)
        outputs.append(out_img)
    return outputs
