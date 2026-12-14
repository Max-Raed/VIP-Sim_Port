"""Tests for the optional vipsim.eyemodel calibration and prosthetic bridge."""

from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path
from unittest import TestCase, mock, skipUnless

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import vipsim
from vipsim import eyemodel, filters


class TestEyemodelBridge(TestCase):
    def test_submodule_import_does_not_pull_torch_or_vision(self):
        code = (
            "import sys, vipsim\n"
            "m = vipsim.eyemodel\n"
            "print('torch' in sys.modules, 'vision' in sys.modules, 'eyemodel' in dir(vipsim))"
        )
        r = subprocess.run(
            [sys.executable, "-c", code], check=False, capture_output=True, text=True, cwd=ROOT
        )
        self.assertEqual(r.stdout.split(), ["False", "False", "True"], r.stderr)

    def test_missing_eyemodel_raises_actionable_importerror(self):
        blocked = {"vision": None, "vision.integrations.low_vision": None}
        with (
            mock.patch.dict(sys.modules, blocked),
            self.assertRaisesRegex(ImportError, r"requirements-eyemodel\.txt"),
        ):
            eyemodel.blur_severity_from_diopters(
                2.0, image_width_px=640, horizontal_fov_deg=60.0, mode="wave"
            )

    def test_split_preset_by_locus_covers_every_filter_and_preset(self):
        covered = eyemodel._OPTICAL_RETINAL_FILTERS | eyemodel._CORTICAL_OR_DISPLAY_FILTERS
        self.assertEqual(covered, set(filters._FILTER_DISPATCH.keys()))
        self.assertEqual(
            len(eyemodel._OPTICAL_RETINAL_FILTERS & eyemodel._CORTICAL_OR_DISPLAY_FILTERS), 0
        )
        for name, spec in vipsim.PRESETS.items():
            split = eyemodel.split_preset_by_locus(name)
            self.assertEqual(
                len(split.optical_retinal) + len(split.cortical_post_retinal),
                len(spec["filters"]),
            )

    def test_paraxial_diopter_calibration_and_guards(self):
        s0 = eyemodel.blur_severity_from_diopters(
            0.0, image_width_px=1280, horizontal_fov_deg=50.0, pupil_diameter_mm=4.0
        )
        s2 = eyemodel.blur_severity_from_diopters(
            2.0, image_width_px=1280, horizontal_fov_deg=50.0, pupil_diameter_mm=4.0
        )
        s5 = eyemodel.blur_severity_from_diopters(
            5.0, image_width_px=1280, horizontal_fov_deg=50.0, pupil_diameter_mm=4.0
        )
        self.assertEqual(s0, 0.0)
        self.assertTrue(0.0 < s2 < s5 <= 1.0)

        rng = np.random.default_rng(3)
        img = Image.fromarray(rng.integers(0, 256, (48, 64, 3), dtype=np.uint8))
        out = eyemodel.apply_calibrated_blur(
            img, 3.0, horizontal_fov_deg=45.0, pupil_diameter_mm=4.0, mode="paraxial"
        )
        self.assertEqual(out.size, img.size)
        self.assertLess(float(np.asarray(out).std()), float(np.asarray(img).std()))

        for bad_kwargs in (
            {"defocus_D": float("nan"), "image_width_px": 64, "horizontal_fov_deg": 40.0},
            {"defocus_D": 1.0, "image_width_px": 0, "horizontal_fov_deg": 40.0},
            {"defocus_D": 1.0, "image_width_px": 64, "horizontal_fov_deg": -10.0},
            {
                "defocus_D": 1.0,
                "image_width_px": 64,
                "horizontal_fov_deg": 40.0,
                "pupil_diameter_mm": 0.0,
            },
            {"defocus_D": 1.0, "image_width_px": 64, "horizontal_fov_deg": 40.0, "mode": "invalid"},
        ):
            with self.assertRaises(ValueError):
                eyemodel.blur_severity_from_diopters(**bad_kwargs)

    @skipUnless(importlib.util.find_spec("vision"), "eyemodel (vision) not installed")
    def test_live_eyemodel_wave_calibration_and_prosthetic_percept(self):
        s_lo = eyemodel.blur_severity_from_diopters(
            0.0, image_width_px=1280, horizontal_fov_deg=40.0, pupil_diameter_mm=3.0, mode="wave"
        )
        s_hi = eyemodel.blur_severity_from_diopters(
            3.0, image_width_px=1280, horizontal_fov_deg=40.0, pupil_diameter_mm=3.0, mode="wave"
        )
        self.assertLess(s_lo, s_hi)

        arr = np.zeros((48, 48, 3), dtype=np.uint8)
        arr[8:24, 24:40] = 255  # bright patch in upper-right quadrant
        stim = Image.fromarray(arr, mode="RGB")
        percept = eyemodel.render_prosthetic_percept(
            stim,
            implant_type="subretinal",
            grid_shape=(6, 6),
            fov_deg=8.0,
            cataract_severity=0.2,
            cortical_filters=[("bcg", {"brightness": 1.0, "contrast": 0.9, "gamma": 1.0})],
            device="cpu",
            seed=0,
        )
        self.assertEqual(percept.size, (48, 48))
        p_arr = np.asarray(percept, dtype=np.float32)
        # Upper-right quadrant should be brighter than lower-left quadrant.
        self.assertGreater(float(p_arr[:24, 24:].mean()), float(p_arr[24:, :24].mean()))

    def test_cie_135_straylight_and_cataract_calibration_offline(self):
        s_young = eyemodel.straylight_parameter_from_age_and_locs(
            age_years=25.0, locs_iii_grade=1.0, mode="analytic"
        )
        s_old = eyemodel.straylight_parameter_from_age_and_locs(
            age_years=75.0, locs_iii_grade=4.0, mode="analytic"
        )
        self.assertGreater(s_old, 5.0 * s_young)

        sev_young = eyemodel.cataract_severity_from_age_and_locs(
            age_years=25.0, locs_iii_grade=1.0, mode="analytic"
        )
        sev_old = eyemodel.cataract_severity_from_age_and_locs(
            age_years=75.0, locs_iii_grade=4.0, mode="analytic"
        )
        self.assertLess(sev_young, 0.05)
        self.assertGreater(sev_old, 0.70)

        rng = np.random.default_rng(7)
        img = Image.fromarray(rng.integers(0, 256, (48, 64, 3), dtype=np.uint8))
        out = eyemodel.apply_calibrated_cataracts(img, age_years=75.0, locs_iii_grade=4.0)
        self.assertEqual(out.size, img.size)
        self.assertFalse(np.array_equal(np.asarray(out), np.asarray(img)))

        for bad_kwargs in (
            {"age_years": 2.0, "locs_iii_grade": 1.0},
            {"age_years": 50.0, "locs_iii_grade": -1.0},
            {"age_years": 50.0, "locs_iii_grade": 2.0, "pigmentation": 1.5},
            {"age_years": 50.0, "locs_iii_grade": 2.0, "mode": "invalid"},
        ):
            with self.assertRaises(ValueError):
                eyemodel.straylight_parameter_from_age_and_locs(**bad_kwargs)

    @skipUnless(importlib.util.find_spec("vision"), "eyemodel (vision) not installed")
    def test_live_eyemodel_microperimetry_prl_glare_and_temporal_fading(self):
        # Analytic CIE 135/1 straylight matches eyemodel.empirical exactly.
        s_an = eyemodel.straylight_parameter_from_age_and_locs(
            age_years=72.0, locs_iii_grade=3.5, mode="analytic"
        )
        s_em = eyemodel.straylight_parameter_from_age_and_locs(
            age_years=72.0, locs_iii_grade=3.5, mode="eyemodel"
        )
        self.assertAlmostEqual(s_an, s_em, places=6)

        arr = np.full((32, 32, 3), 230, dtype=np.uint8)
        stim = Image.fromarray(arr, mode="RGB")
        # MAIA microperimetry: deep scotoma on left side (-3 deg), intact right (+3 deg) + PRL.
        mp_xy = np.array([[-3.0, 0.0], [3.0, 0.0], [0.0, 3.0], [0.0, -3.0]], dtype=np.float64)
        mp_db = np.array([0.0, 30.0, 28.0, 28.0], dtype=np.float64)
        percept_mp = eyemodel.render_prosthetic_percept(
            stim,
            implant_type="subretinal",
            grid_shape=(4, 4),
            fov_deg=8.0,
            age_years=72.0,
            locs_iii_grade=3.0,
            prl_offset_deg=(1.5, 0.0),
            microperimetry_xy_deg=mp_xy,
            microperimetry_db=mp_db,
            crosstalk_decay_deg=2.5,
            device="cpu",
            seed=0,
        )
        self.assertEqual(percept_mp.size, (32, 32))
        mp_arr = np.asarray(percept_mp, dtype=np.float32)
        self.assertGreater(float(mp_arr.max()), 0.0)

        # Temporal pulse-train fading under steady bright stimulation.
        frames = [stim] * 14
        seq = eyemodel.render_prosthetic_sequence(
            frames,
            dt_s=0.10,
            implant_type="subretinal",
            grid_shape=(4, 4),
            fov_deg=8.0,
            fading_tau_s=0.35,
            persistence_tau_s=0.04,
            fading_strength=0.85,
            device="cpu",
            seed=0,
        )
        self.assertEqual(len(seq), len(frames))
        means = [float(np.asarray(im, dtype=np.float32).mean()) for im in seq]
        self.assertGreater(max(means[:4]), 1.3 * means[-1])
