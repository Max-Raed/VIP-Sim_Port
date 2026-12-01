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
import vipsim  # noqa: E402
from vipsim import eyemodel, filters  # noqa: E402


class TestEyemodelBridge(TestCase):
    def test_submodule_import_does_not_pull_torch_or_vision(self):
        code = (
            "import sys, vipsim\n"
            "m = vipsim.eyemodel\n"
            "print('torch' in sys.modules, 'vision' in sys.modules, 'eyemodel' in dir(vipsim))"
        )
        r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=ROOT)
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
            dict(defocus_D=float("nan"), image_width_px=64, horizontal_fov_deg=40.0),
            dict(defocus_D=1.0, image_width_px=0, horizontal_fov_deg=40.0),
            dict(defocus_D=1.0, image_width_px=64, horizontal_fov_deg=-10.0),
            dict(defocus_D=1.0, image_width_px=64, horizontal_fov_deg=40.0, pupil_diameter_mm=0.0),
            dict(defocus_D=1.0, image_width_px=64, horizontal_fov_deg=40.0, mode="invalid"),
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
