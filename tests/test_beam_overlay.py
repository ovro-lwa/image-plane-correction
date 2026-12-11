"""Tests for Phase 4 beam pointing overlays / warp-at-beam rows."""

from __future__ import annotations

import json
import sys
import tempfile
import time
import unittest
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from image_plane_correction.live_map import (  # noqa: E402
    load_tiptilt_npz,
    parse_beam_pointing_payload,
)
from image_plane_correction.viz.beam_overlay import (  # noqa: E402
    beam_row_from_record,
    build_beam_overlay,
    collect_beam_rows,
    load_demo_pointings,
)
from image_plane_correction.viz.dewarp_map_app import create_app  # noqa: E402

# Synthetic pointings for unit tests only (not the empty ops demo fixture).
_TEST_POINTINGS = {
    "beams": {
        "1": {
            "timestamp": 1890000000.0,
            "unit": "deg",
            "value": {"nominal": {"az_deg": 120.0, "el_deg": 45.0}},
        },
        "3": {
            "timestamp": 1890000000.0,
            "unit": "deg",
            "value": {
                "nominal": {"az_deg": 200.0, "el_deg": 55.0},
                "commanded_by_frequency_mhz": {
                    "55": {"az_deg": 201.5, "el_deg": 54.2}
                },
            },
        },
        "5": {
            "timestamp": 1000.0,
            "unit": "deg",
            "value": {"nominal": {"az_deg": 30.0, "el_deg": 70.0}},
        },
    }
}


def _write_test_pointings(path: Path) -> None:
    path.write_text(json.dumps(_TEST_POINTINGS), encoding="utf-8")


def _write_fixture_npz(path: Path) -> None:
    az = np.linspace(0.0, 360.0, 37)
    el = np.linspace(0.0, 90.0, 19)
    az_grid, el_grid = np.meshgrid(az, el, indexing="xy")
    dra = 0.1 * (az_grid - 180.0)
    ddec = 0.2 * (el_grid - 45.0)
    np.savez(
        path,
        az_deg=az,
        el_deg=el,
        dra_arcsec=dra,
        ddec_arcsec=ddec,
        obstime_unix=np.array(1_700_000_000.0),
    )


class TestBeamOverlay(unittest.TestCase):
    def test_load_demo_and_collect_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            pointing_path = Path(tmp) / "pointings.json"
            _write_test_pointings(pointing_path)
            demo = load_demo_pointings(pointing_path)
            self.assertEqual(set(demo), {1, 3, 5})

            path = Path(tmp) / "warp_55MHz.npz"
            _write_fixture_npz(path)
            tip = load_tiptilt_npz(path)
            # Warp obstime is 1.7e9; freeze now so the map is fresh (<120 s).
            now = 1_700_000_010.0
            rows = collect_beam_rows(
                frequency_mhz=55,
                tip=tip,
                max_age_sec=120.0,
                demo_pointings=demo,
                now=now,
            )
        by_beam = {r.beam: r for r in rows}
        self.assertEqual(by_beam[1].status, "not applied")
        self.assertFalse(by_beam[1].uses_commanded)
        self.assertEqual(by_beam[1].display_az_deg, 120.0)
        self.assertAlmostEqual(by_beam[1].age_sec, 10.0, places=3)
        self.assertEqual(by_beam[3].status, "applied")
        self.assertTrue(by_beam[3].uses_commanded)
        self.assertEqual(by_beam[3].display_az_deg, 201.5)
        self.assertEqual(by_beam[3].nominal_az_deg, 200.0)
        self.assertIsNotNone(by_beam[3].shift_arcsec)
        # Beam 5 has an old pointing timestamp but a fresh warp → not applied.
        self.assertEqual(by_beam[5].status, "not applied")

        # Same rows with an aged-out warp → stale (age is warp correction age).
        stale_rows = collect_beam_rows(
            frequency_mhz=55,
            tip=tip,
            max_age_sec=120.0,
            demo_pointings=demo,
            now=1_700_000_200.0,
        )
        self.assertTrue(all(r.status == "stale" for r in stale_rows))
        self.assertAlmostEqual(stale_rows[0].age_sec, 200.0, places=3)

    def test_missing_pointing_row(self):
        with tempfile.TemporaryDirectory() as tmp:
            pointing_path = Path(tmp) / "pointings.json"
            _write_test_pointings(pointing_path)
            demo = load_demo_pointings(pointing_path)
        rows = collect_beam_rows(
            frequency_mhz=55,
            tip=None,
            demo_pointings=demo,
            demo_beam_numbers=[1, 99],
            now=1890000010.0,
        )
        by_beam = {r.beam: r for r in rows}
        self.assertEqual(by_beam[1].status, "not applied")
        self.assertEqual(by_beam[99].status, "not applied")
        self.assertIsNone(by_beam[99].display_az_deg)
        self.assertIsNone(by_beam[99].age_sec)

    def test_discover_failure_falls_back_to_pointing_keys(self):
        def boom(*, type, age_limit):
            raise RuntimeError("etcd too large")

        rows = collect_beam_rows(
            frequency_mhz=55,
            tip=None,
            max_age_sec=float("inf"),
            discover_recorders=boom,
            list_pointing_beams=lambda: [1, 3],
            read_pointing=lambda beam: None,
            now=1890000010.0,
        )
        self.assertEqual([r.beam for r in rows], [1, 3])
        self.assertTrue(all(r.status == "not applied" for r in rows))

    def test_radec_uses_pointing_epoch_not_map_epoch(self):
        from image_plane_correction.viz.dewarp_map_app import azel_to_radec

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "warp_55MHz.npz"
            _write_fixture_npz(path)  # map epoch 1.7e9
            tip = load_tiptilt_npz(path)
        pointing_epoch = 1_700_003_600.0  # one hour after the map
        record = parse_beam_pointing_payload(
            {
                "timestamp": pointing_epoch - 15.0,
                "value": {
                    "epoch_unix": pointing_epoch,
                    "nominal": {"az_deg": 120.0, "el_deg": 45.0},
                },
            },
            beam=4,
        )
        row = beam_row_from_record(
            record, frequency_mhz=55, tip=tip, max_age_sec=float("inf"),
            now=pointing_epoch,
        )
        ra_ok, dec_ok = azel_to_radec(120.0, 45.0, obstime_unix=pointing_epoch)
        ra_map, _dec_map = azel_to_radec(120.0, 45.0, obstime_unix=tip.obstime_unix)
        self.assertAlmostEqual(row.display_ra_deg, float(ra_ok), places=6)
        self.assertAlmostEqual(row.display_dec_deg, float(dec_ok), places=6)
        # The old map-epoch conversion would be ~15 deg off after an hour.
        self.assertGreater(abs(float(ra_map) - row.display_ra_deg), 10.0)
        self.assertEqual((row.nominal_ra_deg, row.nominal_dec_deg),
                         (row.display_ra_deg, row.display_dec_deg))

    def test_published_radec_and_status_win(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "warp_55MHz.npz"
            _write_fixture_npz(path)
            tip = load_tiptilt_npz(path)

        def record(status):
            return parse_beam_pointing_payload(
                {
                    "timestamp": 1_700_000_000.0,
                    "value": {
                        "nominal": {"az_deg": 200.0, "el_deg": 55.0,
                                    "ra_deg": 150.0, "dec_deg": 20.0},
                        "commanded_by_frequency_mhz": {
                            "55": {"az_deg": 201.5, "el_deg": 54.2,
                                   "ra_deg": 150.2, "dec_deg": 20.1},
                        },
                        "tiptilt": {"status": status,
                                    "by_frequency_mhz": {"55": {"status": status}}},
                    },
                },
                beam=3,
            )

        rows = {
            status: beam_row_from_record(
                record(status), frequency_mhz=55, tip=tip, max_age_sec=120.0,
                now=1_700_000_010.0,
            )
            for status in ("applied", "held", "uncorrected")
        }
        self.assertEqual(rows["applied"].status, "applied")
        self.assertEqual(rows["held"].status, "held")
        # Commanded (zero-shift) pointing is not reported as applied.
        self.assertEqual(rows["uncorrected"].status, "not applied")
        self.assertEqual((rows["applied"].display_ra_deg, rows["applied"].display_dec_deg),
                         (150.2, 20.1))
        self.assertEqual((rows["applied"].nominal_ra_deg, rows["applied"].nominal_dec_deg),
                         (150.0, 20.0))

    def test_shift_sampled_at_target_moved_to_map_epoch(self):
        from image_plane_correction.viz.dewarp_map_app import radec_to_azel, zenith_ra_deg

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "warp_55MHz.npz"
            _write_fixture_npz(path)
            tip = load_tiptilt_npz(path)
        # Target 20 deg west of the map-epoch meridian, so it is up at the map epoch.
        ra0 = (zenith_ra_deg(tip.obstime_unix) - 20.0) % 360.0
        rec = parse_beam_pointing_payload(
            {
                "timestamp": 1_700_001_800.0,
                "value": {"nominal": {"az_deg": 1.0, "el_deg": 1.0,
                                      "ra_deg": ra0, "dec_deg": 30.0}},
            },
            beam=1,
        )
        row = beam_row_from_record(rec, frequency_mhz=55, tip=tip,
                                   max_age_sec=float("inf"), now=1_700_001_800.0)
        az, el = radec_to_azel(ra0, 30.0, obstime_unix=tip.obstime_unix)
        dra, ddec, outside = tip.sample(float(az), float(el))
        self.assertFalse(outside)
        # Sampling at the published az/el (1, 1) would give a different shift.
        self.assertNotAlmostEqual(tip.sample(1.0, 1.0)[0], dra, places=3)
        self.assertAlmostEqual(row.dra_arcsec, dra, places=6)
        self.assertAlmostEqual(row.ddec_arcsec, ddec, places=6)

    def test_build_overlay_and_app_demo(self):
        pytest.importorskip("holoviews")
        pytest.importorskip("panel")
        with tempfile.TemporaryDirectory() as tmp:
            pointing_path = Path(tmp) / "pointings.json"
            _write_test_pointings(pointing_path)
            demo = load_demo_pointings(pointing_path)
            path = Path(tmp) / "warp_55MHz.npz"
            _write_fixture_npz(path)
            tip = load_tiptilt_npz(path)
            rows = collect_beam_rows(
                frequency_mhz=55,
                tip=tip,
                demo_pointings=demo,
                now=1890000010.0,
            )
            overlay = build_beam_overlay(
                rows,
                obstime_unix=float(tip.obstime_unix),
                central_ra_deg=0.0,
            )
            self.assertIsNotNone(overlay)

            fresh = load_demo_pointings(pointing_path)
            for beam, rec in list(fresh.items()):
                fresh[beam] = type(rec)(
                    beam=rec.beam,
                    timestamp=time.time() if beam != 5 else time.time() - 1000.0,
                    nominal_az_deg=rec.nominal_az_deg,
                    nominal_el_deg=rec.nominal_el_deg,
                    commanded_by_frequency_mhz=dict(rec.commanded_by_frequency_mhz),
                    unit=rec.unit,
                )
            app = create_app(
                warp_path=path,
                frequency_mhz=55,
                poll_seconds=60.0,
                demo_pointings_path=pointing_path,
            )
            app._demo_pointings = fresh
            self.assertTrue(app.refresh_beams(force=True))
            app._compose_plot()
            self.assertIsNotNone(app._plot_obj)
            self.assertIn("dr1", app.beam_table_html)
            self.assertIn("dr3", app.beam_table_html)
            self.assertIn(">RA</th>", app.beam_table_html)
            self.assertIn(">Dec</th>", app.beam_table_html)
            layout = app.panel()
            self.assertIsNotNone(layout)


if __name__ == "__main__":
    unittest.main()
