"""Behavioral regressions for sparse video detection and CLI framing."""

from __future__ import annotations

import contextlib
import io
import json
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from main import main, parse_args
from src.config import VideoConfig
from src.core.vehicle_detector import VehicleDetection
from src.video.plate_probe_scheduler import PlateProbeScheduler
from src.video.tracking import TrackedVehicle, VehicleTracker


def _vehicle(*, reidentified: bool = False, bbox=(100, 100, 300, 250)) -> TrackedVehicle:
    return TrackedVehicle(
        track_id=1,
        detection=VehicleDetection(2, "car", 0.9, bbox),
        status="active", age_frames=1, hits=1, missed_frames=0,
        reidentified=reidentified,
    )


class SparseTrackerTests(unittest.TestCase):
    def test_skip_is_not_a_miss_but_measured_empty_frame_is(self) -> None:
        tracker = VehicleTracker(fps=30)
        first = tracker.advance([_vehicle().detection], frame_index=0)
        track_id = first[0].track_id
        for frame_index in range(1, 5):
            predicted = tracker.advance(
                None, frame_index=frame_index, frame_width=720,
                frame_height=1280,
            )
            self.assertEqual([item.track_id for item in predicted], [track_id])
            self.assertEqual(tracker.lost_track_ids, ())
        measured = tracker.advance([_vehicle().detection], frame_index=5)
        self.assertEqual(measured[0].track_id, track_id)
        self.assertEqual(tracker.counters["vehicle_detection_frames"], 2)
        self.assertEqual(tracker.counters["predict_only_frames"], 4)

        tracker.advance((), frame_index=6)
        self.assertEqual(tracker.lost_track_ids, (track_id,))
        for frame_index in range(7, 21):
            tracker.advance(None, frame_index=frame_index)
        self.assertEqual(tracker.lost_track_ids, (track_id,))
        tracker.advance(None, frame_index=21)
        self.assertEqual(tracker.removed_track_ids, (track_id,))
        self.assertEqual(tracker.history[track_id]["removal_reason"], "timeout")


class PlateSchedulerTests(unittest.TestCase):
    def test_cooldown_growth_and_reidentification(self) -> None:
        scheduler = PlateProbeScheduler(VideoConfig())
        vehicle = _vehicle()
        self.assertEqual(
            scheduler.due_tracks([vehicle], frame_index=0, detection_ran=False), set(),
        )
        self.assertEqual(
            scheduler.due_tracks([vehicle], frame_index=0, detection_ran=True), {1},
        )
        scheduler.record_probes({1}, frame_index=0)
        self.assertEqual(
            scheduler.due_tracks([vehicle], frame_index=4, detection_ran=True), set(),
        )

        best = SimpleNamespace(
            candidate=SimpleNamespace(
                vehicle_bbox=vehicle.detection.bbox, plate_confidence=0.9,
            ),
            quality=SimpleNamespace(total_score=0.9, sharpness_score=0.9),
        )
        buffer = Mock()
        buffer.eligible_count.return_value = 3
        buffer.selected.return_value = (best,)
        scheduler.record_crop(buffer, track_id=1, frame_index=0)
        self.assertEqual(
            scheduler.due_tracks([vehicle], frame_index=5, detection_ran=True), set(),
        )
        grown = _vehicle(bbox=(100, 100, 350, 300))
        self.assertEqual(
            scheduler.due_tracks([grown], frame_index=5, detection_ran=True), {1},
        )
        scheduler.record_probes({1}, frame_index=5)
        self.assertEqual(
            scheduler.due_tracks([_vehicle(reidentified=True)], frame_index=6, detection_ran=True),
            {1},
        )


class CLIProtocolTests(unittest.TestCase):
    def test_input_without_path_selects_engine(self) -> None:
        self.assertIsNone(parse_args(["--input"]).input)
        self.assertFalse(parse_args(["--input"]).render)

    def test_initial_file_does_not_print_plain_text_on_stdout(self) -> None:
        source = Path("sample.jpg")
        result = {
            "input": {"type": "image"},
            "summary": {
                "vehicles": 1, "vehicles_with_plate": 1,
                "vehicles_with_ocr": 1, "successful_results": 1,
            },
            "output_path": "out.json",
        }
        pipeline = Mock()
        pipeline.process_image.return_value = result
        stdout, stderr = io.StringIO(), io.StringIO()

        def run_engine(**kwargs: object) -> int:
            print(json.dumps({"event": "starting"}))
            print(json.dumps({"event": "ready"}))
            return 0

        with patch("main.ALPRPipeline", return_value=pipeline), patch(
            "src.engine.run_input_stream", side_effect=run_engine,
        ), patch.object(Path, "is_file", return_value=True), contextlib.redirect_stdout(
            stdout,
        ), contextlib.redirect_stderr(stderr):
            self.assertEqual(main(["--input", str(source)]), 0)

        self.assertEqual(
            [json.loads(line)["event"] for line in stdout.getvalue().splitlines()],
            ["starting", "ready"],
        )
        self.assertIn("Processed image", stderr.getvalue())


if __name__ == "__main__":
    unittest.main()
