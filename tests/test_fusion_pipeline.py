"""Regression tests for the staged fall-detection and warning pipeline."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from experiments.batch_vision_experiment import (
    alert_type_to_event_label,
    alert_type_to_warning_label,
)
from fusion.doubao_vision import DoubaoVisionError, validate_vision_result
from fusion.fusion import RiskFusionConfig, fuse_risk
from fusion.imu_inference import load_imu_window, load_selected_threshold


def vision_result(score: float, risk_level: str) -> dict:
    """Build a complete cached-vision payload for focused fusion tests."""
    return {
        "risk_score": score,
        "risk_level": risk_level,
        "risk_type": "environmental_hazard",
        "posture": "sitting",
        "hazards": ["wet floor"],
        "image_fall_evidence": "none",
        "confidence": 0.9,
        "explanation": "A wet floor is visible.",
        "recommended_action": "Dry the floor.",
    }


class FusionDecisionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.config = RiskFusionConfig(
            fall_threshold=0.70,
            suspected_fall_threshold=0.40,
            scene_warning_threshold=0.70,
            scene_caution_threshold=0.40,
        )

    def test_visual_hazard_warns_without_declaring_fall(self) -> None:
        fused = fuse_risk(0.08, vision_result(0.82, "high"), self.config)

        self.assertEqual(fused.alert_type, "scene_warning")
        self.assertEqual(fused.alert_stage, "fall_warning")
        self.assertEqual(alert_type_to_event_label(fused.alert_type), 0)
        self.assertEqual(alert_type_to_warning_label(fused.alert_type), 1)

    def test_imu_fall_is_detected_with_normal_visual_score(self) -> None:
        fused = fuse_risk(0.83, vision_result(0.08, "low"), self.config)

        self.assertEqual(fused.alert_type, "fall_detected")
        self.assertEqual(alert_type_to_event_label(fused.alert_type), 1)
        self.assertEqual(alert_type_to_warning_label(fused.alert_type), 1)
        self.assertNotIn("Also address scene risk", fused.recommended_action)
        self.assertIn("immediately", fused.recommended_action)

    def test_suspected_fall_is_warning_but_not_confirmed_event(self) -> None:
        fused = fuse_risk(0.55, vision_result(0.08, "low"), self.config)

        self.assertEqual(fused.alert_type, "suspected_fall")
        self.assertEqual(alert_type_to_event_label(fused.alert_type), 0)
        self.assertEqual(alert_type_to_warning_label(fused.alert_type), 1)

    def test_threshold_order_is_validated(self) -> None:
        with self.assertRaises(ValueError):
            RiskFusionConfig(
                fall_threshold=0.30,
                suspected_fall_threshold=0.40,
            )


class InputValidationTests(unittest.TestCase):
    def test_vision_contract_is_normalized(self) -> None:
        result = vision_result(0.82, "HIGH")
        result["hazards"] = "wet floor"

        normalized = validate_vision_result(result)

        self.assertEqual(normalized["risk_level"], "high")
        self.assertEqual(normalized["hazards"], ["wet floor"])

    def test_incomplete_vision_contract_is_rejected(self) -> None:
        with self.assertRaises(DoubaoVisionError):
            validate_vision_result({"risk_score": 0.9})

    def test_imu_window_and_calibration_loaders(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            array_path = temp_path / "windows.npy"
            calibration_path = temp_path / "calibration.json"
            np.save(array_path, np.zeros((2, 128, 6), dtype=np.float32))
            calibration_path.write_text(
                json.dumps({"selected_threshold": 0.36}),
                encoding="utf-8"
            )

            window = load_imu_window(array_path, index=1)
            threshold, _ = load_selected_threshold(calibration_path)

        self.assertEqual(window.shape, (128, 6))
        self.assertAlmostEqual(threshold, 0.36)


if __name__ == "__main__":
    unittest.main()
