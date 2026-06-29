from dataclasses import asdict, dataclass
from typing import Any, Dict, Iterable, Optional


@dataclass
class RiskFusionConfig:
    fall_threshold: float = 0.70
    suspected_fall_threshold: float = 0.40
    scene_warning_threshold: float = 0.70
    scene_caution_threshold: float = 0.40
    medium_threshold: float = 0.40
    high_threshold: float = 0.70
    imu_weight: float = 0.65
    vision_weight: float = 0.35

    def __post_init__(self) -> None:
        thresholds = {
            "fall_threshold": self.fall_threshold,
            "suspected_fall_threshold": self.suspected_fall_threshold,
            "scene_warning_threshold": self.scene_warning_threshold,
            "scene_caution_threshold": self.scene_caution_threshold,
            "medium_threshold": self.medium_threshold,
            "high_threshold": self.high_threshold,
        }

        for name, value in thresholds.items():
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be between 0 and 1, got {value}.")

        if self.suspected_fall_threshold > self.fall_threshold:
            raise ValueError(
                "suspected_fall_threshold must not exceed fall_threshold."
            )

        if self.scene_caution_threshold > self.scene_warning_threshold:
            raise ValueError(
                "scene_caution_threshold must not exceed scene_warning_threshold."
            )

        if self.medium_threshold > self.high_threshold:
            raise ValueError("medium_threshold must not exceed high_threshold.")


@dataclass
class FusedRisk:
    risk_score: float
    risk_level: str
    alert_type: str
    alert_stage: str
    imu_score: Optional[float]
    vision_score: Optional[float]
    imu_decision: str
    vision_decision: str
    image_fall_evidence: str
    hazards: list[str]
    explanation: str
    recommended_action: str
    confidence: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, value))


def level_from_score(score: float, config: RiskFusionConfig) -> str:
    if score >= config.high_threshold:
        return "high"

    if score >= config.medium_threshold:
        return "medium"

    return "low"


def get_first_present(data: Dict[str, Any], keys: Iterable[str]) -> Any:
    for key in keys:
        if key in data and data[key] not in (None, ""):
            return data[key]

    return None


def normalize_hazards(hazards: Any) -> list[str]:
    if hazards is None:
        return []

    if isinstance(hazards, str):
        return [hazards]

    if isinstance(hazards, Iterable):
        return [
            str(item)
            for item in hazards
            if str(item).strip()
        ]

    return [str(hazards)]


def decision_from_score(
        score: Optional[float],
        high_threshold: float,
        medium_threshold: float
) -> str:
    if score is None:
        return "unknown"

    if score >= high_threshold:
        return "high"

    if score >= medium_threshold:
        return "medium"

    return "low"


def default_recommended_action(alert_type: str) -> str:
    if alert_type == "fall_detected":
        return "Check the person immediately and prepare emergency assistance."

    if alert_type == "suspected_fall":
        return "Confirm the person's status and review the recent motion sequence."

    if alert_type == "scene_warning":
        return "Remove visible hazards and remind the person to avoid unsafe movement."

    if alert_type == "scene_caution":
        return "Monitor the scene and reduce environmental fall risks."

    return "Continue monitoring."


def default_explanation(alert_type: str) -> str:
    if alert_type == "fall_detected":
        return "The IMU sequence indicates a likely fall event."

    if alert_type == "suspected_fall":
        return "The IMU sequence is abnormal but does not reach the high-confidence fall threshold."

    if alert_type == "scene_warning":
        return "The visual frame shows fall-risk factors while the IMU sequence is not fall-like."

    if alert_type == "scene_caution":
        return "The visual frame shows moderate fall-risk factors while motion appears normal."

    return "No strong fall event or scene warning is detected from the available signals."


def fuse_risk(
        imu_score: Optional[float],
        vision_result: Optional[Dict[str, Any]],
        config: Optional[RiskFusionConfig] = None
) -> FusedRisk:

    config = config or RiskFusionConfig()

    vision_result = vision_result or {}

    imu = None if imu_score is None else clamp(float(imu_score))

    vision_raw = get_first_present(
        vision_result,
        [
            "scene_risk_score",
            "risk_score",
            "warning_score",
        ]
    )

    vision = None if vision_raw is None else clamp(float(vision_raw))

    imu_decision = decision_from_score(
        imu,
        config.fall_threshold,
        config.suspected_fall_threshold
    )

    vision_decision = decision_from_score(
        vision,
        config.scene_warning_threshold,
        config.scene_caution_threshold
    )

    if imu_decision == "high":
        alert_type = "fall_detected"
        alert_stage = "fall_detection"
    elif imu_decision == "medium":
        alert_type = "suspected_fall"
        alert_stage = "fall_detection"
    elif vision_decision == "high":
        alert_type = "scene_warning"
        alert_stage = "fall_warning"
    elif vision_decision == "medium":
        alert_type = "scene_caution"
        alert_stage = "fall_warning"
    else:
        alert_type = "normal"
        alert_stage = "normal"

    # IMU and vision describe different questions: event dynamics vs. scene
    # warning. Use max pooling so a dangerous scene is not suppressed by normal
    # motion, and a motion fall is not suppressed by an uninformative frame.
    risk_score = clamp(
        max(
            imu or 0.0,
            vision or 0.0
        )
    )
    risk_level = level_from_score(risk_score, config)

    confidence_values = []

    if imu is not None:
        confidence_values.append(max(imu, 1.0 - imu))

    if "confidence" in vision_result:
        confidence_values.append(
            clamp(float(vision_result["confidence"]))
        )

    confidence = (
        sum(confidence_values) / len(confidence_values)
        if confidence_values
        else 0.0
    )

    image_fall_evidence = str(
        get_first_present(
            vision_result,
            [
                "image_fall_evidence",
                "fall_evidence",
            ]
        )
        or "unknown"
    )

    vision_explanation = vision_result.get("explanation")
    explanation = (
        f"{default_explanation(alert_type)} Vision note: {vision_explanation}"
        if vision_explanation
        else default_explanation(alert_type)
    )

    base_action = default_recommended_action(alert_type)
    vision_action = vision_result.get("recommended_action")

    if alert_stage == "fall_detection":
        if vision_decision in {"medium", "high"} and vision_action:
            recommended_action = (
                f"{base_action} Also address scene risk: {vision_action}"
            )
        else:
            recommended_action = base_action
    else:
        recommended_action = vision_action or base_action

    return FusedRisk(
        risk_score=risk_score,
        risk_level=risk_level,
        alert_type=alert_type,
        alert_stage=alert_stage,
        imu_score=imu,
        vision_score=vision,
        imu_decision=imu_decision,
        vision_decision=vision_decision,
        image_fall_evidence=image_fall_evidence,
        hazards=normalize_hazards(
            get_first_present(
                vision_result,
                [
                    "environmental_hazards",
                    "hazards",
                ]
            )
        ),
        explanation=str(explanation),
        recommended_action=str(recommended_action),
        confidence=confidence
    )
