from dataclasses import asdict, dataclass
from typing import Any, Dict, Iterable, Optional


@dataclass
class RiskFusionConfig:
    imu_weight: float = 0.65
    vision_weight: float = 0.35
    medium_threshold: float = 0.40
    high_threshold: float = 0.70


@dataclass
class FusedRisk:
    risk_score: float
    risk_level: str
    imu_score: Optional[float]
    vision_score: Optional[float]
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


def fuse_risk(
        imu_score: Optional[float],
        vision_result: Optional[Dict[str, Any]],
        config: RiskFusionConfig = RiskFusionConfig()
) -> FusedRisk:

    vision_result = vision_result or {}

    imu = None if imu_score is None else clamp(float(imu_score))

    vision_raw = vision_result.get(
        "risk_score"
    )

    vision = None if vision_raw is None else clamp(float(vision_raw))

    total_weight = 0.0
    weighted_score = 0.0

    if imu is not None:
        weighted_score += imu * config.imu_weight
        total_weight += config.imu_weight

    if vision is not None:
        weighted_score += vision * config.vision_weight
        total_weight += config.vision_weight

    risk_score = (
        weighted_score / total_weight
        if total_weight > 0
        else 0.0
    )

    risk_score = clamp(risk_score)

    risk_level = level_from_score(
        risk_score,
        config
    )

    confidence_values = []

    if imu is not None:
        confidence_values.append(1.0)

    if "confidence" in vision_result:
        confidence_values.append(
            clamp(float(vision_result["confidence"]))
        )

    confidence = (
        sum(confidence_values) / len(confidence_values)
        if confidence_values
        else 0.0
    )

    explanation = vision_result.get(
        "explanation",
        "Risk is estimated from available IMU and visual signals."
    )

    recommended_action = vision_result.get(
        "recommended_action",
        "Monitor the person and check the surrounding environment."
    )

    return FusedRisk(
        risk_score=risk_score,
        risk_level=risk_level,
        imu_score=imu,
        vision_score=vision,
        hazards=normalize_hazards(
            vision_result.get("hazards")
        ),
        explanation=str(explanation),
        recommended_action=str(recommended_action),
        confidence=confidence
    )
