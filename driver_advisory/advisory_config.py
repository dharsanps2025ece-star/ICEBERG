"""Configuration and rule tables for the standalone Driver Advisory & Speed Engine."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict


@dataclass(frozen=True)
class HazardSpeedRule:
    """Speed cap rule for a specific road hazard class."""

    target_speed_kmh: int
    near_speed_kmh: int  # Lower cap when hazard is large / close in bottom of frame
    advisory_level: str  # "CAUTION", "SLOW_DOWN", "CRITICAL_SLOW"
    label: str


def default_hazard_rules() -> Dict[str, HazardSpeedRule]:
    """Rule-based speed caps (km/h) per normalized hazard class from road_ai_module."""
    return {
        "pothole": HazardSpeedRule(
            target_speed_kmh=30,
            near_speed_kmh=20,
            advisory_level="SLOW_DOWN",
            label="Pothole ahead",
        ),
        "alligator_crack": HazardSpeedRule(
            target_speed_kmh=35,
            near_speed_kmh=25,
            advisory_level="SLOW_DOWN",
            label="Severe alligator cracking",
        ),
        "longitudinal_crack": HazardSpeedRule(
            target_speed_kmh=42,
            near_speed_kmh=35,
            advisory_level="CAUTION",
            label="Longitudinal road crack",
        ),
        "transverse_crack": HazardSpeedRule(
            target_speed_kmh=40,
            near_speed_kmh=32,
            advisory_level="CAUTION",
            label="Transverse road crack",
        ),
        "other_road_damage": HazardSpeedRule(
            target_speed_kmh=40,
            near_speed_kmh=30,
            advisory_level="CAUTION",
            label="Road surface damage",
        ),
        "speed_breaker": HazardSpeedRule(
            target_speed_kmh=20,
            near_speed_kmh=15,
            advisory_level="SLOW_DOWN",
            label="Speed breaker ahead",
        ),
        "rumbler_strip": HazardSpeedRule(
            target_speed_kmh=30,
            near_speed_kmh=25,
            advisory_level="CAUTION",
            label="Rumbler strips ahead",
        ),
        "construction_cone": HazardSpeedRule(
            target_speed_kmh=30,
            near_speed_kmh=20,
            advisory_level="SLOW_DOWN",
            label="Construction zone cones ahead",
        ),
        "construction_machinery": HazardSpeedRule(
            target_speed_kmh=25,
            near_speed_kmh=15,
            advisory_level="CRITICAL_SLOW",
            label="Road construction machinery ahead",
        ),
        "construction_worker_vest": HazardSpeedRule(
            target_speed_kmh=25,
            near_speed_kmh=15,
            advisory_level="CRITICAL_SLOW",
            label="Road workers ahead",
        ),
        "construction_worker_helmet": HazardSpeedRule(
            target_speed_kmh=25,
            near_speed_kmh=15,
            advisory_level="CRITICAL_SLOW",
            label="Road workers ahead",
        ),
        "waterlogging_candidate": HazardSpeedRule(
            target_speed_kmh=25,
            near_speed_kmh=15,
            advisory_level="SLOW_DOWN",
            label="Possible waterlogging ahead",
        ),
        "animal_obstruction": HazardSpeedRule(
            target_speed_kmh=20,
            near_speed_kmh=10,
            advisory_level="CRITICAL_SLOW",
            label="Animal in driving lane",
        ),
        "vehicle_obstruction_candidate": HazardSpeedRule(
            target_speed_kmh=20,
            near_speed_kmh=10,
            advisory_level="CRITICAL_SLOW",
            label="Stationary vehicle in lane",
        ),
        "pedestrian_obstruction_candidate": HazardSpeedRule(
            target_speed_kmh=20,
            near_speed_kmh=10,
            advisory_level="CRITICAL_SLOW",
            label="Pedestrian in driving lane",
        ),
        "motorcycle_obstruction_candidate": HazardSpeedRule(
            target_speed_kmh=25,
            near_speed_kmh=15,
            advisory_level="CRITICAL_SLOW",
            label="Two-wheeler obstruction in lane",
        ),
        "bicycle_obstruction_candidate": HazardSpeedRule(
            target_speed_kmh=25,
            near_speed_kmh=15,
            advisory_level="CRITICAL_SLOW",
            label="Cyclist in driving lane",
        ),
        "bus_obstruction_candidate": HazardSpeedRule(
            target_speed_kmh=20,
            near_speed_kmh=10,
            advisory_level="CRITICAL_SLOW",
            label="Heavy vehicle obstruction ahead",
        ),
        "truck_obstruction_candidate": HazardSpeedRule(
            target_speed_kmh=20,
            near_speed_kmh=10,
            advisory_level="CRITICAL_SLOW",
            label="Truck obstruction ahead",
        ),
    }


@dataclass
class AdvisoryConfig:
    """Top-level configuration for speed suggestion calculation."""

    base_speed_kmh: int = 50
    min_speed_kmh: int = 10
    min_confidence: float = 0.30
    default_frame_width: int = 1280
    default_frame_height: int = 720
    # Normalized y2 >= near_y_threshold or area ratio >= near_area_threshold triggers near_speed_kmh
    near_y_threshold: float = 0.72
    near_area_threshold: float = 0.04
    # Hold a reduced speed for N frames after a hazard disappears to prevent dashboard flicker
    hazard_hold_frames: int = 8
    rules: Dict[str, HazardSpeedRule] = field(default_factory=default_hazard_rules)
