"""Additional live domain simulators for Smart Manufacturing and E-Commerce Ops."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional
import numpy as np
import pandas as pd

from .schemas import VariableSpec


MANUFACTURING_SPECS: List[VariableSpec] = [
    VariableSpec(
        id="ambient_temp_c",
        label="Ambient Floor Temp",
        unit="°C",
        role="exogenous",
        actionable=False,
        min_bound=18.0,
        max_bound=44.0,
        cost_per_pct_change=99.0,
        preferred_direction="either",
    ),
    VariableSpec(
        id="maintenance_skipped",
        label="Skipped Lubrication",
        unit="flag",
        role="event",
        actionable=True,
        min_bound=0.0,
        max_bound=1.0,
        cost_per_pct_change=0.40,
        preferred_direction="decrease",
    ),
    VariableSpec(
        id="coolant_pressure_bar",
        label="Coolant Pressure",
        unit="bar",
        role="lever",
        actionable=True,
        min_bound=30.0,
        max_bound=110.0,
        cost_per_pct_change=0.65,
        preferred_direction="increase",
    ),
    VariableSpec(
        id="spindle_rpm",
        label="Spindle Speed",
        unit="RPM",
        role="lever",
        actionable=True,
        min_bound=1200.0,
        max_bound=4200.0,
        cost_per_pct_change=1.20,
        preferred_direction="decrease",
    ),
    VariableSpec(
        id="bearing_friction",
        label="Bearing Friction",
        unit="idx",
        role="mediator",
        actionable=False,
        min_bound=5.0,
        max_bound=98.0,
        cost_per_pct_change=99.0,
        preferred_direction="decrease",
    ),
    VariableSpec(
        id="machine_temp_c",
        label="Machine Temperature",
        unit="°C",
        role="mediator",
        actionable=False,
        min_bound=35.0,
        max_bound=120.0,
        cost_per_pct_change=99.0,
        preferred_direction="decrease",
    ),
    VariableSpec(
        id="housing_fan_power",
        label="External Fan Speed",
        unit="%",
        role="symptom_trap",
        actionable=True,
        min_bound=15.0,
        max_bound=100.0,
        cost_per_pct_change=0.75,
        preferred_direction="decrease",
    ),
    VariableSpec(
        id="vibration_alarm_score",
        label="Vibration Sensor Alert",
        unit="%",
        role="symptom_trap",
        actionable=True,
        min_bound=1.0,
        max_bound=100.0,
        cost_per_pct_change=0.70,
        preferred_direction="decrease",
    ),
    VariableSpec(
        id="failure_probability",
        label="Line Failure Risk",
        unit="prob",
        role="target",
        actionable=False,
        min_bound=0.0,
        max_bound=1.0,
        cost_per_pct_change=99.0,
        preferred_direction="decrease",
    ),
]


ECOMMERCE_SPECS: List[VariableSpec] = [
    VariableSpec(
        id="visitor_traffic",
        label="Shopper Traffic",
        unit="req/m",
        role="exogenous",
        actionable=False,
        min_bound=200.0,
        max_bound=1500.0,
        cost_per_pct_change=99.0,
        preferred_direction="either",
    ),
    VariableSpec(
        id="promo_discount_bug",
        label="Promo Bug (v3.1)",
        unit="flag",
        role="event",
        actionable=True,
        min_bound=0.0,
        max_bound=1.0,
        cost_per_pct_change=0.35,
        preferred_direction="decrease",
    ),
    VariableSpec(
        id="db_read_replicas",
        label="Checkout DB Replicas",
        unit="nodes",
        role="lever",
        actionable=True,
        min_bound=2.0,
        max_bound=10.0,
        cost_per_pct_change=0.75,
        preferred_direction="increase",
    ),
    VariableSpec(
        id="payment_gateway_timeout_ms",
        label="Payment Timeout",
        unit="ms",
        role="lever",
        actionable=True,
        min_bound=1000.0,
        max_bound=5000.0,
        cost_per_pct_change=0.55,
        preferred_direction="increase",
    ),
    VariableSpec(
        id="checkout_latency_ms",
        label="Checkout Delay",
        unit="ms",
        role="mediator",
        actionable=False,
        min_bound=140.0,
        max_bound=5000.0,
        cost_per_pct_change=99.0,
        preferred_direction="decrease",
    ),
    VariableSpec(
        id="support_ticket_volume",
        label="Support Tickets",
        unit="tix",
        role="symptom_trap",
        actionable=True,
        min_bound=1.0,
        max_bound=150.0,
        cost_per_pct_change=0.80,
        preferred_direction="decrease",
    ),
    VariableSpec(
        id="cart_abandonment_pct",
        label="Cart Abandonment",
        unit="%",
        role="symptom_trap",
        actionable=True,
        min_bound=2.0,
        max_bound=95.0,
        cost_per_pct_change=0.85,
        preferred_direction="decrease",
    ),
    VariableSpec(
        id="failure_probability",
        label="Checkout Failure Risk",
        unit="prob",
        role="target",
        actionable=False,
        min_bound=0.0,
        max_bound=1.0,
        cost_per_pct_change=99.0,
        preferred_direction="decrease",
    ),
]


@dataclass
class ManufacturingControls:
    regime: str = "healthy"
    maintenance_skipped: float = 0.0
    coolant_pressure_bar: float = 84.0
    spindle_rpm: float = 2400.0
    ambient_base_c: float = 24.5


class SmartManufacturingSimulator:
    """CNC / Turbine predictive maintenance twin matching SNH-AI-01's industrial framing."""

    specs = MANUFACTURING_SPECS
    scenario_name = "Smart Manufacturing Line"

    def __init__(self, seed: int = 77) -> None:
        self.rng = np.random.default_rng(seed)
        self.controls = ManufacturingControls()
        self.step_idx = 0
        self.records: List[Dict[str, float | int | str]] = []
        self.events: List[Dict[str, float | int | str]] = []
        self.bootstrap_initial_history()

    @staticmethod
    def _sigmoid(x: float) -> float:
        return float(1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0))))

    def _record_event(self, step: int, event_type: str, description: str) -> None:
        self.events.append(
            {
                "step": step,
                "timestamp": f"T+{step:04d}m",
                "event_type": event_type,
                "description": description,
            }
        )

    def bootstrap_initial_history(self) -> None:
        self.records.clear()
        self.events.clear()
        self.step_idx = 0
        self.controls = ManufacturingControls()

        for i in range(170):
            if i == 75:
                self._record_event(i, "calibration", "Scheduled coolant & spindle speed sweep")
            if 90 <= i < 118:
                if i == 90:
                    self._record_event(i, "maintenance_alert", "Brief lubrication skip during shift change")
                self.controls.maintenance_skipped = 1.0
            elif i == 118:
                self.controls.maintenance_skipped = 0.0
                self._record_event(i, "lubrication_done", "Restored bearing lubrication cycle")
            self.step(explore_knobs=True)

        self.controls = ManufacturingControls()
        for _ in range(25):
            self.step(explore_knobs=False)

    def step(self, explore_knobs: bool = False) -> Dict[str, float | int | str]:
        t = self.step_idx
        self.step_idx += 1

        ambient = float(np.clip(self.controls.ambient_base_c + 3.2 * np.sin(t / 15.0) + self.rng.normal(0, 1.2), 18.0, 43.0))
        if explore_knobs:
            coolant = float(np.clip(self.controls.coolant_pressure_bar + self.rng.uniform(-38.0, 22.0), 34.0, 108.0))
            rpm = float(np.clip(self.controls.spindle_rpm + self.rng.uniform(-900.0, 1100.0), 1300.0, 4000.0))
        else:
            coolant = float(np.clip(self.controls.coolant_pressure_bar + self.rng.normal(0, 1.2), 30.0, 110.0))
            rpm = float(np.clip(self.controls.spindle_rpm + self.rng.normal(0, 30.0), 1200.0, 4200.0))

        # Bearing friction rises sharply when coolant pressure drops or lubrication is skipped
        coolant_deficit = max(0.0, 92.0 - coolant)
        friction = float(
            np.clip(
                14.0
                + 0.62 * coolant_deficit
                + 0.0065 * (rpm - 1200.0)
                + 18.0 * self.controls.maintenance_skipped
                + self.rng.normal(0, 1.6),
                8.0,
                96.0,
            )
        )

        # Machine temperature follows friction + ambient confounder
        machine_temp = float(
            np.clip(
                30.0 + 0.52 * ambient + 0.78 * friction + 0.002 * rpm + self.rng.normal(0, 1.4),
                38.0,
                118.0,
            )
        )

        # Symptom traps: external fan & vibration alarm react to temperature & ambient, don't cure bearings
        fan_power = float(
            np.clip(
                12.0 + 0.85 * (machine_temp - 40.0) + 0.45 * (ambient - 20.0) + self.rng.normal(0, 3.8),
                15.0,
                99.0,
            )
        )
        vibration = float(
            np.clip(
                100.0 * self._sigmoid(-4.2 + 0.068 * (machine_temp - 55.0) + 0.0005 * rpm) + self.rng.normal(0, 4.8),
                1.0,
                98.0,
            )
        )

        fail_logit = -6.1 + 0.065 * friction + 0.036 * (machine_temp - 42.0) + self.rng.normal(0, 0.12)
        failure_prob = float(np.clip(self._sigmoid(fail_logit), 0.008, 0.99))

        rec: Dict[str, float | int | str] = {
            "step": t,
            "timestamp": f"T+{t:04d}m",
            "regime": self.controls.regime,
            "ambient_temp_c": round(ambient, 2),
            "maintenance_skipped": round(self.controls.maintenance_skipped, 2),
            "coolant_pressure_bar": round(coolant, 2),
            "spindle_rpm": round(rpm, 1),
            "bearing_friction": round(friction, 2),
            "machine_temp_c": round(machine_temp, 2),
            "housing_fan_power": round(fan_power, 2),
            "vibration_alarm_score": round(vibration, 2),
            "failure_probability": round(failure_prob, 4),
        }
        self.records.append(rec)
        return rec

    def trigger_scenario(self, action: str, steps: int = 45) -> str:
        if action == "healthy_baseline":
            self.bootstrap_initial_history()
            return "Reset manufacturing line to healthy operating parameters."
        if action == "bad_deploy":
            self.controls.regime = "incident_coolant_drop"
            self.controls.coolant_pressure_bar = 44.0
            self.controls.maintenance_skipped = 1.0
            self._record_event(self.step_idx, "coolant_drop", "Coolant pump pressure dropped & lubrication skipped")
            for _ in range(steps):
                self.step(explore_knobs=False)
            return "Simulated coolant pressure drop & skipped lubrication; machine temp & failure risk surged."
        if action == "traffic_surge":
            self.controls.regime = "incident_heavy_load"
            self.controls.spindle_rpm = 3850.0
            self.controls.ambient_base_c = 34.5
            self.controls.coolant_pressure_bar = 54.0
            self._record_event(self.step_idx, "heavy_batch", "High-RPM heavy batch + factory heatwave")
            for _ in range(steps):
                self.step(explore_knobs=False)
            return "Simulated high-RPM production surge under elevated ambient heat."
        if action == "cache_stampede":
            return self.trigger_scenario("bad_deploy", steps=steps)
        if action == "step_tick":
            for _ in range(max(1, min(steps, 10))):
                self.step(explore_knobs=False)
            return "Advanced manufacturing telemetry."
        raise ValueError(f"Unsupported action: {action}")

    def apply_remediations(self, actions: Dict[str, float], steps: int = 30) -> str:
        parts: List[str] = []
        for lever, val in actions.items():
            if lever == "coolant_pressure_bar":
                self.controls.coolant_pressure_bar = float(np.clip(val, 30.0, 110.0))
            elif lever == "spindle_rpm":
                self.controls.spindle_rpm = float(np.clip(val, 1200.0, 4200.0))
            elif lever == "maintenance_skipped":
                self.controls.maintenance_skipped = float(np.clip(val, 0.0, 1.0))
            parts.append(f"{lever}={val:.2f}")
        self.controls.regime = "remediated"
        joined = ", ".join(parts)
        self._record_event(self.step_idx, "remediation_applied", f"Applied maintenance fix: {joined}")
        for _ in range(steps):
            self.step(explore_knobs=False)
        return f"Applied [{joined}] to manufacturing line."

    def get_dataframe(self, window: Optional[int] = None) -> pd.DataFrame:
        df = pd.DataFrame(self.records)
        if window is not None and len(df) > window:
            return df.iloc[-window:].reset_index(drop=True)
        return df


@dataclass
class EcommerceControls:
    regime: str = "healthy"
    promo_discount_bug: float = 0.0
    db_read_replicas: float = 5.0
    payment_gateway_timeout_ms: float = 2800.0
    traffic_base: float = 480.0


class EcommerceSimulator:
    """Live interactive E-Commerce Checkout & Payment digital twin."""

    specs = ECOMMERCE_SPECS
    scenario_name = "E-Commerce Checkout Ops"

    def __init__(self, seed: int = 99) -> None:
        self.rng = np.random.default_rng(seed)
        self.controls = EcommerceControls()
        self.step_idx = 0
        self.records: List[Dict[str, float | int | str]] = []
        self.events: List[Dict[str, float | int | str]] = []
        self.bootstrap_initial_history()

    @staticmethod
    def _sigmoid(x: float) -> float:
        return float(1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0))))

    def _record_event(self, step: int, event_type: str, description: str) -> None:
        self.events.append(
            {
                "step": step,
                "timestamp": f"T+{step:04d}m",
                "event_type": event_type,
                "description": description,
            }
        )

    def bootstrap_initial_history(self) -> None:
        self.records.clear()
        self.events.clear()
        self.step_idx = 0
        self.controls = EcommerceControls()

        for i in range(170):
            if i == 70:
                self._record_event(i, "replica_test", "Autoscaler & payment timeout tuning sweep")
            if 90 <= i < 118:
                if i == 90:
                    self._record_event(i, "promo_canary", "Canary promo v3.1 stress window")
                self.controls.promo_discount_bug = 1.0
                self.controls.traffic_base = 650.0
            elif i == 118:
                self.controls.promo_discount_bug = 0.0
                self.controls.traffic_base = 480.0
                self._record_event(i, "rollback", "Promo v3.1 canary ended")
            self.step(explore_knobs=True)

        self.controls = EcommerceControls()
        for _ in range(25):
            self.step(explore_knobs=False)

    def step(self, explore_knobs: bool = False) -> Dict[str, float | int | str]:
        t = self.step_idx
        self.step_idx += 1

        traffic = float(np.clip(self.controls.traffic_base + 110.0 * np.sin(t / 12.0) + self.rng.normal(0, 38.0), 210.0, 1450.0))
        if explore_knobs:
            replicas = float(np.clip(self.controls.db_read_replicas + self.rng.uniform(-2.8, 4.2), 2.0, 9.5))
            timeout_ms = float(np.clip(self.controls.payment_gateway_timeout_ms + self.rng.uniform(-1400.0, 1600.0), 1200.0, 4600.0))
        else:
            replicas = float(np.clip(self.controls.db_read_replicas + self.rng.normal(0, 0.08), 2.0, 10.0))
            timeout_ms = float(np.clip(self.controls.payment_gateway_timeout_ms + self.rng.normal(0, 20.0), 1000.0, 5000.0))

        load_per_rep = (traffic * (1.0 + 0.72 * self.controls.promo_discount_bug)) / max(1.5, replicas)
        knee = 28.0 * (max(0.0, load_per_rep - 135.0) ** 1.15)
        latency_ms = float(np.clip(210.0 + 1.55 * load_per_rep + knee + self.rng.normal(0, 35.0), 160.0, 4800.0))

        # Symptom traps
        tickets = float(np.clip(4.0 + 0.022 * traffic + 0.024 * latency_ms + self.rng.normal(0, 6.2), 1.0, 145.0))
        abandon = float(np.clip(7.0 + 0.017 * latency_ms + 0.015 * traffic + self.rng.normal(0, 3.8), 2.0, 94.0))

        margin = (latency_ms - 0.58 * timeout_ms) / 360.0
        fail_logit = -2.75 + 1.45 * margin + 1.2 * self.controls.promo_discount_bug + self.rng.normal(0, 0.14)
        failure_prob = float(np.clip(self._sigmoid(fail_logit), 0.008, 0.98))

        rec: Dict[str, float | int | str] = {
            "step": t,
            "timestamp": f"T+{t:04d}m",
            "regime": self.controls.regime,
            "visitor_traffic": round(traffic, 1),
            "promo_discount_bug": round(self.controls.promo_discount_bug, 2),
            "db_read_replicas": round(replicas, 2),
            "payment_gateway_timeout_ms": round(timeout_ms, 1),
            "checkout_latency_ms": round(latency_ms, 1),
            "support_ticket_volume": round(tickets, 1),
            "cart_abandonment_pct": round(abandon, 1),
            "failure_probability": round(failure_prob, 4),
        }
        self.records.append(rec)
        return rec

    def trigger_scenario(self, action: str, steps: int = 45) -> str:
        if action == "healthy_baseline":
            self.bootstrap_initial_history()
            return "Reset E-Commerce checkout system to healthy traffic."
        if action == "bad_deploy":
            self.controls.regime = "incident_promo_bug"
            self.controls.promo_discount_bug = 1.0
            self.controls.db_read_replicas = 3.0
            self.controls.traffic_base = 760.0
            self._record_event(self.step_idx, "promo_bug_deploy", "Released promo code v3.1 introducing slow cart queries")
            for _ in range(steps):
                self.step(explore_knobs=False)
            return "Simulated buggy promo release; checkout delay and failure risk spiked."
        if action == "traffic_surge":
            self.controls.regime = "incident_flash_sale"
            self.controls.traffic_base = 1150.0
            self.controls.db_read_replicas = 3.0
            self.controls.payment_gateway_timeout_ms = 1750.0
            self._record_event(self.step_idx, "flash_sale_surge", "Flash-sale shopper surge overwhelming checkout replicas")
            for _ in range(steps):
                self.step(explore_knobs=False)
            return "Simulated flash-sale shopper surge."
        if action == "cache_stampede":
            return self.trigger_scenario("bad_deploy", steps=steps)
        if action == "step_tick":
            for _ in range(max(1, min(steps, 10))):
                self.step(explore_knobs=False)
            return "Advanced checkout telemetry."
        raise ValueError(f"Unsupported action: {action}")

    def apply_remediations(self, actions: Dict[str, float], steps: int = 30) -> str:
        parts: List[str] = []
        for lever, val in actions.items():
            if lever == "db_read_replicas":
                self.controls.db_read_replicas = float(np.clip(val, 2.0, 10.0))
            elif lever == "payment_gateway_timeout_ms":
                self.controls.payment_gateway_timeout_ms = float(np.clip(val, 1000.0, 5000.0))
            elif lever == "promo_discount_bug":
                self.controls.promo_discount_bug = float(np.clip(val, 0.0, 1.0))
            parts.append(f"{lever}={val:.2f}")
        self.controls.regime = "remediated"
        joined = ", ".join(parts)
        self._record_event(self.step_idx, "remediation_applied", f"Applied checkout fix: {joined}")
        for _ in range(steps):
            self.step(explore_knobs=False)
        return f"Applied [{joined}] to checkout cluster."

    def get_dataframe(self, window: Optional[int] = None) -> pd.DataFrame:
        df = pd.DataFrame(self.records)
        if window is not None and len(df) > window:
            return df.iloc[-window:].reset_index(drop=True)
        return df
