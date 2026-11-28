"""Shared production contract constants; the hazard benchmark stays independent."""

from dataclasses import dataclass

SCENARIOS = (
    "adb-base",
    "adb-independent",
    "adb-common-shock",
    "adb-rain-stress",
    "adb-rain-cover",
)


@dataclass(frozen=True)
class ContractConfig:
    eq_tick: int
    rain_tick: int
    money_per_tick: float = 2_500_000.0
    principal_ticks: int = 32
    threshold_per_country: float = 40_000_000.0


def contract_config(scenario="adb-base"):
    if scenario not in SCENARIOS:
        raise ValueError("Unknown scenario")
    return (
        ContractConfig(6, 8) if scenario == "adb-rain-cover" else ContractConfig(7, 4)
    )
