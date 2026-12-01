"""Data transfer objects (DTOs) for the heat sink optimization."""

# python libraries
import dataclasses

@dataclasses.dataclass(frozen=True)
class CopperCoinThermalSettings:
    """Configurable parameters for the copper-coin thermal model."""

    factor_pcb_area_copper_coin: float
    factor_bottom_area_copper_coin: float
    thermal_conductivity_copper: float
    height_pcb: float
    height_pcb_heat_sink: float


@dataclasses.dataclass
class HeatSinkBoundaryConditions:
    """Fix parameters for the heat sink cooling."""

    t_ambient: float
    t_hs_max: float
