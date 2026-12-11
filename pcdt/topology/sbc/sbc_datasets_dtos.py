"""DTOs for the datasets."""

# python libraries
import dataclasses

# 3rd party libraries
import numpy as np

from pcdt.components.capacitor_optimization_dtos import CapacitorResults
# own libraries
from pcdt.components.component_dtos import ComponentRequirements, InductorResults, CircuitThermal

@dataclasses.dataclass
class LossDataGrid:
    """Contains data to compute the loss of a specific operation point.

    voltage_parameter: Source-drain voltage
    current_data: Current through the transistor (x-axis value)
    loss_data: Loss value (y-axis value)
    """

    voltage_parameter: np.ndarray
    current_data: np.ndarray
    loss_data: np.ndarray


@dataclasses.dataclass
class TransistorDTO:
    """Contains constant transistor information."""

    name: str
    t_j_max_op: np.ndarray
    c_oss: np.ndarray
    q_oss: np.ndarray
    switch_e_on_data: LossDataGrid
    switch_e_off_data: LossDataGrid
    housing_area: np.float64
    cooling_area: np.float64
    r_th_jc: np.ndarray
    r_channel: np.ndarray

@dataclasses.dataclass
class FixedParameters:
    """Fixed parameters for the circuit optimization."""

    transistor_1_dto_list: list[TransistorDTO]
    transistor_2_dto_list: list[TransistorDTO]
    mesh_v1: np.ndarray
    mesh_duty_cycle: np.ndarray
    mesh_i2: np.ndarray
    mesh_weights: np.ndarray

@dataclasses.dataclass
class Sampling:
    """Sampling."""

    sampling_method: str
    sampling_points: int
    v1_additional_user_point_list: list[float]
    duty_cycle_additional_user_point_list: list[float]
    i2_additional_user_point_list: list[float]
    additional_user_weighting_point_list: list[float]

@dataclasses.dataclass(init=False)
class CircuitConfig:
    """Input configuration DTO for the SBC converter."""

    mesh_v1: np.ndarray
    mesh_duty_cycle: np.ndarray
    mesh_i2: np.ndarray
    mesh_weights: np.ndarray
    sampling: Sampling
    Ls: np.float64
    fs: np.float64
    transistor_dto_1: TransistorDTO
    transistor_dto_2: TransistorDTO

    def __init__(self, **kwargs):
        names = set([f.name for f in dataclasses.fields(self)])
        for k, v in kwargs.items():
            if k in names:
                setattr(self, k, v)

@dataclasses.dataclass()
class CalcCurrents:
    """DTO contains calculated RMS currents."""

    # RMS value
    i_rms: np.ndarray
    i_ms: np.ndarray

    # ripple current
    i_ripple: np.ndarray

@dataclasses.dataclass(init=False)
class CalcLosses:
    """DTO contains the calculated losses."""

    p_hs_conduction: np.ndarray
    p_ls_conduction: np.ndarray
    p_hs_switch: np.ndarray
    t_hs_switch_on: np.ndarray
    t_hs_switch_off: np.ndarray
    p_ls_switch: np.ndarray
    t_ls_switch_on: np.ndarray
    t_ls_switch_off: np.ndarray
    p_sbc_total: np.ndarray

    def __init__(self, **kwargs):
        names = set([f.name for f in dataclasses.fields(self)])
        for k, v in kwargs.items():
            if k in names:
                setattr(self, k, v)

@dataclasses.dataclass
class SbcCircuitDTO:
    """Main SbcCircuitDTO containing all input parameters, calculations and simulation results."""

    timestamp: np.ndarray | None
    circuit_id: str
    metadata: np.ndarray | None
    input_config: CircuitConfig
    calc_currents: CalcCurrents
    calc_losses: CalcLosses
    component_requirements: ComponentRequirements | None
    inductor_results: InductorResults | None
    capacitor_1_results: CapacitorResults | None
    capacitor_2_results: CapacitorResults | None
    circuit_thermal: list[CircuitThermal] | None

@dataclasses.dataclass
class StudyData:
    """Data class containing all general information to perform a study."""

    study_name: str
    optimization_directory: str

@dataclasses.dataclass
class FilterData:
    """Information about the filtered circuit designs."""

    filtered_list_files: list[str]
    filtered_list_pathname: str
    circuit_study_name: str
