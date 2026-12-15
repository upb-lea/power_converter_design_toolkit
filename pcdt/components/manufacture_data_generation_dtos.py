"""Dataclasses for manufacturing the components."""

# python libraries
from dataclasses import dataclass

# own libraries
import pcdt.toml_checker as tc
from pcdt import CircuitOptimizationBase

@dataclass(frozen=True)
class ManufacturingCombinationTask:
    """Input for generating manufacturing output for one combination."""

    combination_id: int
    circuit_id: int
    capacitor_tasks: list[tuple[str, str, int]]
    inductor_tasks: list[tuple[int, str, int, tc.TomlInductorInsulation, str]]
    transformer_tasks: list[tuple[int, str, int, tc.TomlTransformerInsulation, str]]
    heat_sink_id: int
    circuit_csv_path: str
    circuit_result_path: str
    summary_combination_path: str
    output_path: str
    waveform_path: str
    heat_sink_csv_path: str
    circuit_configuration_type: type[CircuitOptimizationBase]
