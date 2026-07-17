"""Standalone PennyLane device that talks to a QDMI driver session.

Defines ``GpuSimPennylaneDevice``, used by ``b3_driver_multi_backend.py``.
Mirrors the official ``MQSSPennylaneDevice`` (from the
``Munich-Quantum-Software-Stack/MQSS-Pennylane-Adapter`` repository) --
same gate set, same measurement handling -- but executes locally against a
QDMI driver session instead of a remote, token-authenticated MQSS backend.
Opens its own ``QdmiDriverSession`` and submits jobs to one named backend
out of however many the driver has registered.
"""

from __future__ import annotations

import copy
from enum import Enum, auto
from typing import TYPE_CHECKING

import pennylane as qml
from pennylane import numpy as pnp
from pennylane.measurements import CountsMP, ExpectationMP, ProbabilityMP, SampleMP, StateMP
from pennylane.tape import QuantumScript

from _qdmi_driver_binding import DEFAULT_CONF_PATH, DEFAULT_DRIVER_LIB_PATH, QdmiDriverSession

if TYPE_CHECKING:
    from pathlib import Path

    from pennylane.operation import Operator

# The gate set this device natively accepts, matching MQSSPennylaneDevice's
# `operations` constant (mqss/pennylane_adapter/utils.py) -- circuits are
# decomposed down to this set before QASM2 translation.
_OPERATIONS = frozenset({"PauliX", "PauliY", "PauliZ", "Hadamard", "CNOT", "CZ", "RX", "RY", "RZ"})


def _supports_operation(op: Operator) -> bool:
    """Check whether ``op`` is in this device's native gate set."""
    return getattr(op, "name", None) in _OPERATIONS


def _int2bit(x: int, n: int) -> str:
    """Convert an integer to its ``n``-digit binary string representation."""
    return str(bin(x)[2:].zfill(n))


def _bit2int(b: str) -> int:
    """Convert a binary string to its integer representation."""
    return int(b, base=2)


def _tape_to_qasm2(tape: QuantumScript) -> str:
    """Decompose a tape to the native gate set and render it as QASM2.

    Mirrors ``MQSSPennylaneBackend.run()``'s ``qml.to_openqasm(run_input,
    rotations=False)`` call. ``rotations=False`` is required because
    basis-change gates for non-Z-basis measurements are appended onto the
    tape explicitly (see ``GpuSimPennylaneDevice.append_measurement_gates``)
    instead of being auto-inserted by the exporter.
    """
    decomposed, _ = qml.transforms.decompose(tape, gate_set=_OPERATIONS)
    return qml.to_openqasm(decomposed[0], rotations=False)


class MeasurementType(Enum):
    """The kind of measurement a tape asks for, mirroring MQSSPennylaneDevice.

    ``COUNTS`` has no upstream equivalent -- it's a local addition since raw
    shot counts are this device's native output.
    """

    COUNTS = auto()
    PROBS = auto()
    EXPVAL = auto()
    EXPVAL_HAMILTONIAN = auto()
    SAMPLE = auto()
    STATE = auto()
    UNKNOWN = auto()
    MULTIPLE_EXPVAL = auto()


class GpuSimPennylaneDevice(qml.devices.Device):
    """A PennyLane device that selects a QDMI backend by name, through a driver.

    Mirrors ``MQSSPennylaneDevice``'s circuit configuration (gate set) and
    measurement options (``qml.counts()``, ``qml.probs()``, ``qml.expval()``
    including Hamiltonians), but executes locally against a QDMI driver
    session instead of a remote, token-authenticated MQSS backend. Opens a
    driver session with multiple devices registered and targets whichever
    one ``backend`` names -- e.g. "GPUSIM CPU Reference Simulator" or
    "GPUSIM GPU cuStateVec Simulator" (see
    ``QdmiDriverSession.list_devices()``). ``qml.sample()`` and
    ``qml.state()`` are not implemented, matching upstream.
    """

    def __init__(
        self,
        backend: str,
        driver_lib_path: Path = DEFAULT_DRIVER_LIB_PATH,
        conf_path: Path = DEFAULT_CONF_PATH,
        wires: int | None = None,
        shots: int = 1024,
        use_commuting_measurement_grouping: bool = True,
        seed: int | None = None,
        supports_derivatives: bool = False,
    ) -> None:
        """Construct a GpuSimPennylaneDevice object.

        Args:
            backend: Name of the QDMI device to target, as reported by
                ``QDMI_DEVICE_PROPERTY_NAME`` (see
                ``QdmiDriverSession.list_devices()``).
            driver_lib_path: Path to the compiled QDMI driver shared
                library. Defaults to ``DEFAULT_DRIVER_LIB_PATH``.
            conf_path: Path to the driver's ``qdmi.conf``. Defaults to
                ``DEFAULT_CONF_PATH``.
            wires: Number of wires in the circuit. Defaults to None.
            shots: Legacy attribute for number of shots. Now, shots attribute
                is expected at the QNode level, but this attribute stays as a
                legacy fallback option. Defaults to 1024.
            use_commuting_measurement_grouping: Whether to use commuting
                measurement grouping for Hamiltonian expectation value
                calculation. Defaults to True.
            seed: Accepted for API parity with MQSSPennylaneDevice; not
                wired into the simulation. Defaults to None.
            supports_derivatives: Boolean flag for autograd support.
                Defaults to False.
        """
        super().__init__(wires=wires)
        self._qdmi = QdmiDriverSession(driver_lib_path, conf_path)
        self._backend = backend
        self.measurement_type: MeasurementType = MeasurementType.UNKNOWN
        self.batch_circuits: bool = False
        self.is_multiple_obs: bool = False
        self._legacy_shots = shots
        self.use_commuting_measurement_grouping = use_commuting_measurement_grouping
        self.seed = seed
        self._supports_derivatives = supports_derivatives

    def supports_derivatives(self, execution_config=None, circuit=None) -> bool:  # noqa: ANN001, ARG002
        """Report the ``supports_derivatives`` flag passed to the constructor.

        Overrides ``Device.supports_derivatives`` (a method, not an attribute,
        on the base class), since this device implements no derivative
        computation regardless of the flag's value -- same as upstream, where
        the flag is accepted but has no effect on gradient support.
        """
        return self._supports_derivatives

    def validate_tape_operations(self, tape: QuantumScript) -> None:
        """Validate that all operations in the tape are natively supported.

        Args:
            tape: PennyLane circuit.

        Raises:
            ValueError: If an unsupported operation is found.
        """
        if not all(_supports_operation(op) for op in tape.operations):
            msg = f"Unsupported operation found in tape: {tape}"
            raise ValueError(msg)

    def determine_measurement_type(self, circuit: QuantumScript) -> MeasurementType:
        """Determine the measurement type of the given tape.

        Args:
            circuit: PennyLane circuit.

        Returns:
            The type of measurement in the tape.
        """
        if not circuit.measurements:
            return MeasurementType.UNKNOWN
        if len(circuit.measurements) > 1:
            return MeasurementType.MULTIPLE_EXPVAL
        measurement = circuit.measurements[0]
        if isinstance(measurement, CountsMP):
            return MeasurementType.COUNTS
        if isinstance(measurement, ProbabilityMP):
            return MeasurementType.PROBS
        if isinstance(measurement, ExpectationMP):
            if isinstance(measurement.obs, qml.ops.op_math.LinearCombination):
                return MeasurementType.EXPVAL_HAMILTONIAN
            return MeasurementType.EXPVAL
        if isinstance(measurement, SampleMP):
            return MeasurementType.SAMPLE
        if isinstance(measurement, StateMP):
            return MeasurementType.STATE
        return MeasurementType.UNKNOWN

    def _merge_qwc_group(self, group: list[Operator]) -> Operator:
        """Merge a qubit-wise-commuting (QWC) group of Pauli observables.

        Merges into a single observable with exactly one Pauli operator per
        wire.
        """
        wire_to_op = {}
        for obs in group:
            ops = obs.operands if hasattr(obs, "operands") else [obs]
            for op in ops:
                wire = op.wires[0]
                wire_to_op[wire] = op

        merged_ops = list(wire_to_op.values())
        if len(merged_ops) == 1:
            return merged_ops[0]
        return qml.prod(*merged_ops)

    def create_batch_circuits_for_hamiltonians(
        self, circuit: QuantumScript, is_hamiltonian: bool
    ) -> list[QuantumScript] | QuantumScript:
        """Create a batch of circuits for a Hamiltonian/multi-term expectation value.

        Args:
            circuit: Original quantum circuit.
            is_hamiltonian: Whether the measurement is a Hamiltonian expectation
                value calculation.

        Returns:
            A batch of circuits, one per Hamiltonian term (or QWC group).
        """
        if self.measurement_type not in (
            MeasurementType.EXPVAL_HAMILTONIAN,
            MeasurementType.EXPVAL,
            MeasurementType.MULTIPLE_EXPVAL,
        ):
            return circuit

        batched_circuits = []
        if is_hamiltonian:
            if self.use_commuting_measurement_grouping:
                hamiltonian = circuit.measurements[0].obs
                coeffs = hamiltonian.coeffs
                observables = hamiltonian.ops

                groups = qml.pauli.group_observables(observables, grouping_type="qwc")
                self.grouped_coeffs = []
                self.grouped_observables = groups

                for group in groups:
                    group_coeffs = [coeffs[observables.index(obs)] for obs in group]
                    self.grouped_coeffs.append(group_coeffs)

                for group in groups:
                    modified_circuit = copy.deepcopy(circuit)
                    merged_obs = self._merge_qwc_group(group)
                    modified_circuit = self.append_measurement_gates(modified_circuit, merged_obs, is_hamiltonian)
                    batched_circuits.append(modified_circuit)

                self.batch_circuits = len(batched_circuits) > 1
                return batched_circuits if self.batch_circuits else batched_circuits[0]
            observables = circuit.measurements[0].obs
        elif self.measurement_type == MeasurementType.MULTIPLE_EXPVAL:
            observables = [measurement.obs for measurement in circuit.measurements]
        else:
            observables = [circuit.measurements[0].obs]

        for obs in observables:
            modified_circuit = self.append_measurement_gates(copy.deepcopy(circuit), obs, is_hamiltonian)
            batched_circuits.append(modified_circuit)

        self.batch_circuits = len(batched_circuits) > 1
        return batched_circuits if self.batch_circuits else batched_circuits[0]

    def append_measurement_gates(
        self, circuits: QuantumScript, obs: Operator, is_hamiltonian: bool
    ) -> QuantumScript:
        """Append basis-change gates for measurements in a non-Z basis.

        Args:
            circuits: PennyLane circuit.
            obs: The measured observable.
            is_hamiltonian: Whether this is a Hamiltonian expectation value
                calculation.

        Returns:
            The circuit with basis-change gates appended.
        """
        try:
            observables = obs.base if (is_hamiltonian and not self.use_commuting_measurement_grouping) else obs
            for op in observables if (observables.num_wires > 1) else [observables]:
                qubit = op.wires.labels[0]
                basis = op.basis
                if basis == "X":
                    circuits._ops.append(qml.H(qubit))  # noqa: SLF001
                elif basis == "Y":
                    circuits._ops.append(qml.H(qubit))  # noqa: SLF001
                    circuits._ops.append(qml.adjoint(qml.S(qubit)))  # noqa: SLF001
        except TypeError as e:
            msg = f"Excepted an iterable object, but got {type(obs)}. Original error: {e}"
            raise TypeError(msg) from e

        return circuits

    def reverse_bit_order(self, counts: dict[str, int]) -> dict[str, int]:
        """Reverse the bit order of every key in a counts dictionary.

        The device returns bitstrings with wire 0 as the rightmost bit
        (confirmed in ``src/gpusim_device.cpp``'s ``run_circuit_and_sample``),
        while PennyLane expects wire 0 as the leftmost bit.
        """
        return {key[::-1]: value for key, value in counts.items()}

    def fetch_counts(
        self, counts: dict[str, int] | list[dict[str, int]], shots: int  # noqa: ARG002
    ) -> list[pnp.ndarray]:
        """Convert one or more counts dictionaries into probability-indexed arrays.

        Args:
            counts: A counts dictionary, or a list of them for a batch of circuits.
            shots: Number of shots.

        Returns:
            One array per counts dictionary, indexed by the integer value of the
            (bit-order-corrected) bitstring, containing shot counts.
        """
        probs_list = []
        if not isinstance(counts, list):
            counts = [counts]
        for count in counts:
            reversed_count = self.reverse_bit_order(count)
            qubit_length = len(next(iter(reversed_count.keys())))
            probs = pnp.zeros(2**qubit_length, dtype=pnp.float64)
            for key, value in reversed_count.items():
                probs[_bit2int(key)] = value
            probs_list.append(probs)
        return probs_list

    def get_expectation_value(
        self,
        count: pnp.ndarray,
        measured_qubits: tuple[int, ...],
        num_qubits: int,
        shots: int,
    ) -> float:
        """Calculate the expectation value from the counts.

        Args:
            count: Shot counts indexed by integer outcome.
            measured_qubits: The qubits involved in the measurement.
            num_qubits: Number of qubits in the circuit.
            shots: Number of shots.

        Returns:
            The expectation value.
        """
        expectation = 0.0
        for idx, value in enumerate(count):
            weighted_count = 1
            bitstring = _int2bit(idx, num_qubits)
            for bdx, bit in enumerate(bitstring):
                if bdx in measured_qubits and bit == "1":
                    weighted_count *= -1
            expectation += weighted_count * value
        return expectation / shots

    def calculate_measurement_type(
        self,
        result: dict[str, int] | list[dict[str, int]],
        circuits: QuantumScript | list[QuantumScript],
        shots: int,
        is_hamiltonian: bool,
    ) -> list:
        """Given the measurement type, compute the measurement result from raw counts.

        Args:
            result: Raw shot counts (or a list, for a batch of circuits).
            circuits: The (possibly batched) circuit(s) that were executed.
            shots: Number of shots.
            is_hamiltonian: Whether this is a Hamiltonian expectation value
                calculation.
        """
        counts = self.fetch_counts(result, shots)

        if self.measurement_type == MeasurementType.PROBS:
            return [count / shots for count in counts]

        if self.measurement_type in (MeasurementType.EXPVAL, MeasurementType.EXPVAL_HAMILTONIAN):
            final_expectation = 0
            if is_hamiltonian and self.use_commuting_measurement_grouping:
                num_qubits = len(circuits[0].wires) if self.batch_circuits else len(circuits.wires)
                for cdx, count in enumerate(counts):
                    group = self.grouped_observables[cdx]
                    coeffs = self.grouped_coeffs[cdx]
                    for obs, coeff in zip(group, coeffs):
                        measured_qubits = (
                            tuple(op.wires.labels[0] for op in obs.operands)
                            if hasattr(obs, "operands")
                            else (obs.wires.labels[0],)
                        )
                        expectation = self.get_expectation_value(count, measured_qubits, num_qubits, shots)
                        final_expectation += expectation * coeff
                return [final_expectation]

            for cdx, count in enumerate(counts):
                measurement = circuits[0].measurements[0] if self.batch_circuits else circuits.measurements[0]
                observable = getattr(measurement, "obs", None)

                if is_hamiltonian:
                    if observable is None:
                        measured_qubits = list(measurement.wires.labels)
                    else:
                        base_observable = getattr(observable, "base", observable)
                        obs_terms = (
                            base_observable.operands if hasattr(base_observable, "operands") else [base_observable]
                        )
                        measured_qubits = [op.wires.labels for op in obs_terms]
                elif observable is None:
                    measured_qubits = list(measurement.wires.labels)
                elif isinstance(observable, (qml.PauliX, qml.PauliY, qml.PauliZ)):
                    measured_qubits = [(observable.wires.labels[0],)]
                elif hasattr(observable, "operands"):
                    measured_qubits = [observable.wires.labels]
                else:
                    measured_qubits = [observable.wires.labels[0]]

                num_qubits = len(circuits[0].wires) if self.batch_circuits else len(circuits.wires)
                expectation = self.get_expectation_value(count, measured_qubits[cdx], num_qubits, shots)
                final_expectation += expectation * observable.coeffs[cdx] if is_hamiltonian else expectation
            return [final_expectation]

        if self.measurement_type == MeasurementType.MULTIPLE_EXPVAL:
            final_expectation = []
            for cdx, count in enumerate(counts):
                measurement = circuits[cdx].measurements[cdx]
                observable = getattr(measurement, "obs", None)
                base_observable = getattr(observable, "base", observable)
                obs_terms = base_observable.operands if hasattr(base_observable, "operands") else [base_observable]
                measured_qubits = [op.wires.labels[0] for op in obs_terms]
                num_qubits = len(circuits[cdx].wires)
                expectation = self.get_expectation_value(count, measured_qubits, num_qubits, shots)
                final_expectation.append(expectation)
            return [final_expectation]

        msg = "Unknown measurement type"
        raise ValueError(msg)

    def execute(self, circuits, execution_config=None):  # noqa: ANN001, ARG002
        single = isinstance(circuits, QuantumScript)
        tapes = [circuits] if single else list(circuits)

        results = []
        for tape in tapes:
            self.validate_tape_operations(tape)
            shots = tape.shots.total_shots or self._legacy_shots
            self.measurement_type = self.determine_measurement_type(tape)
            self.batch_circuits = False

            if self.measurement_type == MeasurementType.COUNTS:
                qasm = _tape_to_qasm2(tape)
                counts = self._qdmi.submit_qasm(self._backend, qasm, shots)
                results.append(dict(counts))
                continue

            if self.measurement_type in (MeasurementType.SAMPLE, MeasurementType.STATE):
                msg = f"GpuSimPennylaneDevice does not support {self.measurement_type.name} measurements"
                raise NotImplementedError(msg)

            if self.measurement_type == MeasurementType.UNKNOWN:
                msg = "Unknown measurement type"
                raise ValueError(msg)

            is_hamiltonian = self.measurement_type == MeasurementType.EXPVAL_HAMILTONIAN
            circuit_or_batch = self.create_batch_circuits_for_hamiltonians(tape, is_hamiltonian)
            batch = circuit_or_batch if self.batch_circuits else [circuit_or_batch]

            counts_list = [
                dict(self._qdmi.submit_qasm(self._backend, _tape_to_qasm2(t), shots)) for t in batch
            ]

            measurement = self.calculate_measurement_type(counts_list, circuit_or_batch, shots, is_hamiltonian)
            results.append(measurement[0] if len(measurement) == 1 else measurement)

        return results[0] if single else tuple(results)

    def close(self) -> None:
        self._qdmi.close()

    def __enter__(self) -> GpuSimPennylaneDevice:
        return self

    def __exit__(self, *_exc_info: object) -> None:
        self.close()
