"""A PennyLane device that selects a QDMI backend by name, through a driver.

Goes through a QDMI *driver* (``libgpusim-qdmi-driver.so``), which has
*both* the CPU and GPU builds of the device library
(``libgpusim-qdmi-device.so``) registered, and lets a client pick one by
name at runtime -- ``QdmiDriverSession.list_devices()``. This is the closest
analogue in this project to ``MQSSPennylaneDevice(backends=...)``.

``GpuSimPennylaneDevice`` (in ``_gpusim_pennylane_device.py``) mirrors
``MQSSPennylaneDevice``'s shape (gate set, measurement handling) on its own
terms, executing locally against a QDMI driver session instead of a remote,
token-authenticated MQSS backend.

Requires both device libraries and the driver to be built first -- see
``driver/CMakeLists.txt`` and the project README for the build-order caveat
(the tree that builds the driver must keep its own device as the CPU
engine).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pennylane as qml
from _gpusim_pennylane_device import GpuSimPennylaneDevice
from _qdmi_driver_binding import DEFAULT_CONF_PATH, DEFAULT_DRIVER_LIB_PATH, QdmiDriverSession


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--driver-lib",
        type=Path,
        default=DEFAULT_DRIVER_LIB_PATH,
        help=f"Path to libgpusim-qdmi-driver.so (default: {DEFAULT_DRIVER_LIB_PATH})",
    )
    parser.add_argument(
        "--conf",
        type=Path,
        default=DEFAULT_CONF_PATH,
        help=f"Path to the driver's qdmi.conf (default: {DEFAULT_CONF_PATH})",
    )
    parser.add_argument("--shots", type=int, default=1024, help="Number of shots to request")
    args = parser.parse_args()

    if not args.driver_lib.exists():                                                                # checks DEFAULT_DRIVER_LIB_PATH for the .so-file
        print(f"error: driver shared library not found at {args.driver_lib}", file=sys.stderr)
        print("Build it first, e.g.: cmake -S . -B build -DGPUSIM_BUILD_DRIVER=ON", file=sys.stderr)
        sys.exit(1)

    # if check passed, move on:

    # This ONLY prints the devices, then shuts down the driver session again. No actual simulation here.
    with QdmiDriverSession(args.driver_lib, args.conf) as discovery:
        device_names = discovery.list_devices()
    print(f"devices registered with the driver: {device_names}")
    print()

    # here actually run circuits, per device name that was created above.

    for backend in device_names:
        # this creates again QdmiDriverSession's:
        with GpuSimPennylaneDevice(
            backend, driver_lib_path=args.driver_lib, conf_path=args.conf, wires=4, shots=args.shots
        ) as dev:

            @qml.set_shots(args.shots)
            @qml.qnode(dev)
            def counts_circuit():
                qml.Hadamard(0)
                qml.CNOT([0, 1])
                qml.CNOT([1, 2])
                qml.CNOT([2, 3])
                return qml.counts()

            @qml.set_shots(args.shots)
            @qml.qnode(dev)
            def expval_circuit():
                qml.Hadamard(0)
                qml.CNOT([0, 1])
                qml.CNOT([1, 2])
                qml.CNOT([2, 3])
                return qml.expval(qml.PauliZ(0))

            counts = counts_circuit()
            print(f"[{backend}] counts ({sum(counts.values())} shots):")
            for bitstring, count in sorted(counts.items()):
                print(f"  {bitstring}: {count}")
            print(f"[{backend}] expval(PauliZ(0)) ~= 0.0 for a GHZ state: {expval_circuit()}")
            print()


if __name__ == "__main__":
    main()
