"""Shared QDMI constants and error handling.

Job parameter/result codes and status values are shared 1:1 between the
driver's client_interface (``_qdmi_driver_binding.py``) and a device's
device_interface, since every ``QDMI_job_*`` call the driver implements is a
pure pass-through to the matching device-side function. Defined once here
rather than duplicated.
"""

from __future__ import annotations

QDMI_SUCCESS = 0

QDMI_PROGRAM_FORMAT_QASM2 = 0

QDMI_DEVICE_JOB_PARAMETER_PROGRAMFORMAT = 0
QDMI_DEVICE_JOB_PARAMETER_PROGRAM = 1
QDMI_DEVICE_JOB_PARAMETER_SHOTSNUM = 2

QDMI_JOB_RESULT_SHOTS = 0

QDMI_JOB_STATUS_NAMES = {
    0: "CREATED",
    1: "SUBMITTED",
    2: "QUEUED",
    3: "RUNNING",
    4: "DONE",
    5: "CANCELED",
    6: "FAILED",
}
QDMI_JOB_STATUS_DONE = 4
QDMI_JOB_STATUS_TERMINAL = {4, 5, 6}


class QdmiError(RuntimeError):
    """Raised when a QDMI device call returns a non-success code."""


def _check(code: int, what: str) -> None:
    if code != QDMI_SUCCESS:
        raise QdmiError(f"{what} failed with QDMI status code {code}")
