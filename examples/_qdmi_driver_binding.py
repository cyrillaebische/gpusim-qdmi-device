"""ctypes binding for the QDMI driver's client_interface.

This module talks to a QDMI *driver* through the client_interface
(``QDMI_session_*``, ``QDMI_device_*``, ``QDMI_job_*`` -- no device-specific
prefix). The driver is QDMI's own
``examples/driver/qdmi_example_driver.cpp``, built into
``libgpusim-qdmi-driver.so`` by ``driver/CMakeLists.txt``. At startup it
reads a config file (``$QDMI_CONF``, one ``<library path> <prefix>`` line
per device) and ``dlopen``s each listed device library, so a single driver
session can expose several devices -- here, our CPU and GPU builds of
``libgpusim-qdmi-device.so`` -- and a client picks one by name instead of by
choosing which ``.so`` path to load itself.

Every ``QDMI_job_*``/``QDMI_device_query_*`` call the driver implements is a
pure pass-through to the matching ``<prefix>_QDMI_device_*`` function on
whichever device the job belongs to, so the job parameter/result constants
are shared with ``_qdmi_constants.py`` rather than redefined.
"""

from __future__ import annotations

import ctypes
import os
from collections import Counter
from pathlib import Path

from _qdmi_constants import (
    QDMI_DEVICE_JOB_PARAMETER_PROGRAM,
    QDMI_DEVICE_JOB_PARAMETER_PROGRAMFORMAT,
    QDMI_DEVICE_JOB_PARAMETER_SHOTSNUM,
    QDMI_JOB_RESULT_SHOTS,
    QDMI_JOB_STATUS_DONE,
    QDMI_JOB_STATUS_NAMES,
    QDMI_JOB_STATUS_TERMINAL,
    QDMI_PROGRAM_FORMAT_QASM2,
    QdmiError,
    _check,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DRIVER_LIB_PATH = REPO_ROOT / "build" / "driver" / "libgpusim-qdmi-driver.so"
DEFAULT_CONF_PATH = REPO_ROOT / "build" / "driver" / "qdmi.conf"

# From qdmi/client.h -- QDMI_Session_Parameter / QDMI_Session_Property, not
# present in constants.h alongside the device-side enums.
QDMI_SESSION_PARAMETER_TOKEN = 0
QDMI_SESSION_PROPERTY_DEVICES = 0
QDMI_DEVICE_PROPERTY_NAME = 0


def load_driver_library(lib_path: Path) -> ctypes.CDLL:
    """Load the driver shared library and declare the client_interface signatures we use."""
    if not lib_path.exists():
        msg = (
            f"driver shared library not found at {lib_path}. "
            "Build it first, e.g.: cmake -S . -B build -DGPUSIM_BUILD_DRIVER=ON && cmake --build build"
        )
        raise FileNotFoundError(msg)

    lib = ctypes.CDLL(str(lib_path))

    lib.QDMI_driver_init.restype = ctypes.c_int
    lib.QDMI_driver_init.argtypes = []

    lib.QDMI_driver_shutdown.restype = ctypes.c_int
    lib.QDMI_driver_shutdown.argtypes = []

    lib.QDMI_session_alloc.restype = ctypes.c_int
    lib.QDMI_session_alloc.argtypes = [ctypes.POINTER(ctypes.c_void_p)]

    lib.QDMI_session_set_parameter.restype = ctypes.c_int
    lib.QDMI_session_set_parameter.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_size_t,
        ctypes.c_void_p,
    ]

    lib.QDMI_session_init.restype = ctypes.c_int
    lib.QDMI_session_init.argtypes = [ctypes.c_void_p]

    lib.QDMI_session_free.restype = None
    lib.QDMI_session_free.argtypes = [ctypes.c_void_p]

    lib.QDMI_session_query_session_property.restype = ctypes.c_int
    lib.QDMI_session_query_session_property.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_size_t),
    ]

    lib.QDMI_device_query_device_property.restype = ctypes.c_int
    lib.QDMI_device_query_device_property.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_size_t),
    ]

    lib.QDMI_device_create_job.restype = ctypes.c_int
    lib.QDMI_device_create_job.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)]

    lib.QDMI_job_free.restype = None
    lib.QDMI_job_free.argtypes = [ctypes.c_void_p]

    lib.QDMI_job_set_parameter.restype = ctypes.c_int
    lib.QDMI_job_set_parameter.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_size_t,
        ctypes.c_void_p,
    ]

    lib.QDMI_job_submit.restype = ctypes.c_int
    lib.QDMI_job_submit.argtypes = [ctypes.c_void_p]

    lib.QDMI_job_check.restype = ctypes.c_int
    lib.QDMI_job_check.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int)]

    lib.QDMI_job_wait.restype = ctypes.c_int
    lib.QDMI_job_wait.argtypes = [ctypes.c_void_p, ctypes.c_size_t]

    lib.QDMI_job_get_results.restype = ctypes.c_int
    lib.QDMI_job_get_results.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_size_t),
    ]

    return lib


def _set_int_param(lib: ctypes.CDLL, job: ctypes.c_void_p, param: int, value: int) -> None:
    c_value = ctypes.c_int(value)
    _check(
        lib.QDMI_job_set_parameter(job, param, ctypes.sizeof(c_value), ctypes.byref(c_value)),
        f"set_parameter({param}=int:{value})",
    )


def _set_size_t_param(lib: ctypes.CDLL, job: ctypes.c_void_p, param: int, value: int) -> None:
    c_value = ctypes.c_size_t(value)
    _check(
        lib.QDMI_job_set_parameter(job, param, ctypes.sizeof(c_value), ctypes.byref(c_value)),
        f"set_parameter({param}=size_t:{value})",
    )


def _set_string_param(lib: ctypes.CDLL, job: ctypes.c_void_p, param: int, value: str) -> None:
    encoded = value.encode("utf-8")
    buf = ctypes.create_string_buffer(encoded, len(encoded))
    _check(
        lib.QDMI_job_set_parameter(job, param, len(encoded), buf),
        f"set_parameter({param}=str, {len(encoded)} bytes)",
    )


class QdmiDriverSession:
    """Owns a QDMI driver session; submit jobs to any registered device by name.

    Every device listed in the driver's config file (``qdmi.conf``) is
    discovered once at session init and can then be addressed by its
    ``QDMI_DEVICE_PROPERTY_NAME`` string, e.g. "GPUSIM CPU Reference
    Simulator" or "GPUSIM GPU cuStateVec Simulator" -- see
    :meth:`list_devices`.
    """

    def __init__(
        self,
        lib_path: Path = DEFAULT_DRIVER_LIB_PATH,
        conf_path: Path = DEFAULT_CONF_PATH,
    ) -> None:
        # QDMI_driver_init() reads $QDMI_CONF (falling back to ./qdmi.conf
        # relative to the CWD); set it explicitly so this doesn't depend on
        # where the calling script happens to be run from.
        os.environ["QDMI_CONF"] = str(conf_path)
        self._lib = load_driver_library(Path(lib_path))
        _check(self._lib.QDMI_driver_init(), "driver_init")
        self._session = ctypes.c_void_p()
        _check(self._lib.QDMI_session_alloc(ctypes.byref(self._session)), "session_alloc")
        # A session needs a non-empty token before init, or job creation
        # later fails with QDMI_ERROR_PERMISSIONDENIED (empty/no token ->
        # read-only mode). There's no real auth for a local simulator; this
        # is just satisfying the driver's session model.
        token = b"local"
        _check(
            self._lib.QDMI_session_set_parameter(
                self._session, QDMI_SESSION_PARAMETER_TOKEN, len(token) + 1, token
            ),
            "session_set_parameter(token)",
        )
        _check(self._lib.QDMI_session_init(self._session), "session_init")
        self._closed = False
        self._devices = self._discover_devices()

    def _discover_devices(self) -> dict[str, ctypes.c_void_p]:
        lib = self._lib
        size_ret = ctypes.c_size_t(0)
        _check(
            lib.QDMI_session_query_session_property(
                self._session, QDMI_SESSION_PROPERTY_DEVICES, 0, None, ctypes.byref(size_ret)
            ),
            "session_query_session_property(size query)",
        )
        num_devices = size_ret.value // ctypes.sizeof(ctypes.c_void_p)
        device_array = (ctypes.c_void_p * num_devices)()
        _check(
            lib.QDMI_session_query_session_property(
                self._session, QDMI_SESSION_PROPERTY_DEVICES, size_ret.value, device_array, None
            ),
            "session_query_session_property(data)",
        )

        devices: dict[str, ctypes.c_void_p] = {}
        for device in device_array:
            name_size = ctypes.c_size_t(0)
            _check(
                lib.QDMI_device_query_device_property(
                    device, QDMI_DEVICE_PROPERTY_NAME, 0, None, ctypes.byref(name_size)
                ),
                "device_query_device_property(size query)",
            )
            name_buf = ctypes.create_string_buffer(name_size.value)
            _check(
                lib.QDMI_device_query_device_property(
                    device, QDMI_DEVICE_PROPERTY_NAME, name_size.value, name_buf, None
                ),
                "device_query_device_property(data)",
            )
            devices[name_buf.value.decode("utf-8")] = ctypes.c_void_p(device)
        return devices

    def list_devices(self) -> list[str]:
        """Return the names of every device registered with the driver."""
        return list(self._devices)

    def submit_qasm(self, device_name: str, qasm: str, shots: int) -> Counter[str]:
        """Submit a QASM2 program to the named device, poll until done, and return a Counter of bitstrings."""
        if device_name not in self._devices:
            msg = f"unknown device {device_name!r}; available: {sorted(self._devices)}"
            raise QdmiError(msg)
        device = self._devices[device_name]
        lib = self._lib
        job = ctypes.c_void_p()
        _check(lib.QDMI_device_create_job(device, ctypes.byref(job)), "device_create_job")
        try:
            _set_int_param(lib, job, QDMI_DEVICE_JOB_PARAMETER_PROGRAMFORMAT, QDMI_PROGRAM_FORMAT_QASM2)
            _set_string_param(lib, job, QDMI_DEVICE_JOB_PARAMETER_PROGRAM, qasm)
            _set_size_t_param(lib, job, QDMI_DEVICE_JOB_PARAMETER_SHOTSNUM, shots)

            _check(lib.QDMI_job_submit(job), "job_submit")

            status = ctypes.c_int(-1)
            for _ in range(1000):
                _check(lib.QDMI_job_wait(job, 1000), "job_wait")
                _check(lib.QDMI_job_check(job, ctypes.byref(status)), "job_check")
                if status.value in QDMI_JOB_STATUS_TERMINAL:
                    break
            else:
                raise QdmiError("job did not reach a terminal state after polling")

            if status.value != QDMI_JOB_STATUS_DONE:
                status_name = QDMI_JOB_STATUS_NAMES.get(status.value, str(status.value))
                raise QdmiError(f"job finished in non-success state: {status_name}")

            size_ret = ctypes.c_size_t(0)
            _check(
                lib.QDMI_job_get_results(job, QDMI_JOB_RESULT_SHOTS, 0, None, ctypes.byref(size_ret)),
                "get_results(size query)",
            )
            buf = ctypes.create_string_buffer(size_ret.value)
            _check(
                lib.QDMI_job_get_results(job, QDMI_JOB_RESULT_SHOTS, size_ret.value, buf, None),
                "get_results(data)",
            )
            shot_results = buf.value.decode("utf-8")
            return Counter(shot_results.split(","))
        finally:
            lib.QDMI_job_free(job)

    def close(self) -> None:
        if self._closed:
            return
        self._lib.QDMI_session_free(self._session)
        self._lib.QDMI_driver_shutdown()
        self._closed = True

    def __enter__(self) -> QdmiDriverSession:
        return self

    def __exit__(self, *_exc_info: object) -> None:
        self.close()
