from __future__ import annotations

from enum import Enum


class WorkloadType(str, Enum):
    READ_HEAVY = "read_heavy"
    WRITE_HEAVY = "write_heavy"
    MIXED = "mixed"


class RunStatus(str, Enum):
    PASS = "pass"
    FAIL = "fail"
    TIMEOUT = "timeout"
    ERROR = "error"


class FaultType(str, Enum):
    NONE = "none"
    NETWORK_DELAY = "network_delay"
    PACKET_LOSS = "packet_loss"
    CPU_PRESSURE = "cpu_pressure"
    DISK_IO_NOISE = "disk_io_noise"
    LEADER_CHANGE = "leader_change"


class SplitType(str, Enum):
    RANDOM = "random"
    CROSS_WORKLOAD = "cross_workload"
    CROSS_VERSION = "cross_version"


class TriageAction(str, Enum):
    AUTO_RERUN = "auto-rerun"
    DEFER_AND_REQUEUE = "defer-and-requeue"
    ESCALATE_HUMAN = "escalate-human"
