from datetime import UTC, datetime

from state_triage.injectors.synthetic_fault_injector import SyntheticFaultInjector


def test_fault_injector_apply_returns_fault_type_string() -> None:
    injector = SyntheticFaultInjector(seed=1, fault_weights={
        "none": 0.2,
        "network_delay": 0.2,
        "packet_loss": 0.2,
        "cpu_pressure": 0.2,
        "disk_io_noise": 0.1,
        "leader_change": 0.1,
    })
    event = {"event_id": "e1", "run_id": "r1", "start_time_utc": datetime.now(UTC)}
    out = injector.apply(event)
    assert isinstance(out["fault_type"], str)
    assert "severity_level" in out
