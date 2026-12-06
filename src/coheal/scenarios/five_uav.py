"""CoHeal's illustrative 5-UAV dependency-induced isolation scenario."""

from dataclasses import dataclass
from coheal.core.network import InfrastructureResource, Link, UAV, NetworkSnapshot
from coheal.core.dependencies import EntityKind, EntityRef, RecoveryRole, RecoverySeed, RequiredFunction
from coheal.core.feasibility import RecoveryAction, RecoveryTask


@dataclass(frozen=True)
class FiveUAVScenario:
    network: NetworkSnapshot
    role: RecoveryRole
    seed: RecoverySeed
    critical_actions: tuple[RecoveryAction, ...]

    @property
    def relay_recovery_task(self) -> RecoveryTask:
        task_id = "restore_relay_service_after_D3_failure"
        return RecoveryTask(
            task_id,
            EntityRef(EntityKind.UAV, "D3"),
            (RecoveryAction("dispatch_D1_to_restore_D3", task_id, "D1"),),
            frozenset({self.role.role_id}),
        )


def make_five_uav_scenario() -> FiveUAVScenario:
    """D3 supports D4->D1; D5 has an *independent* D5->D1 path.

    This topology is illustrative, not measured or taken from ns-3.
    D1/D2 are mission UAVs; D3 relay; D4 hosts R1; D5 hosts S5.
    """
    nodes = {f"D{i}": UAV(f"D{i}") for i in range(1, 6)}
    directed_links = (
        Link("D4", "D3"), Link("D3", "D4"),
        Link("D3", "D1"), Link("D1", "D3"),
        Link("D3", "D2"), Link("D2", "D3"),
        Link("D5", "D1"), Link("D1", "D5"),
    )
    resources = {
        "mission_state": InfrastructureResource("mission_state", "D1"),
        "seed_storage": InfrastructureResource("seed_storage", "D5"),
    }
    network = NetworkSnapshot(nodes=nodes, links=directed_links, resources=resources)
    mission_state = RequiredFunction(
        "mission_state", (EntityRef(EntityKind.INFRASTRUCTURE, "mission_state"),),
    )
    role = RecoveryRole(
        role_id="R1", host="D4",
        required_functions=(
            mission_state,
            RequiredFunction("command_channel", (
                EntityRef(EntityKind.UAV, "D1"), EntityRef(EntityKind.UAV, "D2"),
            )),
        ),
        recovery_targets=("D1", "D2", "D3"),
    )
    seed = RecoverySeed(
        host="D5", seed_id="S5", bootstrap_roles=("R1",),
        required_functions=(
            mission_state,
            RequiredFunction("seed_storage", (EntityRef(EntityKind.INFRASTRUCTURE, "seed_storage"),)),
        ),
    )
    action = RecoveryAction(
        action_id="assign_D1_as_fallback_relay",
        critical_task_id="restore_relay_service_after_D3_failure",
        command_target="D1",
    )
    return FiveUAVScenario(network, role, seed, (action,))
