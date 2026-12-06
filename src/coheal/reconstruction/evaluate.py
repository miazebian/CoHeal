"""Offline seed-to-host candidate evaluator, III.F."""

from collections.abc import Mapping
from dataclasses import dataclass
from coheal.core.network import NetworkSnapshot
from coheal.core.dependencies import RecoveryRole, RecoverySeed, operationally_available, replacement_role
from coheal.core.feasibility import FeasibilityEvidence, RecoveryAction, RecoveryTask, actionable
from coheal.reconstruction.authority import AuthorityPermits


@dataclass(frozen=True)
class ReconstructionResult:
    seed_host: str
    replacement_host: str
    seed_ready: bool
    replacement_host_available: bool
    bootstrap_route: bool
    software_and_state: bool
    authority_valid: bool
    replacement_operational: bool
    critical_action_feasible: bool
    seed_operational: bool = True

    @property
    def technical_bootstrap_feasible(self) -> bool:
        return all((self.seed_ready, self.seed_operational, self.replacement_host_available,
                    self.bootstrap_route, self.software_and_state))

    @property
    def bootstrap_feasible(self) -> bool:
        """The paper's *authorized* B_sh (not a mere binary-ready process)."""
        return self.technical_bootstrap_feasible and self.authority_valid

    @property
    def actionable_reconstruction(self) -> bool:
        return self.bootstrap_feasible and self.replacement_operational and self.critical_action_feasible

    def to_dict(self) -> dict[str, object]:
        return {
            "seed_host": self.seed_host,
            "replacement_host": self.replacement_host,
            "seed_ready": self.seed_ready,
            "seed_operational": self.seed_operational,
            "replacement_host_available": self.replacement_host_available,
            "bootstrap_route": self.bootstrap_route,
            "software_and_state": self.software_and_state,
            "authority_valid": self.authority_valid,
            "replacement_operational": self.replacement_operational,
            "critical_action_feasible": self.critical_action_feasible,
            "technical_bootstrap_feasible": self.technical_bootstrap_feasible,
            "authorized_bootstrap_feasible": self.bootstrap_feasible,
            "actionable_reconstruction_ARS_candidate": self.actionable_reconstruction,
        }


def evaluate_reconstruction(
    network: NetworkSnapshot,
    seed: RecoverySeed,
    replacement_host: str,
    role: RecoveryRole,
    critical_actions: tuple[RecoveryAction, ...],
    authority: AuthorityPermits | None = None,
    *,
    evidence: FeasibilityEvidence | None = None,
    tasks: Mapping[str, RecoveryTask] | None = None,
) -> ReconstructionResult:
    """Check *potential* post-bootstrap actionability in a known scenario.

    No process starts and no action is executed. In a distributed runtime,
    local uncertainty must be modeled separately from oracle feasibility.
    """
    seed_ready = seed.ready and network.is_operational(seed.host)
    host_ready = (network.is_operational(replacement_host)
                  and network.nodes[replacement_host].can_host_recovery)
    route = network.reachable(seed.host, replacement_host)
    software = seed.policy_image_available and seed.required_state_available
    granted = authority is not None and authority.permits(role.role_id, replacement_host)
    replacement = replacement_role(role, replacement_host, network)
    operational = operationally_available(replacement, network)
    has_action = any(
        actionable(replacement, action, network, evidence=evidence,
                   task=None if tasks is None else tasks.get(action.critical_task_id))
        for action in critical_actions
    )
    return ReconstructionResult(
        seed_host=seed.host,
        replacement_host=replacement_host,
        seed_ready=seed_ready,
        replacement_host_available=host_ready,
        bootstrap_route=route,
        software_and_state=software,
        authority_valid=granted,
        replacement_operational=operational,
        critical_action_feasible=has_action,
        seed_operational=operationally_available(seed, network),
    )
