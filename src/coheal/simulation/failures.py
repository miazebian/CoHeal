"""Explicit, deterministic faults for a user-supplied finite scenario family."""

from dataclasses import dataclass, replace

from coheal.reconstruction.authority import AuthorityPermits
from coheal.simulation.state import SimulationState


@dataclass(frozen=True)
class FailureScenario:
    scenario_id: str
    failed_uavs: frozenset[str] = frozenset()
    failed_links: frozenset[tuple[str, str]] = frozenset()
    unavailable_resources: frozenset[str] = frozenset()
    failed_roles: frozenset[str] = frozenset()
    failed_services: frozenset[str] = frozenset()
    revoke_bootstrap_authority: bool = False


def apply_failure(state: SimulationState, failure: FailureScenario) -> SimulationState:
    """Apply correlated faults together without altering the common baseline."""
    for names, known in (
        (failure.failed_links, {(link.source, link.target) for link in state.physical_links}),
        (failure.unavailable_resources, state.network.resources.keys()),
        (failure.failed_roles, state.instances.keys()),
        (failure.failed_services, state.services.keys()),
    ):
        if not names <= known:
            raise ValueError(f"Unknown components in {failure.scenario_id}: {sorted(names - known)}")

    physical = frozenset(link for link in state.physical_links
                         if (link.source, link.target) not in failure.failed_links)
    network = replace(
        state.network.fail(*failure.failed_uavs),
        links=tuple(link for link in state.network.links if link in physical),
        resources={
            name: replace(resource, operational=False) if name in failure.unavailable_resources else resource
            for name, resource in state.network.resources.items()
        },
    )
    return replace(
        state, network=network, physical_links=physical,
        permanently_failed=state.permanently_failed | failure.failed_uavs,
        instances={
            role_id: replace(instance, role=replace(instance.role, enabled=False))
            if role_id in failure.failed_roles else instance
            for role_id, instance in state.instances.items()
        },
        services={
            task_id: replace(service, provider=None) if task_id in failure.failed_services else service
            for task_id, service in state.services.items()
        },
        bootstrap_permits=(AuthorityPermits() if failure.revoke_bootstrap_authority
                           else state.bootstrap_permits),
    )
