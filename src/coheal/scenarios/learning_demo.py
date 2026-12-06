"""Five-UAV cooperative recovery and Seed continuity validation."""

from dataclasses import dataclass, replace

from coheal.core.dependencies import EntityKind, EntityRef, RecoveryRole, RequiredFunction
from coheal.core.network import InfrastructureResource, Link
from coheal.learning.environment import ACTIONS, ROLES, RecoveryEnvironment, RewardWeights
from coheal.learning.policies import RandomValidPolicy, rule_based_action
from coheal.learning.resource_observation import AdvertisementSettings
from coheal.simulation.messages import MessageSettings
from coheal.scenarios.placement_demo import make_placement_case
from coheal.simulation.actions import ActivateRoute, Actor, ReassignTask, Reconstruct
from coheal.simulation.failures import FailureScenario
from coheal.simulation.state import ActiveInstance
from coheal.simulation.timeline import Durations, MissionService, TimedCommand, TimedFailure


@dataclass(frozen=True)
class LearningVariant:
    route_active: bool = False
    extra_dependency: bool = False
    relay_energy: int = 2
    assignments: tuple[str, ...] = ("R1",)
    failure_time: float = 0
    remove_telemetry: bool = False
    fail_downlink: bool = False
    permanent_block: str = ""
    durations: Durations = Durations()
    horizon: int = 12
    priced_routes: bool = False
    fast_route_energy: int = 1


@dataclass(frozen=True)
class C1Variant(LearningVariant):
    """Step 3b C1 scenario variants. A subclass, so existing LearningVariant
    manifests (and their hashes) are unchanged; defaults reproduce them exactly."""
    lost_role: str = ""          # "R2": R2's process is lost (no Seed can rebuild it)
    seed_delay: float = 2.0      # Seed detection/attempt delay after the fault (s)
    relay_weight: int = 3        # mission weight of the relay service

    def __post_init__(self):
        if self.lost_role not in ("", "R2") or self.seed_delay <= 0 or self.relay_weight < 1:
            raise ValueError("Invalid C1 variant")


AGENT_PREREQUISITES = ("radio", "compute", "power")
AGENT_HOSTS = {"R1": "D4", "R2": "D2"}


@dataclass(frozen=True)
class DVariant(LearningVariant):
    """Step 3b Experiment D (PLAN-D-agent-dependencies.md): the recovery agents' OWN host-local
    prerequisites. Each agent needs radio, compute and power resources on its own host (synthetic,
    host-local; the host stays alive and reporting when one fails, i.e. a gray failure).
    ``gray_role``/``gray_prerequisite`` name the failed one ("" = none: a decoy case). The task is
    assigned to ``assignments``; each agent's REASSIGN_TASK action takes the task over itself
    ("claim"), so a healthy peer can recover a task whose assigned agent cannot act.
    A subclass, so existing manifests are unchanged."""
    gray_role: str = ""
    gray_prerequisite: str = ""

    def __post_init__(self):
        if (self.gray_role, self.gray_prerequisite) != ("", "") and (
                self.gray_role not in AGENT_HOSTS or self.gray_prerequisite not in AGENT_PREREQUISITES):
            raise ValueError("Invalid Experiment-D variant")


def agent_resource_names() -> tuple[str, ...]:
    return tuple(f"{kind}:{host}" for host in sorted(AGENT_HOSTS.values()) for kind in AGENT_PREREQUISITES)


def make_learning_environment(*, reconstruct: bool = False, shared_assignment: bool = False,
                              authorized: bool = True,
                              additional_failures: tuple[TimedFailure, ...] = (),
                              weights: RewardWeights = RewardWeights(),
                              variant: LearningVariant | None = None,
                              resource_aware: bool = False,
                              advertisements: AdvertisementSettings | None = None,
                              policy_bootstrap=None,
                              telemetry: MessageSettings | None = None,
                              mask_mode: str = "dependency",
                              operational_feature: str | None = None,
                              seed_enabled: bool = True,
                              stale_claim_timeout: float = 0.0) -> RecoveryEnvironment:
    baseline, _, _, _, actions = make_placement_case()
    relay = actions[0]
    task = relay.task_id
    r1, r2 = Actor("R1", "R1-original"), Actor("R2", "R2-original")
    management = (Link("D4", "D2"), Link("D2", "D4"))
    route = Link("D2", "D5")
    network = replace(baseline.network, links=tuple(
        link for link in baseline.network.links if (link.source, link.target) != ("D2", "D1")
    ) + management)
    if variant is not None and variant.route_active:
        network = replace(network, links=(*network.links, route))
    service = baseline.services[task]
    if shared_assignment:
        service = replace(service, task=replace(service.task, responsible_role_ids=frozenset({"R1", "R2"})))
    if variant is not None:
        service = replace(service, task=replace(service.task, responsible_role_ids=frozenset(variant.assignments)))
        if variant.extra_dependency:
            original = baseline.instances["R1"]
            updated = replace(original.role, required_communication_targets=("D5",))
            baseline = replace(baseline, instances={**baseline.instances, "R1": replace(original, role=updated)})
        baseline = replace(baseline, budgets={**baseline.budgets, ("D5", "energy"): variant.relay_energy})
    baseline = replace(
        baseline, network=network, physical_links=frozenset((*network.links, *relay.links, route)),
        instances={**baseline.instances, "R2": ActiveInstance(RecoveryRole("R2", "D2"), r2.instance_id)},
        command_owners={**baseline.command_owners, **({"R2": r2.instance_id} if authorized else {})},
        services={task: service},
    )
    agent_d = isinstance(variant, DVariant)
    if agent_d:
        resources = {name: InfrastructureResource(name, name.split(":")[1]) for name in agent_resource_names()}
        baseline = replace(baseline, network=replace(baseline.network,
                                                     resources={**baseline.network.resources, **resources}))
        instances = dict(baseline.instances)
        for role_id, host in AGENT_HOSTS.items():
            own = tuple(RequiredFunction(kind, (EntityRef(EntityKind.INFRASTRUCTURE, f"{kind}:{host}"),))
                        for kind in AGENT_PREREQUISITES)
            item = instances[role_id]
            instances[role_id] = replace(item, role=replace(item.role,
                                                            required_functions=item.role.required_functions + own))
        baseline = replace(baseline, instances=instances)
    destroyed = {"D3"}
    if variant is not None and variant.permanent_block == "provider":
        destroyed.add("D5")
    fault = FailureScenario(
        "relay_outage", failed_uavs=frozenset(destroyed),
        failed_roles=(frozenset({"R1"}) if reconstruct else
                      frozenset({"R2"}) if getattr(variant, "lost_role", "") == "R2" else frozenset()),
        failed_links=frozenset(
            pair for pair, failed in (
                (("D1", "D2"), variant is not None and variant.remove_telemetry),
                (("D1", "D5"), variant is not None and variant.fail_downlink),
            ) if failed
        ),
        unavailable_resources=(frozenset({"mission_state"})
                               if variant is not None and variant.permanent_block == "storage"
                               else frozenset({f"{variant.gray_prerequisite}:{AGENT_HOSTS[variant.gray_role]}"})
                               if agent_d and variant.gray_role else frozenset()),
    )
    failure_time = 0 if variant is None else variant.failure_time
    activation = Reconstruct("seed_rebuild_R1", "S5", "R1", "D5", "R1-replacement", 1)
    fast = ActivateRoute("R1_route", r1, "D4", relay.links)
    slow = ActivateRoute("R2_route", r2, "D2", (route,))
    profiles = {}
    if variant is not None and variant.priced_routes:
        fast = replace(fast, energy_host="D5", energy_cost=variant.fast_route_energy)
        relay = replace(relay, links=())
        original = baseline.instances["R1"]
        role = replace(original.role, required_functions=(), required_communication_targets=("D2",))
        baseline = replace(baseline, instances={**baseline.instances, "R1": replace(original, role=role)})
        profiles = {"R1_route": (.5, 64), "R2_route": (variant.durations.route_activation + 1.5, 16)}
    return RecoveryEnvironment(
        baseline,
        {
            "R1": (fast,
                   replace(relay, actor=r1, action_id="R1_relay"),
                   ReassignTask("R1_claim", r1, task, "R1") if agent_d else ReassignTask("R1_handoff", r1, task, "R2")),
            "R2": (slow,
                   replace(relay, actor=r2, action_id="R2_relay"),
                   ReassignTask("R2_claim", r2, task, "R2") if agent_d else ReassignTask("R2_handoff", r2, task, "R1")),
        },
        (MissionService("relay", task, weight=getattr(variant, "relay_weight", 3)),
         MissionService("state_storage", required_resources=("mission_state",))),
        (("D2", "D5"), ("D4", "D5")), horizon=9 if variant is None else variant.horizon,
        failures=(TimedFailure(failure_time, fault), *additional_failures),
        seed_attempts=((TimedCommand(failure_time + getattr(variant, "seed_delay", 2), activation, 128),)
                       if reconstruct and seed_enabled else ()),
        ai_health={"R1-original": .8}, weights=weights,
        durations=Durations() if variant is None else variant.durations,
        action_profiles=profiles,
        resource_aware=resource_aware, advertisements=advertisements,
        policy_bootstrap=policy_bootstrap, telemetry=telemetry,
        mask_mode=mask_mode, operational_feature=operational_feature,
        stale_claim_timeout=stale_claim_timeout,
        resource_fields=agent_resource_names() if agent_d else (),
    )


def run_learning_demo(*, seed: int = 7) -> dict[str, object]:
    cases = {}
    for name, reconstruct, random in (
        ("cooperative", False, False), ("seed_recovery", True, False), ("random_valid", False, True),
    ):
        env = make_learning_environment(reconstruct=reconstruct)
        policies = {role: RandomValidPolicy(seed + index) if random else rule_based_action
                    for index, role in enumerate(ROLES)}
        observations = env.reset()
        masks = env.get_available_actions()
        done = False
        while not done:
            observations, _, done, masks = env.step({
                role: policies[role](observations[role], masks[role]) for role in ROLES
            })
        central = env.get_global_state()
        cases[name] = {
            "mission_loss": central["mission_loss"], "trajectory": central["trajectory"],
            "events": central["events"], "final_instances": {
                role: instance.instance_id for role, instance in central["snapshot"].instances.items()
            },
        }
    return {"label": "SYNTHETIC VALIDATION DATA", "random_seed": seed,
            "roles": ROLES, "action_space": ACTIONS,
            "observation_fields": env.observation_fields, "episodes": cases}
