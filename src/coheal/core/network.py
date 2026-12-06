"""Directed thresholded communication connectivity, III.B (offline snapshot)."""

from dataclasses import dataclass, field, replace
from collections import deque


@dataclass(frozen=True)
class UAV:
    name: str
    operational: bool = True
    can_host_recovery: bool = True


@dataclass(frozen=True)
class InfrastructureResource:
    name: str
    host: str
    operational: bool = True


@dataclass(frozen=True)
class Link:
    source: str
    target: str
    delivery_ratio: float = 1.0
    latency_ms: float = 1.0

    def __post_init__(self) -> None:
        if not (0 <= self.delivery_ratio <= 1):
            raise ValueError("delivery_ratio must be in [0, 1]")
        if self.latency_ms < 0:
            raise ValueError("latency_ms must be nonnegative")


@dataclass(frozen=True)
class NetworkSnapshot:
    nodes: dict[str, UAV]
    links: tuple[Link, ...]
    minimum_delivery_ratio: float = 0.8
    maximum_link_latency_ms: float = 100.0
    resources: dict[str, InfrastructureResource] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not (0 <= self.minimum_delivery_ratio <= 1):
            raise ValueError("minimum_delivery_ratio must be in [0, 1]")
        if self.maximum_link_latency_ms < 0:
            raise ValueError("maximum_link_latency_ms must be nonnegative")
        for link in self.links:
            if link.source not in self.nodes or link.target not in self.nodes:
                raise ValueError(f"Link refers to unknown node: {link}")
        for name, resource in self.resources.items():
            if name != resource.name or resource.host not in self.nodes:
                raise ValueError(f"Invalid infrastructure resource: {resource}")

    def is_operational(self, node: str) -> bool:
        return node in self.nodes and self.nodes[node].operational

    def reachable(self, source: str, target: str) -> bool:
        """Use directed usable links; intermediate UAVs must be operational."""
        if not self.is_operational(source) or not self.is_operational(target):
            return False
        if source == target:
            return True
        adjacency: dict[str, list[str]] = {name: [] for name in self.nodes}
        for link in self.links:
            if (self.is_operational(link.source)
                    and self.is_operational(link.target)
                    and link.delivery_ratio >= self.minimum_delivery_ratio
                    and link.latency_ms <= self.maximum_link_latency_ms):
                adjacency[link.source].append(link.target)
        visited = {source}
        queue = deque([source])
        while queue:
            current = queue.popleft()
            for neighbor in adjacency[current]:
                if neighbor == target:
                    return True
                if neighbor not in visited:
                    visited.add(neighbor)
                    queue.append(neighbor)
        return False

    def fail(self, *node_names: str) -> "NetworkSnapshot":
        """Return a new post-failure snapshot; do not mutate the original."""
        unknown = set(node_names) - self.nodes.keys()
        if unknown:
            raise ValueError(f"Unknown UAV(s): {sorted(unknown)}")
        new_nodes = {name: replace(uav, operational=False) if name in node_names else uav
                     for name, uav in self.nodes.items()}
        return replace(self, nodes=new_nodes)
