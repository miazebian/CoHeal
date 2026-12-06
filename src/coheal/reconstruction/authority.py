"""Authorization *input* for deterministic testing; NOT an election protocol."""

from dataclasses import dataclass


@dataclass(frozen=True)
class AuthorityPermits:
    """Externally supplied authority grants (role, replacement_host).

    This class does not coordinate distributed leases, quorums, epochs,
    fencing or ownership. It must not be used to claim split-brain safety.
    """
    permitted_role_hosts: frozenset[tuple[str, str]] = frozenset()

    def permits(self, role_id: str, host: str) -> bool:
        return (role_id, host) in self.permitted_role_hosts
