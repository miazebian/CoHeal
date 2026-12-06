"""Deterministic synthetic message delivery for recovery observations.

Payloads are caller-supplied local observations; this transport has no access
to simulator state.  An ns-3 adapter can supply equivalent delivered packets.
"""

from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class Message:
    sender: str
    receiver: str
    kind: str
    payload: object
    sent: float
    sequence: int
    size_bytes: int


@dataclass(frozen=True)
class DeliveredMessage:
    message: Message
    received: float


@dataclass(frozen=True)
class MessageSettings:
    delay: float = 0.0
    max_age: float = 2.0
    drop_every: int = 0

    def __post_init__(self):
        if (not isfinite(self.delay) or self.delay < 0 or not isfinite(self.max_age)
                or self.max_age < 0 or self.drop_every < 0):
            raise ValueError("Invalid message settings")


class MessageBus:
    def __init__(self, settings: MessageSettings = MessageSettings()):
        self.settings = settings
        self.pending: list[tuple[float, Message]] = []
        self.received: dict[tuple[str, str, str], DeliveredMessage] = {}
        self.sent_bytes = 0
        self.delivered_bytes = 0

    def send(self, message: Message, *, link_available: bool) -> bool:
        if not isfinite(message.sent) or message.sent < 0 or message.sequence < 1 or message.size_bytes < 0:
            raise ValueError("Invalid message")
        if (not link_available or self.settings.drop_every and
                message.sequence % self.settings.drop_every == 0):
            return False
        self.sent_bytes += message.size_bytes
        self.pending.append((message.sent + self.settings.delay, message))
        return True

    def advance(self, time: float, *, reachable) -> None:
        if not isfinite(time) or time < 0:
            raise ValueError("Invalid delivery time")
        for due, packet in tuple(self.pending):
            if due > time:
                continue
            self.pending.remove((due, packet))
            if reachable(packet.sender, packet.receiver):
                self.received[(packet.receiver, packet.sender, packet.kind)] = DeliveredMessage(packet, due)
                self.delivered_bytes += packet.size_bytes

    def observe(self, receiver: str, sender: str, kind: str, time: float):
        delivered = self.received.get((receiver, sender, kind))
        if delivered is None or delivered.received > time or time - delivered.message.sent > self.settings.max_age:
            return None
        return delivered.message.payload

    def suspect(self, receiver: str, sender: str, time: float) -> bool:
        """Heartbeat timeout signals suspicion only; it never grants authority."""
        return self.observe(receiver, sender, "heartbeat", time) is None
