"""Local action quotes and a synthetic directed advertisement channel."""

from dataclasses import dataclass
from math import isfinite

from coheal.learning.observation import UNKNOWN

QUOTE_FIELDS = ("energy", "seconds", "bytes", "budget", "budget_known")
UNKNOWN_QUOTE = (UNKNOWN, UNKNOWN, UNKNOWN, UNKNOWN, 0.0)


@dataclass(frozen=True)
class AdvertisementSettings:
    delay: float = 1
    expires: float = 3
    size: int = 12
    drop_every: int = 0

    def __post_init__(self) -> None:
        if (not isfinite(self.delay) or not isfinite(self.expires)
                or not 0 < self.delay < self.expires
                or type(self.size) is not int or self.size < 0
                or type(self.drop_every) is not int or self.drop_every < 0):
            raise ValueError("Invalid advertisement delay, expiry, bytes, or drop interval")


@dataclass(frozen=True)
class Advertisement:
    sender: str
    receiver: str
    sender_instance: str
    receiver_instance: str
    sent: float
    due: float
    quote: tuple[float, ...]
    available: bool
    sequence: int
