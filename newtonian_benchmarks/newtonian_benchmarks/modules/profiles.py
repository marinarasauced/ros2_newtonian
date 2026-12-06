
from __future__ import annotations

from typing import Any

import math

from newtonian.modules.registry import Registry


PROFILES: Registry = Registry("profile")


class Profile:
    """
    Base of the command profiles.
    """

    def __init__(self, name: str, p: dict[str, Any]) -> None:
        self.name = name
        self.p = p

    def factor(self, u: float) -> float:
        """
        Returns the scale of the target command at time 'u' since settle.
        """
        raise NotImplementedError


@PROFILES.register("step")
class ProfileStep(Profile):
    """
    Target command from the start.
    """

    def factor(self, u: float) -> float:
        return 1.0


@PROFILES.register("ramp")
class ProfileRamp(Profile):
    """
    Linear rise over 'ramp' s.
    """

    def factor(self, u: float) -> float:
        return min(u / max(float(self.p.get("ramp", 1.0)), 1.0e-3), 1.0)


@PROFILES.register("sine")
class ProfileSine(Profile):
    """
    Sine wave of frequency 'freq' Hz.
    """

    def factor(self, u: float) -> float:
        return math.sin(2.0 * math.pi * float(self.p.get("freq", 0.25)) * u)


@PROFILES.register("stop_and_go")
class ProfileStopAndGo(Profile):
    """
    Alternates 'go' s of command and 'go' s of zero.
    """

    def factor(self, u: float) -> float:
        return 1.0 if int(u / max(float(self.p.get("go", 2.0)), 1.0e-3)) % 2 == 0 else 0.0


class Command:
    """
    Command of one trial.
    """

    def __init__(self, p: dict[str, Any]) -> None:
        """
        Reads the command keys of 'p'.
        """
        self.height = float(p["height"])
        self.settle = float(p.get("settle", 1.0))
        self.yaw_hold = bool(p.get("yaw_hold", False))
        self.target = (float(p.get("vx", 0.0)), float(p.get("vy", 0.0)), float(p.get("wz", 0.0)))
        name = str(p.get("profile", "step"))
        self.profile: Profile = PROFILES.get(name)(name, p)

    def at(self, t: float) -> tuple[float, float, float, float]:
        """
        Returns (vx, vy, wz, height) at sim time 't'.
        """
        if t < self.settle:
            return 0.0, 0.0, 0.0, self.height
        k = self.profile.factor(t - self.settle)
        return self.target[0] * k, self.target[1] * k, self.target[2] * k, self.height
