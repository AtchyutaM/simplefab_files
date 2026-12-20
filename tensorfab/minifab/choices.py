"""
choices — WHAT the agent decides, and for WHICH machines (publication plan §3.5.13).

A dispatching rule has six settings. A `ChoiceSpace` says which of them the agent chooses, from which options, and at
what scope; every setting it does not choose stays at a fixed base value.

  setting      applies to                          what it does                                         "off"
  -----------  ----------------------------------  ---------------------------------------------------  ------
  priority     every machine                       which of its two steps a free machine serves first:   —
                                                   "lbfs" the later step, "fbfs" the earlier
  min_batch    batch tools (diffusion A, B)        start only when at least this many lots wait          —
  campaign     tools with set-ups (litho E)        stay on the current step for up to n runs while it    None
                                                   has work, to save set-ups
  lookahead    the release point (one per fab)     release only enough to cover orders due within this   None
                                                   many shifts, net of stock and lots in the line
  wip_cap      the release point                   never more than this many lots in the line (CONWIP)   None
  release_qty  the release point                   at most this many lots per shift (by default the      None
                                                   shift's allowance is open from its start, as in phase
                                                   RO); unused allowance carries over (phase RQ's rule)

The three release settings combine: a lot may start when every one that is on allows it.

Scope of a choice:
  "fab"      one value for every machine the setting applies to
  "group"    one value per tool group (machines that serve the same steps: A/B, C/D, E)
  "machine"  one value per machine
Release settings are always "fab": the line has one release point.

Each (setting, group or machine) the agent sets is one HEAD: an independent small choice. An agent outputs one option
per head, so its output grows with the SUM of the head sizes, while scoring every combination (enumeration) grows with
their PRODUCT. `ChoiceSpace.sizes` gives the heads, `n_choices` the product.

    from tensorfab.minifab.choices import ChoiceSpace, Knob, preset
    space = preset(spec, "A2")                          # a named level (A0, A1, A2, B, release_only, dispatch_only)
    space = ChoiceSpace(spec, [Knob("priority", ("lbfs", "fbfs"), scope="machine"),
                               Knob("wip_cap", (None, 9, 12, 18))], base="lbfs-full-L7")
    settings = space.decode(actions)                    # actions [B, n_heads] option indices -> per-row Settings
    space.all_actions()                                 # every combination, in a fixed order (enumeration)
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import Any, Dict, List, NamedTuple, Optional, Sequence, Tuple, Union

import jax.numpy as jnp
import numpy as np

from minifab.policies import parse_rule_name
from tensorfab.minifab.spec import MiniFabSpec

from tensorfab.minifab.demand_probe import CAPS, LOOK_SHIFTS   # the 8 x 8 release gates of Steps 0-0e

BIG = 10 ** 6                    # "no limit", the sentinel both simulators use
PRIORITIES = ("lbfs", "fbfs")    # coded 0, 1
SETTINGS = ("priority", "min_batch", "campaign", "lookahead", "wip_cap", "release_qty")
MACHINE_SETTINGS = ("priority", "min_batch", "campaign")
SCOPES = ("fab", "group", "machine")


class Settings(NamedTuple):
    """One rule per row, in the form the tensor rule reads. Leading dimension B (rows)."""

    priority: Any       # [B, M] 0 = lbfs, 1 = fbfs
    min_batch: Any      # [B, M] lots (read on batch tools only)
    campaign: Any       # [B, M] runs, 0 = off (read on set-up tools only)
    lookahead: Any      # [B] ticks, -1 = off
    wip_cap: Any        # [B] lots, BIG = off
    release_qty: Any    # [B] lots per shift, -1 = off


@dataclass(frozen=True)
class Knob:
    """A setting the agent chooses: its options (in the setting's own units) and its scope."""

    setting: str
    options: Tuple[Any, ...]
    scope: str = "fab"

    def __post_init__(self):
        if self.setting not in SETTINGS:
            raise ValueError(f"unknown setting {self.setting!r}; one of {SETTINGS}")
        if self.scope not in SCOPES:
            raise ValueError(f"unknown scope {self.scope!r}; one of {SCOPES}")
        if self.setting not in MACHINE_SETTINGS and self.scope != "fab":
            raise ValueError(f"{self.setting} is set at the release point, so its scope is 'fab'")
        if len(self.options) < 1:
            raise ValueError("a knob needs at least one option")


@dataclass(frozen=True)
class Head:
    """One independent choice: a setting for a set of machines (empty for release settings), from `options`."""

    setting: str
    machines: Tuple[int, ...]
    options: Tuple[Any, ...]
    label: str


def tool_groups(spec: MiniFabSpec) -> List[Tuple[int, ...]]:
    """Machines that serve the same steps form a tool group (A/B, C/D, E), in machine order."""
    groups: Dict[Tuple[int, ...], List[int]] = {}
    for m in range(spec.M):
        groups.setdefault(tuple(int(s) for s in spec.step_of[m]), []).append(m)
    return [tuple(v) for v in groups.values()]


def applies_to(spec: MiniFabSpec, setting: str) -> Tuple[int, ...]:
    """Machines a machine setting acts on: priority all; min_batch batch tools; campaign tools with set-ups."""
    if setting == "priority":
        return tuple(range(spec.M))
    if setting == "min_batch":
        return tuple(m for m in range(spec.M) if int(spec.max_batch[m]) > 1)
    if setting == "campaign":
        return tuple(m for m in range(spec.M) if int(np.asarray(spec.setup[m]).max()) > 0)
    return ()


def code(setting: str, value: Any, shift_ticks: int) -> int:
    """A setting's value in the units the rule reads."""
    if setting == "priority":
        return PRIORITIES.index(value)
    if setting == "min_batch":
        return int(value)
    if setting == "campaign":
        return 0 if value is None else int(value)
    if setting == "lookahead":
        return -1 if value is None else int(round(value * shift_ticks))
    if setting == "wip_cap":
        return BIG if value is None else int(value)
    if setting == "release_qty":
        return -1 if value is None else int(value)
    raise ValueError(setting)


def base_values(base: Union[str, Dict[str, Any]]) -> Dict[str, Any]:
    """Fixed values from a rule name ('fbfs-mb2-camp6-L14-N18') or a dict; unspecified settings are off / lbfs / 1."""
    vals = {"priority": "lbfs", "min_batch": 1, "campaign": None, "lookahead": None, "wip_cap": None,
            "release_qty": None}
    if isinstance(base, str):
        p = parse_rule_name(base)
        vals.update(priority=p["priority"], min_batch=p["min_batch"], campaign=p["e_campaign"],
                    lookahead=p["lookahead_shifts"], wip_cap=p["wip_cap"])
    else:
        unknown = set(base) - set(SETTINGS)
        if unknown:
            raise ValueError(f"unknown settings {sorted(unknown)}")
        vals.update(base)
    return vals


class ChoiceSpace:
    """The agent's action set: heads expanded from knobs, the rest fixed at `base`."""

    def __init__(self, spec: MiniFabSpec, knobs: Sequence[Knob], base: Union[str, Dict[str, Any]] = "lbfs-full",
                 name: str = ""):
        self.spec, self.name = spec, name
        self.knobs = tuple(knobs)
        seen = [k.setting for k in self.knobs]
        dup = {s for s in seen if seen.count(s) > 1}
        if dup:
            raise ValueError(f"setting(s) chosen twice: {sorted(dup)}")
        self.base = base_values(base)
        self.groups = tool_groups(spec)
        self.heads: List[Head] = []
        for k in self.knobs:
            if k.setting not in MACHINE_SETTINGS:
                self.heads.append(Head(k.setting, (), k.options, k.setting))
                continue
            targets = applies_to(spec, k.setting)
            if not targets:
                raise ValueError(f"no machine in this fab takes {k.setting}")
            if k.scope == "fab":
                units = [targets]
            elif k.scope == "group":
                units = [tuple(m for m in g if m in targets) for g in self.groups]
                units = [u for u in units if u]
            else:
                units = [(m,) for m in targets]
            for u in units:
                names = "/".join(spec.machines[m] for m in u)
                label = k.setting if k.scope == "fab" else f"{k.setting}[{names}]"
                self.heads.append(Head(k.setting, u, k.options, label))
        S = spec.shift_ticks
        self._tables = [np.array([code(h.setting, v, S) for v in h.options], dtype=np.int32) for h in self.heads]

    # -- sizes ---------------------------------------------------------------------------------------------------------
    @property
    def sizes(self) -> Tuple[int, ...]:
        """Options per head: what a factored agent outputs."""
        return tuple(len(h.options) for h in self.heads)

    @property
    def n_heads(self) -> int:
        return len(self.heads)

    @property
    def n_choices(self) -> int:
        """Combinations: what enumeration must score."""
        return int(np.prod(self.sizes, dtype=np.int64)) if self.heads else 1

    @property
    def n_outputs(self) -> int:
        """Sum of head sizes: the width of a factored agent's output."""
        return int(sum(self.sizes))

    # -- settings ------------------------------------------------------------------------------------------------------
    def base_settings(self, B: int) -> Settings:
        """The fixed rule, B rows."""
        S, M = self.spec.shift_ticks, self.spec.M
        v = self.base
        row = lambda s: np.full((B, M), code(s, v[s], S), dtype=np.int32)
        one = lambda s: np.full((B,), code(s, v[s], S), dtype=np.int32)
        return Settings(row("priority"), row("min_batch"), row("campaign"),
                        one("lookahead"), one("wip_cap"), one("release_qty"))

    def decode(self, actions) -> Settings:
        """actions [B, n_heads] option indices -> Settings [B, ...]. Works on numpy and inside jit."""
        a = jnp.asarray(actions, dtype=jnp.int32)
        if a.ndim == 1:
            a = a[None, :]
        B = a.shape[0]
        st = Settings(*[jnp.asarray(x) for x in self.base_settings(B)])
        for j, h in enumerate(self.heads):
            val = jnp.asarray(self._tables[j])[a[:, j]]
            if h.setting in MACHINE_SETTINGS:
                arr = getattr(st, h.setting).at[:, list(h.machines)].set(val[:, None])
            else:
                arr = val
            st = st._replace(**{h.setting: arr})
        return st

    def all_actions(self, limit: int = 2_000_000) -> np.ndarray:
        """Every combination [n_choices, n_heads], first head slowest (itertools.product order)."""
        if self.n_choices > limit:
            raise ValueError(f"{self.n_choices:,} combinations exceed the limit {limit:,}; sample instead")
        return np.array(list(itertools.product(*[range(n) for n in self.sizes])), dtype=np.int32).reshape(
            self.n_choices, self.n_heads)

    def sample_actions(self, rng: np.random.Generator, n: int) -> np.ndarray:
        """n uniformly random combinations [n, n_heads]."""
        return np.stack([rng.integers(0, k, size=n) for k in self.sizes], axis=1).astype(np.int32) if self.heads \
            else np.zeros((n, 0), dtype=np.int32)

    def values(self, action_row: Sequence[int]) -> Dict[str, Any]:
        """One combination in readable form: {head label: option}."""
        return {h.label: h.options[int(i)] for h, i in zip(self.heads, action_row)}

    def action_for(self, rule: Union[str, Dict[str, Any]]) -> np.ndarray:
        """The combination that sets every head to a fab-wide rule's values (each value must be an option)."""
        v = base_values(rule)
        try:
            return np.array([h.options.index(v[h.setting]) for h in self.heads], dtype=np.int32)
        except ValueError as e:
            raise ValueError(f"{rule!r} is not in this choice space: {e}") from None

    def describe(self) -> List[Dict[str, Any]]:
        """One row per head: label, machines, options (for documents)."""
        return [{"head": h.label, "machines": "".join(self.spec.machines[m] for m in h.machines) or "release point",
                 "options": h.options} for h in self.heads]

    def fixed(self) -> Dict[str, Any]:
        """Settings the agent does not choose, at their fixed values."""
        chosen = {k.setting for k in self.knobs}
        return {s: v for s, v in self.base.items() if s not in chosen}


# ---------------------------------------------------------------------------------------------------------------------
# named levels (plan §3.5.12 dial A; §3.5.13 release split and design B)
# ---------------------------------------------------------------------------------------------------------------------
GATE_KNOBS = (Knob("lookahead", LOOK_SHIFTS), Knob("wip_cap", CAPS))
RELEASE_QTY = tuple(range(0, 11))          # lots per shift (design B); the line makes about 6.6 a shift, PM off
# A1 and A2's release point (plan §3.5.17, approved 2026-12-20 after run 20261220-092949_minifab_a2_grid_probe):
# A0's look-aheads plus 4 and 10 shifts, A0's WIP caps, and a release quantity (off or 0-10 lots a shift). Every A0
# value is kept, so every A0 rule is also an A1 and an A2 rule (the agent's A0 heads are A2's, tied).
LOOK_A2 = (None, 0, 3, 4, 7, 10, 14, 21, 28, 42)
QTY_A2 = (None,) + RELEASE_QTY
RELEASE_A2 = (Knob("lookahead", LOOK_A2), Knob("wip_cap", CAPS), Knob("release_qty", QTY_A2))


def preset(spec: MiniFabSpec, name: str, base: Union[str, Dict[str, Any]] = "lbfs-full") -> ChoiceSpace:
    """Named choice spaces. `base` fixes whatever the level does not choose (the best fixed rule, usually)."""
    if name == "A0":        # one rule of 768: the library of Steps 0-0e, in their order
        knobs = [Knob("priority", PRIORITIES), Knob("min_batch", (1, 2, 3)), Knob("campaign", (None, 6)), *GATE_KNOBS]
    elif name == "A1":      # priority per tool group; A2's release point
        knobs = [Knob("priority", PRIORITIES, "group"), Knob("min_batch", (1, 2, 3)), Knob("campaign", (None, 6)),
                 *RELEASE_A2]
    elif name == "A2":      # priority per machine, min batch per furnace, finer campaigns; look-ahead 4 and 10, quota
        knobs = [Knob("priority", PRIORITIES, "machine"), Knob("min_batch", (1, 2, 3), "machine"),
                 Knob("campaign", (None, 3, 6, 9, 12), "machine"), *RELEASE_A2]
    elif name == "B":       # design B: lots per shift + one of 12 dispatch rules; the gate stays off
        knobs = [Knob("priority", PRIORITIES), Knob("min_batch", (1, 2, 3)), Knob("campaign", (None, 6)),
                 Knob("release_qty", RELEASE_QTY)]
        base = dict(base_values(base), lookahead=None, wip_cap=None)
    elif name == "release_only":    # the 64 gate settings; dispatch fixed at base
        knobs = list(GATE_KNOBS)
    elif name == "dispatch_only":   # the 12 dispatch rules; gate fixed at base
        knobs = [Knob("priority", PRIORITIES), Knob("min_batch", (1, 2, 3)), Knob("campaign", (None, 6))]
    else:
        raise ValueError(f"unknown preset {name!r}")
    return ChoiceSpace(spec, knobs, base=base, name=name)


PRESETS = ("A0", "A1", "A2", "B", "release_only", "dispatch_only")
