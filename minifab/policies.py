"""
Dispatching rules for the Mini-Fab reference simulator.

A policy turns the state the fab exposes into one action per machine:
None (idle) or (step, number of lots). Machines are considered in the fab's
fixed order, and the policy keeps its own count of lots it has already handed to
an earlier machine this tick. Without that, twins A and B would both claim the
same three lots from b1 and B's request would be rejected as invalid.

Rules (all deterministic):

  priority   which eligible buffer a free machine serves
    "fifo"   the buffer whose head lot has waited longest
    "lbfs"   last buffer first served: the later step first (S5 over S1, S4 over
             S2, S6 over S3). Pulls work towards the end of the line.
    "fbfs"   first buffer first served: the earlier step first

  min_batch  A and B start only when at least this many lots are waiting
             (1 = start with whatever is there; 3 = full batches only).
             They always take as many as they can, up to 3.

  e_campaign E stays on its current step for up to this many consecutive runs
             while that step has work, then reconsiders by `priority`. None means
             E reconsiders every run. Campaigns trade setups against waiting.

[T97] does not define its "simple pull policy" precisely; LBFS is the standard
pull rule for re-entrant lines, and is the default here for that reason.

Release gate (demand mode). In demand mode b1 is the raw-material store, so a
step-1 start IS the decision to start a lot, and a rule with no gate starts raw
material whenever A or B is free (push, like SimpleFab's Commander). The gate
limits step-1 starts this tick to

    allow = max(0, min(ahead - IP, wip_cap - started))
    IP      = finished goods + started lots not yet out - unmet demand
    ahead   = demand arriving in the next `lookahead` ticks (after this one)
    started = lots in b2..b6 plus lots inside any machine

so `lookahead` alone is a base-stock rule that covers known demand that far
ahead, and `wip_cap` alone is CONWIP. Either can be None (no limit from it).
Twins share the allowance in machine order, as they share buffers.
"""
from __future__ import annotations

from itertools import accumulate
from typing import Any, Dict, Optional, Tuple

BIG = 10 ** 6            # "no limit"; the tensor rule uses the same sentinel


class DispatchPolicy:
    def __init__(self, cfg: Dict[str, Any], priority: str = "lbfs",
                 min_batch: int = 1, e_campaign: Optional[int] = None,
                 lookahead: Optional[int] = None, wip_cap: Optional[int] = None):
        if priority not in ("fifo", "lbfs", "fbfs"):
            raise ValueError(f"unknown priority {priority!r}")
        self.cfg = cfg
        self.priority = priority
        self.min_batch = int(min_batch)
        self.e_campaign = e_campaign
        self.lookahead = lookahead
        self.wip_cap = wip_cap
        dem = cfg.get("demand")
        self._dcum = list(accumulate(dem["schedule"])) if dem else [0] * cfg["horizon"]
        self._e_run_step: Optional[int] = None    # step of E's current campaign
        self._e_run_count = 0

    def allowance(self, state: Dict[str, Any]) -> int:
        """Lots that may start step 1 this tick (BIG when ungated)."""
        if self.lookahead is None and self.wip_cap is None:
            return BIG
        t, H = state["Time"], len(self._dcum)
        dem_term = cap_term = BIG
        if self.lookahead is not None:
            ahead = self._dcum[min(t + int(self.lookahead), H - 1)] - self._dcum[t]
            ip = state["fg"] + state["wip_started"] - state["backlog"]
            dem_term = ahead - ip
        if self.wip_cap is not None:
            cap_term = int(self.wip_cap) - state["wip_started"]
        return max(0, min(dem_term, cap_term))

    def _rank(self, steps, avail, head_entry):
        cands = [s for s in steps if avail[s] > 0]
        if self.priority == "lbfs":
            return sorted(cands, reverse=True)
        if self.priority == "fbfs":
            return sorted(cands)
        # fifo: oldest head lot first; ties go to the later step
        return sorted(cands, key=lambda s: (head_entry[s][0], -s))

    def decide(self, state: Dict[str, Any]) -> Dict[str, Optional[Tuple[int, int]]]:
        avail = {s: n[0] for s, n in state["buffers"].items()}
        first = min(avail)                         # step 1: raw material in demand mode
        avail[first] = min(avail[first], self.allowance(state))
        head = state["head_entry"]
        actions: Dict[str, Optional[Tuple[int, int]]] = {}
        for m in state["order"]:
            tool = state["tools"][m]
            actions[m] = None
            if not tool["free"]:
                continue
            ranked = self._rank(tool["steps"], avail, head)

            if m == "E" and self.e_campaign is not None and self._e_run_step is not None:
                s = self._e_run_step
                if avail.get(s, 0) > 0 and self._e_run_count < self.e_campaign:
                    ranked = [s] + [x for x in ranked if x != s]

            for s in ranked:
                need = self.min_batch if tool["max_batch"] > 1 else 1
                if avail[s] < need:
                    continue
                k = min(tool["max_batch"], avail[s])
                actions[m] = (s, k)
                avail[s] -= k
                if m == "E":
                    if s == self._e_run_step:
                        self._e_run_count += 1
                    else:
                        self._e_run_step, self._e_run_count = s, 1
                break
        return actions


class QuotaPolicy(DispatchPolicy):
    """A dispatch rule whose release gate is a release PLAN (demand mode): by tick t it may have started at most
    `allowed[t - t0]` lots at step 1, counting only its own step-1 starts from tick t0 on. `allowed` is an integer
    table over the window (tensorfab.minifab.release.allowed_table builds it from lots per shift). Priority, batching
    and E campaigns are the base rule's. Matches tensorfab.minifab.policies.QuotaRule exactly."""

    def __init__(self, cfg: Dict[str, Any], allowed, t0: int, priority: str = "fbfs", min_batch: int = 1,
                 e_campaign: Optional[int] = None):
        super().__init__(cfg, priority=priority, min_batch=min_batch, e_campaign=e_campaign)
        self.allowed = [int(x) for x in allowed]
        self.t0 = int(t0)
        self.released = 0

    def allowance(self, state: Dict[str, Any]) -> int:
        i = min(max(state["Time"] - self.t0, 0), len(self.allowed) - 1)
        return max(0, self.allowed[i] - self.released)

    def decide(self, state: Dict[str, Any]) -> Dict[str, Optional[Tuple[int, int]]]:
        actions = super().decide(state)
        first = min(state["buffers"])
        self.released += sum(a[1] for a in actions.values() if a is not None and a[0] == first)
        return actions


class Commander(DispatchPolicy):
    """The built-in default, mirroring the role of `Commander` in simplefab/sim.py:
    LBFS pull with full batches on A and B, and no E campaigns.

    Full batches, because starting A/B with whatever is waiting is unstable even at
    5.5 lots/shift: LBFS then runs step 5 with 1.5 lots on average, and A/B overtake
    E as the bottleneck at about 4.5 lots/shift (their time budget at those batch
    sizes is 4.52; the simulator measures 4.54). With full batches this rule
    reproduces [T97]'s pull experiment: stable at 6.18 lots/shift, unstable at 6.36
    with buffer 3 growing, because roughly four setups a shift cut E below 6.36.
    Those are [T97]'s rates, with PM on. With PM off the same happens one capacity
    step up: stable at 6.36, unstable at 6.64."""

    def __init__(self, cfg: Dict[str, Any]):
        super().__init__(cfg, priority="lbfs", min_batch=3, e_campaign=None)


def parse_rule_name(name: str) -> Dict[str, Any]:
    """'lbfs', 'fifo-full', 'lbfs-mb2-camp6', 'lbfs-mb3-L14-N18' -> keyword arguments.
    L<shifts>: release lookahead in shifts; N<lots>: WIP cap (demand mode)."""
    parts = name.split("-")
    mb = next((int(p[2:]) for p in parts if p.startswith("mb")), 3 if "full" in parts else 1)
    camp = next((int(p[4:]) for p in parts if p.startswith("camp")), None)
    look = next((float(p[1:]) for p in parts if p.startswith("L")), None)
    cap = next((int(p[1:]) for p in parts if p.startswith("N")), None)
    return {"priority": parts[0], "min_batch": mb, "e_campaign": camp,
            "lookahead_shifts": look, "wip_cap": cap}


def make_policy(cfg: Dict[str, Any], name: str) -> DispatchPolicy:
    """Names like 'lbfs', 'fifo-full', 'lbfs-camp6', 'fifo-full-camp4', 'lbfs-mb3-L14-N18'."""
    p = parse_rule_name(name)
    look = p.pop("lookahead_shifts")
    look = None if look is None else int(round(look * cfg["shift_ticks"]))
    return DispatchPolicy(cfg, lookahead=look, **p)


class Switch:
    """The warm-up rule before tick `at`, then the rule under test (demand mode)."""

    def __init__(self, before, after, at: int):
        self.before, self.after, self.at = before, after, int(at)

    def decide(self, state: Dict[str, Any]):
        return (self.before if state["Time"] < self.at else self.after).decide(state)
