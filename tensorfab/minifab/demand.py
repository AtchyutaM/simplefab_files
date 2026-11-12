"""
demand — SimpleFab's planning problem on the tensor Mini-Fab: warm-up, then a
scored window of whole weeks.

    from minifab.config import make_demand_config
    from tensorfab.minifab.demand import Problem
    pb = Problem(make_demand_config("ALTERNATING_92", warmup_shifts=14))
    s_open = pb.open_state(B)                  # the warmed fab at t_s, B copies
    final = pb.run_rule(rule, s_open)          # a rule over the window
    pb.score(s_open, final)                    # window profit and its terms

The warm-up is fixed and identical for every method: raw material arrives at a
constant rate and `WARM_RULE` (Commander: LBFS, full batches) runs the fab, so
the method under test inherits a loaded fab but cannot shape it. Every method
then decides ticks t_s .. H-1 only, and is scored on what happens there:
`window_breakdown(open, end)`.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import jax
import jax.numpy as jnp
import numpy as np

from tensorfab.minifab.policies import make_rule
from tensorfab.minifab.spec import spec_from_config
from tensorfab.minifab.tensor_sim import FabState, TensorMiniFab, window_breakdown

WARM_RULE = "lbfs-full"


def tile_state(s: FabState, B: int) -> FabState:
    """A batch-1 state repeated B times."""
    return jax.tree_util.tree_map(lambda x: jnp.repeat(x, B, axis=0), s)


class Problem:
    def __init__(self, cfg: Dict[str, Any], warm_rule: str = WARM_RULE):
        if cfg.get("demand") is None:
            raise ValueError("not a demand-mode config")
        self.cfg = cfg
        self.spec = spec_from_config(cfg)
        self.fab = TensorMiniFab(self.spec)
        self.t_s = int(self.spec.demand_start)
        self.H = int(self.spec.H)
        self.warm_rule = warm_rule
        self._open: Optional[FabState] = None
        self._open_trace = None

    # ------------------------------------------------------------------
    def window_xs(self, t0: Optional[int] = None):
        t0 = self.t_s if t0 is None else t0
        return (jnp.arange(t0, self.H, dtype=jnp.int32), self.fab.releases_for()[t0:])

    def open_state(self, B: int = 1, trace: bool = False):
        """The fab at the start of tick t_s after the fixed warm-up, B copies."""
        if self._open is None:
            fab, rule = self.fab, make_rule(self.spec, self.warm_rule)
            s0 = fab.init_state(1)
            if self.t_s == 0:
                self._open, self._open_trace = s0, None
            else:
                xs = (jnp.arange(self.t_s, dtype=jnp.int32), fab.releases_for()[:self.t_s])
                self._open, self._open_trace = fab.compile_policy_rollout(rule, trace=True)(
                    s0, rule.init(fab, 1), xs)
        s = tile_state(self._open, B)
        return (s, self._open_trace) if trace else s

    def run_rule(self, rule, s_open: FabState, trace: bool = False):
        """A closed-loop rule from the open state over the window."""
        B = s_open.outs.shape[0]
        fn = self.fab.compile_policy_rollout(rule, trace=trace)
        return fn(s_open, rule.init(self.fab, B, t0=self.t_s), self.window_xs())

    def run_tape(self, s_open: FabState, opts, trace: bool = False):
        """An open-loop option tape [H - t_s, B, M] from the open state."""
        t, rel = self.window_xs()
        fn = self.fab._rollout_tr if trace else self.fab._rollout       # jitted, cached by shape
        return fn(s_open, (t, rel, jnp.asarray(opts, dtype=jnp.int32)))

    def score(self, s_open: FabState, s_end: FabState) -> Dict[str, np.ndarray]:
        return window_breakdown(self.spec, s_open, s_end)

    # ------------------------------------------------------------------
    def describe(self) -> str:
        d, sp = self.cfg["demand"], self.spec
        return (f"pattern {d.get('pattern')} {d.get('weekly')} lots/week; warm-up "
                f"{d.get('warmup_shifts')} shifts at {d.get('warmup_rate', 0):.3f} lots/shift; window "
                f"ticks {self.t_s}-{self.H - 1} ({(self.H - self.t_s) // sp.shift_ticks} shifts); "
                f"raw {d.get('raw_per_week')}/week; initial FG {sp.init_fg}; late after "
                f"{sp.demand_interval} ticks")
