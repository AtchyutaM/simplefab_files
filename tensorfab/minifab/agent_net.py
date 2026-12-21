"""
agent_net — the agent's network, its optimiser and its imitation loss (publication plan §3.5.20, drafted 2026-12-21).

Plain JAX, no network or optimiser library (neither machine has optax or flax; nothing new to install).

Inputs (95): the 42 observations (`AgentEnv.observe`), the rule in force as A2's 11 heads one-hot (51), and two flags
(a shift start; after an event). At a month's first decision no rule is in force yet: the input shows a fixed placeholder
rule (`Layout.placeholder`), in imitation and in PPO alike. Inputs are scaled by a mean and spread fixed from the teacher
log and stored with the network (`Norm`).

Network: a shared body (two tanh layers of 256) feeds a value output (profit still to come this month, in $10,000) and the
policy. The policy picks A2's 11 heads one after another (autoregressive): head j's logits come from a small layer that
sees the body's output and the options already picked by heads 0..j-1, so any joint choice can be represented.

Levels: at A2 every option of every head is allowed. At A0 the same network runs with masks: priorities B-E must equal
A's, furnace B's minimum batch must equal A's, campaign off or 6, look-ahead one of A0's eight, release quantity off. A head
left with one option adds nothing to the log-probability, so the policy is a distribution over exactly the 768 A0 rules
(`Layout` derives the masks from the A0-in-A2 embedding `teacher_log.embed_table`, and checks the count).

    lay = Layout(env.spec)
    params = init_params(jax.random.PRNGKey(0), lay)
    lp = logp_set(params, lay, x, lay.E, "A0")          # [B, 768] log-probabilities of every A0 rule, exactly
    a, lp_a, v = sample(params, lay, x, key, "A0")      # one rule per row, sampled head by head
"""

from __future__ import annotations

from typing import Any, Dict, NamedTuple, Tuple

import numpy as np

import jax
import jax.numpy as jnp

from tensorfab.minifab.choices import preset

HIDDEN = 256
HEAD_HIDDEN = 64
N_OBS = 42
NEG = -1e9
F32 = jnp.float32


class Layout:
    """A2's heads and A0's masks (static numpy arrays), from the choice spaces."""

    def __init__(self, spec):
        from tensorfab.minifab.teacher_log import embed_table
        self.a0, self.a2 = preset(spec, "A0"), preset(spec, "A2")
        self.sizes = tuple(int(n) for n in self.a2.sizes)
        self.H, self.NMAX, self.NOUT = len(self.sizes), max(self.sizes), sum(self.sizes)
        self.offset = np.concatenate([[0], np.cumsum(self.sizes)[:-1]]).astype(np.int32)
        self.E = embed_table(self.a0, self.a2).astype(np.int32)                  # [768, 11] A0 rules as A2 actions
        self.n_in = N_OBS + self.NOUT + 2
        self.valid = np.zeros((self.H, self.NMAX), dtype=bool)
        for j, n in enumerate(self.sizes):
            self.valid[j, :n] = True
        # prev[j, o] = 1 if global option o belongs to a head picked before head j
        head_of = np.repeat(np.arange(self.H), self.sizes)
        self.prev = (head_of[None, :] < np.arange(self.H)[:, None]).astype(np.float32)   # [H, NOUT]
        # A0: a head is tied to an earlier head if it always equals it among the 768; otherwise its allowed options
        self.tie = np.full(self.H, -1, dtype=np.int32)
        self.allowed0 = np.zeros((self.H, self.NMAX), dtype=bool)
        for j in range(self.H):
            vals = np.unique(self.E[:, j])
            for i in range(j):
                if len(vals) > 1 and np.array_equal(self.E[:, i], self.E[:, j]):
                    self.tie[j] = i
                    break
            self.allowed0[j, vals] = True
        self.free0 = np.array([j for j in range(self.H) if self.tie[j] < 0 and self.allowed0[j].sum() > 1],
                              dtype=np.int32)
        n0 = int(np.prod([self.allowed0[j].sum() for j in self.free0]))
        assert n0 == len(self.E) == len({tuple(r) for r in self.E}), (n0, len(self.E))
        self.placeholder = self.E[0].copy()                                      # rule shown before any is in force

    def onehot(self, a):
        """[..., 11] option indices -> [..., 51] one-hot (jnp or numpy in, jnp out)."""
        idx = jnp.asarray(a, dtype=jnp.int32) + jnp.asarray(self.offset)
        return jax.nn.one_hot(idx, self.NOUT, dtype=F32).sum(axis=-2)

    def features(self, obs, cur, shift, event):
        """[B, 95]: observations, the rule in force (A2 actions), and the two flags."""
        return jnp.concatenate([jnp.asarray(obs, dtype=F32), self.onehot(cur),
                                jnp.asarray(shift, dtype=F32)[:, None], jnp.asarray(event, dtype=F32)[:, None]], axis=1)

    def masks(self, a, level: str):
        """[..., H, NMAX] allowed options given the (earlier) picks `a` [..., H]: tied heads at A0 allow only their
        source head's pick."""
        valid = jnp.asarray(self.valid)
        if level == "A2":
            return jnp.broadcast_to(valid, a.shape[:-1] + valid.shape)
        al = jnp.broadcast_to(jnp.asarray(self.allowed0), a.shape[:-1] + valid.shape)
        rows = []
        for j in range(self.H):
            if self.tie[j] >= 0:
                rows.append(jax.nn.one_hot(a[..., self.tie[j]], self.NMAX, dtype=bool))
            else:
                rows.append(al[..., j, :])
        return jnp.stack(rows, axis=-2)


class Norm(NamedTuple):
    mu: Any       # [95]
    sd: Any       # [95]


def norm_from(x: np.ndarray) -> Norm:
    """Mean and spread of the training inputs (a spread below 1e-6, e.g. a constant input, is set to 1)."""
    x = np.asarray(x, dtype=np.float64)
    sd = x.std(axis=0)
    return Norm(mu=x.mean(axis=0).astype(np.float32), sd=np.where(sd < 1e-6, 1.0, sd).astype(np.float32))


def apply_norm(n: Norm, x):
    return (x - jnp.asarray(n.mu)) / jnp.asarray(n.sd)


# ---------------------------------------------------------------------------------------------------------------------
# parameters
# ---------------------------------------------------------------------------------------------------------------------
def init_params(key, lay: Layout) -> Dict[str, Any]:
    """Scaled-normal weights (1/sqrt(fan in)); the policy and value outputs start small, so the first policy is close
    to uniform over the allowed options."""
    ks = jax.random.split(key, 7)
    nrm = lambda k, shape, fan, g=1.0: (g / np.sqrt(fan)) * jax.random.normal(k, shape, dtype=F32)
    H, NOUT, NMAX = lay.H, lay.NOUT, lay.NMAX
    return {"W1": nrm(ks[0], (lay.n_in, HIDDEN), lay.n_in), "b1": jnp.zeros(HIDDEN, F32),
            "W2": nrm(ks[1], (HIDDEN, HIDDEN), HIDDEN), "b2": jnp.zeros(HIDDEN, F32),
            "Wv": nrm(ks[2], (HIDDEN, 1), HIDDEN, 0.01), "bv": jnp.zeros(1, F32),
            "Wh": nrm(ks[3], (HIDDEN, H * HEAD_HIDDEN), HIDDEN), "bh": jnp.zeros(H * HEAD_HIDDEN, F32),
            "U": nrm(ks[4], (H, NOUT, HEAD_HIDDEN), H), "V": nrm(ks[5], (H, HEAD_HIDDEN, NMAX), HEAD_HIDDEN, 0.01),
            "c": jnp.zeros((H, NMAX), F32)}


def n_params(params) -> int:
    return int(sum(np.prod(x.shape) for x in jax.tree_util.tree_leaves(params)))


# ---------------------------------------------------------------------------------------------------------------------
# forward
# ---------------------------------------------------------------------------------------------------------------------
def body(params, x):
    h = jnp.tanh(x @ params["W1"] + params["b1"])
    return jnp.tanh(h @ params["W2"] + params["b2"])


def value(params, h):
    return (h @ params["Wv"] + params["bv"])[..., 0]


def head_pre(params, lay: Layout, h):
    """[..., H, HEAD_HIDDEN] each head's pre-activation from the body (before the earlier picks are added)."""
    return (h @ params["Wh"] + params["bh"]).reshape(h.shape[:-1] + (lay.H, HEAD_HIDDEN))


def prev_term(params, lay: Layout, onehot):
    """[..., H, HEAD_HIDDEN] each head's input from the options picked by the heads before it."""
    return jnp.einsum("...o,jo,joh->...jh", onehot, jnp.asarray(lay.prev), params["U"])


def head_logits(params, pre, prevt):
    z = jnp.tanh(pre + prevt)
    return jnp.einsum("...jh,jhn->...jn", z, params["V"]) + params["c"]


def masked_logsoftmax(logits, mask):
    return jax.nn.log_softmax(jnp.where(mask, logits, NEG), axis=-1)


def logp(params, lay: Layout, x, a, level: str = "A0") -> Tuple[Any, Any, Any]:
    """Teacher-forced: (log-probability of action rows `a` [B, 11], entropy of each head's distribution summed over
    heads, value) for inputs `x` [B, 95]."""
    h = body(params, x)
    oh = lay.onehot(a)
    lg = head_logits(params, head_pre(params, lay, h), prev_term(params, lay, oh))
    mk = lay.masks(a, level)
    ls = masked_logsoftmax(lg, mk)
    lp = jnp.take_along_axis(ls, jnp.asarray(a, dtype=jnp.int32)[..., None], axis=-1)[..., 0].sum(-1)
    pr = jnp.exp(ls)
    ent = -(jnp.where(mk, pr * ls, 0.0)).sum((-1, -2))
    return lp, ent, value(params, h)


def logp_set(params, lay: Layout, x, A, level: str = "A0"):
    """[B, N] log-probability of each action row of `A` [N, 11] at each input row, exactly. At A0 only the free heads
    are evaluated (tied and single-option heads add 0); `A` must then be A0 rules."""
    h = body(params, x)
    A = jnp.asarray(A, dtype=jnp.int32)
    heads = lay.free0 if level == "A0" else np.arange(lay.H)
    pre = head_pre(params, lay, h)[:, heads]                                      # [B, F, h]
    prevt = prev_term(params, lay, lay.onehot(A))[:, heads]                       # [N, F, h]
    z = jnp.tanh(pre[:, None] + prevt[None])                                      # [B, N, F, h]
    lg = jnp.einsum("bnjh,jhk->bnjk", z, params["V"][heads]) + params["c"][heads]
    mk = lay.masks(A, level)[:, heads]                                            # [N, F, K]
    ls = masked_logsoftmax(lg, mk[None])
    return jnp.take_along_axis(ls, A[:, heads][None, :, :, None], axis=-1)[..., 0].sum(-1)


def sample(params, lay: Layout, x, key, level: str = "A0", greedy: bool = False):
    """One action row per input row, head by head: (a [B, 11], log-probability [B], value [B]). `greedy` takes each
    head's most likely option in turn (at A0 the exact most likely rule is `argmax(logp_set(..., lay.E))` instead)."""
    h = body(params, x)
    pre = head_pre(params, lay, h)
    B = x.shape[0]
    a = jnp.zeros((B, lay.H), dtype=jnp.int32)
    oh = jnp.zeros((B, lay.NOUT), dtype=F32)
    lp = jnp.zeros(B, dtype=F32)
    keys = jax.random.split(key, lay.H)
    for j in range(lay.H):
        pj = jnp.einsum("bo,o,oh->bh", oh, jnp.asarray(lay.prev[j]), params["U"][j])
        lg = jnp.tanh(pre[:, j] + pj) @ params["V"][j] + params["c"][j]
        mk = lay.masks(a, level)[:, j]
        ls = masked_logsoftmax(lg, mk)
        aj = jnp.argmax(ls, axis=-1) if greedy else jax.random.categorical(keys[j], ls, axis=-1)
        aj = aj.astype(jnp.int32)
        lp = lp + jnp.take_along_axis(ls, aj[:, None], axis=-1)[:, 0]
        a = a.at[:, j].set(aj)
        oh = oh + jax.nn.one_hot(aj + int(lay.offset[j]), lay.NOUT, dtype=F32)
    return a, lp, value(params, h)


# ---------------------------------------------------------------------------------------------------------------------
# Adam, by hand
# ---------------------------------------------------------------------------------------------------------------------
class AdamState(NamedTuple):
    m: Any
    v: Any
    t: Any


def adam_init(params) -> AdamState:
    z = jax.tree_util.tree_map(jnp.zeros_like, params)
    return AdamState(m=z, v=jax.tree_util.tree_map(jnp.zeros_like, params), t=jnp.zeros((), jnp.int32))


def global_norm(tree):
    return jnp.sqrt(sum(jnp.sum(jnp.square(g)) for g in jax.tree_util.tree_leaves(tree)))


def adam_update(params, grads, st: AdamState, lr, b1: float = 0.9, b2: float = 0.999, eps: float = 1e-8,
                clip: float = 0.0):
    """One Adam step (Kingma & Ba 2015, bias-corrected), with optional clipping of the gradients' global norm."""
    if clip > 0:
        gn = global_norm(grads)
        grads = jax.tree_util.tree_map(lambda g: g * jnp.minimum(1.0, clip / (gn + 1e-12)), grads)
    t = st.t + 1
    m = jax.tree_util.tree_map(lambda m, g: b1 * m + (1 - b1) * g, st.m, grads)
    v = jax.tree_util.tree_map(lambda v, g: b2 * v + (1 - b2) * g * g, st.v, grads)
    c1, c2 = 1 - b1 ** t.astype(F32), 1 - b2 ** t.astype(F32)
    params = jax.tree_util.tree_map(lambda p, m, v: p - lr * (m / c1) / (jnp.sqrt(v / c2) + eps), params, m, v)
    return params, AdamState(m=m, v=v, t=t)


# ---------------------------------------------------------------------------------------------------------------------
# imitation
# ---------------------------------------------------------------------------------------------------------------------
def imitation_loss(params, lay: Layout, x, adv, vt, tau: float, wv: float = 0.5):
    """Cross-entropy between softmax(teacher scores / tau) and the policy over the 768 A0 rules, plus `wv` x the value
    output's squared error. `adv` [B, 768] = each rule's score minus the best ($, <= 0); `vt` [B] the profit still to
    come ($10,000)."""
    lp = logp_set(params, lay, x, lay.E, "A0")
    q = jax.nn.softmax(adv / tau, axis=-1)
    ce = -(q * lp).sum(-1).mean()
    vl = jnp.mean(jnp.square(value(params, body(params, x)) - vt))
    return ce + wv * vl, (ce, vl, lp)


def greedy_regret(lp, adv):
    """[B] regret ($) of the policy's most probable rule against the teacher's best, from `logp_set` and `adv`."""
    i = jnp.argmax(lp, axis=-1)
    return -jnp.take_along_axis(adv, i[:, None], axis=-1)[:, 0]
