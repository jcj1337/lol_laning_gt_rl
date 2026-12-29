"""The actor, the critic and the factored action distribution.

The actor and the critic are two networks that share nothing. V1 found that a shared trunk
starves the critic.

An action is one choice per head: verb, direction, distance, unit. A verb reads only its
own heads (MOVE and CAST_AT_POINT the direction and distance, ATTACK and CAST_AT_UNIT the unit), so the probability of an
action is the product over the heads its verb reads, and the other heads are left out.
"""

import torch
from torch import nn

import lanesim

VERBS, DIRECTIONS, DISTANCES, UNITS = lanesim.HEAD_SIZES
MOVE = int(lanesim.Verb.MOVE)
ATTACK = int(lanesim.Verb.ATTACK)
POINT_VERBS = (MOVE, int(lanesim.Verb.CAST_AT_POINT))
UNIT_VERBS = (ATTACK, int(lanesim.Verb.CAST_AT_UNIT))

# Added to the logit of a choice the mask forbids. Its probability is then exactly 0 in
# 32-bit floats, and its log-probability stays finite, so 0 * log 0 never appears.
FORBIDDEN = -1.0e9


def run_gru(gru: nn.GRU, x: torch.Tensor, h: torch.Tensor, resets: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Runs a GRU over a sequence in which some rows start a new episode part-way.

    `x` is (steps, rows, width), `h` is (rows, width), and `resets` is (steps, rows) with 1
    where the hidden state of that row is cleared before that step. The sequence is cut at
    every step that has a reset, and each piece is one GRU call.
    """
    steps = x.shape[0]
    cuts = [0] + [t for t in range(1, steps) if bool(resets[t].any())] + [steps]
    outputs = []
    for a, b in zip(cuts[:-1], cuts[1:]):
        h = h * (1.0 - resets[a]).unsqueeze(-1)
        out, last = gru(x[a:b], h.unsqueeze(0))
        h = last[0]
        outputs.append(out)
    return torch.cat(outputs), h


class Actor(nn.Module):
    def __init__(self, width: int = 128):
        super().__init__()
        self.width = width
        self.encoder = nn.Linear(lanesim.OBS_SIZE, width)
        self.gru = nn.GRU(width, width)
        self.heads = nn.Linear(width, VERBS + DIRECTIONS + DISTANCES + UNITS)

    def forward(self, obs, h, resets):
        """Returns the logits of every head, (steps, rows, sum(HEAD_SIZES)), and the new hidden state."""
        out, h = run_gru(self.gru, torch.relu(self.encoder(obs)), h, resets)
        return self.heads(out), h


class Critic(nn.Module):
    def __init__(self, width: int = 128):
        super().__init__()
        self.width = width
        self.encoder = nn.Linear(lanesim.OBS_SIZE, width)
        self.gru = nn.GRU(width, width)
        self.head = nn.Linear(width, 1)

    def forward(self, obs, h, resets):
        """Returns the value in normalized units, (steps, rows), and the new hidden state."""
        out, h = run_gru(self.gru, torch.relu(self.encoder(obs)), h, resets)
        return self.head(out).squeeze(-1), h


def head_log_probs(logits: torch.Tensor, mask: torch.Tensor) -> list[torch.Tensor]:
    """The log-probabilities of each head's choices, with the mask applied.

    `logits` is (..., sum(HEAD_SIZES)) and `mask` is (..., MASK_SIZE): the verb bytes, then the unit
    bytes. A row whose unit mask is all zero gets a uniform unit head. That head is unused
    there, because the mask then forbids the verbs that read it.
    """
    verb, direction, distance, unit = torch.split(logits, [VERBS, DIRECTIONS, DISTANCES, UNITS], dim=-1)
    verb_mask = mask[..., :VERBS].bool()
    unit_mask = mask[..., VERBS:].bool()
    unit_mask = unit_mask | ~unit_mask.any(dim=-1, keepdim=True)
    verb = verb.masked_fill(~verb_mask, FORBIDDEN)
    unit = unit.masked_fill(~unit_mask, FORBIDDEN)
    return [torch.log_softmax(head, dim=-1) for head in (verb, direction, distance, unit)]


def head_use(verb: torch.Tensor) -> torch.Tensor:
    """Which heads a verb reads: (..., 4) of 0 and 1 for a verb tensor (...)."""
    point = sum((verb == which).float() for which in POINT_VERBS)
    unit = sum((verb == which).float() for which in UNIT_VERBS)
    return torch.stack([torch.ones_like(point), point, point, unit], dim=-1)


def sample(log_probs: list[torch.Tensor], generator: torch.Generator | None, greedy: bool = False) -> torch.Tensor:
    """One action per row, (..., 4). Greedy takes the likeliest choice of each head."""
    choices = []
    for head in log_probs:
        if greedy:
            choices.append(head.argmax(dim=-1))
        else:
            flat = torch.multinomial(head.exp().reshape(-1, head.shape[-1]), 1, generator=generator)
            choices.append(flat.reshape(head.shape[:-1]))
    return torch.stack(choices, dim=-1)


def action_log_prob(log_probs: list[torch.Tensor], actions: torch.Tensor) -> torch.Tensor:
    """The log-probability of each action, counting only the heads its verb reads."""
    chosen = torch.stack([head.gather(-1, actions[..., i : i + 1]).squeeze(-1) for i, head in enumerate(log_probs)], dim=-1)
    return (chosen * head_use(actions[..., 0])).sum(dim=-1)


def entropy(log_probs: list[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
    """The entropy of the action distribution, and each head's own entropy, (..., 4).

    A head counts toward the action's entropy by the probability that its verb is chosen.
    """
    per_head = torch.stack([-(head.exp() * head).sum(dim=-1) for head in log_probs], dim=-1)
    verb_probs = log_probs[0].exp()
    point = sum(verb_probs[..., which] for which in POINT_VERBS)
    unit = sum(verb_probs[..., which] for which in UNIT_VERBS)
    weights = torch.stack([torch.ones_like(point), point, point, unit], dim=-1)
    return (per_head * weights).sum(dim=-1), per_head
