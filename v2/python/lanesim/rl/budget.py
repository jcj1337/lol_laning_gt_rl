"""The limit above which a run needs the owner's approval, for the trainer and the evaluation alike."""

LONG_RUN_AGENT_TRANSITIONS = 200_000


class BudgetNotApproved(RuntimeError):
    pass


def check(planned: int, confirmed: bool, what: str) -> None:
    """Raises BudgetNotApproved for a size above the limit that the owner has not approved. `what` describes the size."""
    if planned > LONG_RUN_AGENT_TRANSITIONS and not confirmed:
        raise BudgetNotApproved(
            f"{what}, above {LONG_RUN_AGENT_TRANSITIONS:,}. Pass --confirm-long-run only when the owner has approved the compute budget."
        )
