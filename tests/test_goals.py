from itertools import product

import pytest

from models.goal import GoalInput, PrimaryUseCase, Priority, UserRole
from services.goals import (
    PRIORITY_LABELS,
    ROLE_LABELS,
    USE_CASE_LABELS,
    construct_goal,
)


ALL_COMBINATIONS = list(product(UserRole, PrimaryUseCase, Priority))


@pytest.mark.parametrize(
    ("user_role", "primary_use_case", "priority"),
    ALL_COMBINATIONS,
)
def test_construct_goal_is_deterministic_for_all_enum_combinations(
    user_role: UserRole,
    primary_use_case: PrimaryUseCase,
    priority: Priority,
) -> None:
    goal_input = GoalInput(
        user_role=user_role,
        primary_use_case=primary_use_case,
        priority=priority,
    )

    expected = "\n".join(
        [
            f"User role: {ROLE_LABELS[user_role.value]}",
            f"Primary use case: {USE_CASE_LABELS[primary_use_case.value]}",
            f"Priority: {PRIORITY_LABELS[priority.value]}",
            "Instruction: Execute the workflow to match the role, use case, and priority exactly.",
        ]
    )

    assert construct_goal(goal_input) == expected
    assert construct_goal(goal_input) == expected


def test_construct_goal_appends_trimmed_extra_context() -> None:
    goal_input = GoalInput(
        user_role=UserRole.FOUNDER,
        primary_use_case=PrimaryUseCase.CANDIDATE_SCREENING,
        priority=Priority.QUALITY,
        extra_context="  Focus on senior AI engineers only.  ",
    )

    assert construct_goal(goal_input) == "\n".join(
        [
            "User role: Founder",
            "Primary use case: candidate screening",
            "Priority: quality",
            "Instruction: Execute the workflow to match the role, use case, and priority exactly.",
            "Extra context: Focus on senior AI engineers only.",
        ]
    )
