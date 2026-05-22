from models.goal import GoalInput


ROLE_LABELS = {
    "founder": "Founder",
    "recruiter": "Recruiter",
    "hiring_manager": "Hiring Manager",
    "operations": "Operations Lead",
}

USE_CASE_LABELS = {
    "candidate_screening": "candidate screening",
    "talent_sourcing": "talent sourcing",
    "job_description_analysis": "job description analysis",
    "pipeline_reporting": "pipeline reporting",
}

PRIORITY_LABELS = {
    "speed": "speed",
    "quality": "quality",
    "balanced": "balanced execution",
}


def construct_goal(goal_input: GoalInput) -> str:
    normalized_context = (goal_input.extra_context or "").strip()
    goal_lines = [
        f"User role: {ROLE_LABELS[goal_input.user_role.value]}",
        f"Primary use case: {USE_CASE_LABELS[goal_input.primary_use_case.value]}",
        f"Priority: {PRIORITY_LABELS[goal_input.priority.value]}",
        "Instruction: Execute the workflow to match the role, use case, and priority exactly.",
    ]
    if normalized_context:
        goal_lines.append(f"Extra context: {normalized_context}")
    return "\n".join(goal_lines)
