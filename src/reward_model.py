from typing import Optional


class RewardModel:
    """
    Case Matching까지 반영한 보상 계산.
    """

    @staticmethod
    def compute(
        success_score: float,
        wiki_created: bool,
        life_created: bool,
        pattern_extracted: bool,
        selected_pattern_id: Optional[int],
        case_match_type: str,
        execution_mode: str,
    ) -> float:
        reward = float(success_score)

        if wiki_created:
            reward += 0.05
        if life_created:
            reward += 0.07
        if pattern_extracted:
            reward += 0.08

        if case_match_type == "exact":
            reward += 0.15 if success_score >= 0.65 else -0.20
        elif case_match_type == "similar":
            reward += 0.10 if success_score >= 0.65 else -0.12
        elif case_match_type == "new":
            reward += 0.08 if pattern_extracted else 0.0

        if selected_pattern_id is not None and success_score >= 0.65:
            reward += 0.08

        if success_score < 0.45:
            reward -= 0.20

        return max(-1.0, min(reward, 1.25))
