"""DSPy Chain-of-Thought solver for Connections puzzles.

The ConnectionsSolver uses DSPy's structured prompting to iteratively guess
groups of related words. Each guess receives feedback, which is fed back into
subsequent attempts—mimicking human problem-solving.

Usage:
    import dspy
    from src.models.solver import ConnectionsSolver

    dspy.configure(lm=dspy.LM("gemini/gemini-2.0-flash-exp", api_key="..."))
    solver = ConnectionsSolver()
    result = solver(puzzle=my_puzzle)
    print(result.success, result.groups_solved)
"""

import time
from typing import List

import dspy

from src.data.puzzle import ConnectionsGameLogic, Puzzle, create_game_state

# Game rules provided to the LLM at each turn
GAME_RULES = """
HOW TO PLAY
1. Guess 4 related words.
2. You'll be told "CORRECT", "INCORRECT", or "INVALID_RESPONSE" with details.
3. If a word has been correctly guessed, it shall not be used again.
4. If invalid, you'll see available words and what went wrong.
5. You have at most 6 total guesses (4 mistakes allowed).

Respond with EXACTLY four words, ALL CAPS, comma-separated.
""".strip()


class ConnectionsSolver(dspy.Module):
    """DSPy module that solves Connections puzzles using Chain-of-Thought reasoning.

    The solver uses a structured signature that takes game rules, available words,
    history of previous guesses, and the current guess index to produce a guess
    of 4 comma-separated words.
    """

    def __init__(self) -> None:
        super().__init__()
        self.predict = dspy.ChainOfThought(
            "rules, available_words, history_feedback, guess_index -> guess"
        )
        self.logic = ConnectionsGameLogic()

    def forward(self, puzzle: Puzzle) -> dspy.Prediction:
        """Solve a single puzzle through iterative guessing.

        Args:
            puzzle: The Connections puzzle to solve.

        Returns:
            dspy.Prediction with fields: puzzle_id, puzzle_date, success,
            attempts, mistakes, invalid_responses, groups_solved, duration, finished.
        """
        state = create_game_state(puzzle)
        state.start_time = time.time()

        history_feedback: List[str] = []
        guess_index = 0

        while not state.finished and guess_index < 10:  # Safety limit
            guess_index += 1

            available_words = self.logic.get_remaining_words(state)
            available_words_str = ", ".join(sorted(available_words))

            prediction = self.predict(
                rules=GAME_RULES,
                available_words=available_words_str,
                history_feedback=(
                    " | ".join(history_feedback)
                    if history_feedback
                    else "No previous guesses"
                ),
                guess_index=guess_index,
            )

            result = self.logic.process_guess(state, prediction.guess.strip())
            history_feedback.append(
                f"Guess {guess_index}: '{prediction.guess.strip()}' -> {result}"
            )

        state.end_time = time.time()

        return dspy.Prediction(
            puzzle_id=puzzle.id,
            puzzle_date=puzzle.date,
            success=state.won,
            attempts=state.guess_count,
            mistakes=state.mistake_count,
            invalid_responses=state.invalid_count,
            groups_solved=len(state.solved_groups),
            duration=state.end_time - state.start_time if state.start_time else 0,
            finished=state.finished,
        )


def create_dataset(puzzles: List[Puzzle]) -> List[dspy.Example]:
    """Convert a list of Puzzle objects into DSPy Examples for evaluation.

    Args:
        puzzles: Puzzles to convert.

    Returns:
        List of dspy.Example objects with `puzzle` as input field.
    """
    examples = []
    for puzzle in puzzles:
        example = dspy.Example(puzzle=puzzle, puzzle_id=puzzle.id).with_inputs("puzzle")
        examples.append(example)
    return examples
