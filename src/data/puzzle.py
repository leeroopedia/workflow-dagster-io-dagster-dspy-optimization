"""Puzzle data structures, game logic, and data loading for NYT Connections.

This module defines the core domain models (Puzzle, PuzzleGroup, GameState) and
provides utilities for loading puzzle data from CSV, validating puzzle structure,
and splitting data into training/evaluation sets.

Usage:
    from src.data.puzzle import load_puzzles_from_csv, shuffle_and_split_puzzles

    puzzles = load_puzzles_from_csv("data/Connections_Data.csv")
    train, test = shuffle_and_split_puzzles(puzzles, train_ratio=0.25)
"""

import csv
import random
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Set

# Color to difficulty mapping (0=easiest, 3=hardest)
COLOR_TO_DIFFICULTY = {
    0: "yellow",
    1: "green",
    2: "blue",
    3: "purple",
}


@dataclass
class PuzzleGroup:
    """A single group within a Connections puzzle (4 related words)."""

    name: str
    color: str
    words: List[str]


@dataclass
class Puzzle:
    """A complete Connections puzzle with 16 words in 4 groups."""

    id: int
    date: str
    difficulty: float
    words: List[str]
    groups: List[PuzzleGroup]


@dataclass
class GameState:
    """Tracks the state of a Connections game in progress."""

    puzzle: Puzzle
    solved_groups: Set[str]
    guess_count: int
    mistake_count: int
    invalid_count: int
    finished: bool
    won: bool
    start_time: Optional[float]
    end_time: Optional[float]


def create_game_state(puzzle: Puzzle) -> GameState:
    """Initialize a fresh game state for a given puzzle."""
    return GameState(
        puzzle=puzzle,
        solved_groups=set(),
        guess_count=0,
        mistake_count=0,
        invalid_count=0,
        finished=False,
        won=False,
        start_time=None,
        end_time=None,
    )


def load_puzzles_from_csv(csv_path: str) -> List[Puzzle]:
    """Load puzzles from a CSV file.

    Expected CSV columns: Game ID, Puzzle Date, Word, Group Name, Group Level.

    Args:
        csv_path: Path to the CSV file containing puzzle data.

    Returns:
        List of Puzzle objects parsed from the CSV.
    """
    puzzles_dict: dict = {}
    path = Path(csv_path)

    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            game_id = int(row["Game ID"])
            puzzle_date = row["Puzzle Date"]
            word = row["Word"].upper()
            group_name = row["Group Name"]
            group_level = int(row["Group Level"])

            if game_id not in puzzles_dict:
                puzzles_dict[game_id] = {
                    "id": game_id,
                    "date": puzzle_date,
                    "words": [],
                    "groups": {},
                }

            puzzles_dict[game_id]["words"].append(word)

            if group_name not in puzzles_dict[game_id]["groups"]:
                puzzles_dict[game_id]["groups"][group_name] = {
                    "name": group_name,
                    "color": COLOR_TO_DIFFICULTY[group_level],
                    "words": [],
                }

            puzzles_dict[game_id]["groups"][group_name]["words"].append(word)

    puzzles = []
    for puzzle_data in puzzles_dict.values():
        groups = [
            PuzzleGroup(name=g["name"], color=g["color"], words=g["words"])
            for g in puzzle_data["groups"].values()
        ]

        avg_difficulty = sum(
            list(COLOR_TO_DIFFICULTY.keys())[
                list(COLOR_TO_DIFFICULTY.values()).index(g.color)
            ]
            for g in groups
        ) / len(groups)

        puzzle = Puzzle(
            id=puzzle_data["id"],
            date=puzzle_data["date"],
            difficulty=avg_difficulty,
            words=puzzle_data["words"],
            groups=groups,
        )
        puzzles.append(puzzle)

    return puzzles


class ConnectionsGameLogic:
    """Game logic engine for Connections puzzles.

    Handles guess parsing, validation, and state updates during a game.
    """

    MAX_MISTAKES = 4
    MAX_INVALID = 3
    ALLOWED_COLORS = {"blue", "yellow", "green", "purple"}

    @staticmethod
    def validate_puzzle(puzzle: Puzzle) -> None:
        """Validate puzzle structure (16 words, 4 groups of 4, no duplicates)."""
        if len(puzzle.words) != 16:
            raise ValueError("Puzzle must contain exactly 16 words")
        if len(puzzle.groups) != 4:
            raise ValueError("Puzzle must contain exactly 4 groups")

        colors = {group.color.lower() for group in puzzle.groups}
        if colors != ConnectionsGameLogic.ALLOWED_COLORS:
            raise ValueError(
                f"Group colors must be {ConnectionsGameLogic.ALLOWED_COLORS}"
            )

        for i, group in enumerate(puzzle.groups):
            if len(group.words) != 4:
                raise ValueError(f"Group {i} must contain exactly 4 words")

        all_group_words = [w.upper() for group in puzzle.groups for w in group.words]
        if len(all_group_words) != len(set(all_group_words)):
            raise ValueError("Duplicate words found across groups")

        puzzle_words_upper = {w.upper() for w in puzzle.words}
        group_words_upper = set(all_group_words)
        if puzzle_words_upper != group_words_upper:
            raise ValueError("Group words must match puzzle words exactly")

    @staticmethod
    def parse_response(response: str) -> List[str]:
        """Parse a comma-separated response into a list of uppercase words."""
        try:
            words = [word.strip().upper() for word in response.split(",")]
        except Exception:
            return []
        return [word for word in words if word]

    @staticmethod
    def validate_guess(state: GameState, words: List[str]) -> Optional[str]:
        """Validate a guess against game state. Returns error message or None."""
        if len(words) != 4:
            return f"Expected 4 words, got {len(words)}"
        if len(set(words)) != 4:
            return "Duplicate words not allowed"

        puzzle_words = set(state.puzzle.words)
        for word in words:
            if word not in puzzle_words:
                return f"Word '{word}' not in puzzle"

        solved_words: set = set()
        for group in state.puzzle.groups:
            if group.color in state.solved_groups:
                solved_words.update(group.words)

        for word in words:
            if word in solved_words:
                return f"Word '{word}' is from an already solved group"

        return None

    @staticmethod
    def get_remaining_words(state: GameState) -> List[str]:
        """Get words not yet in a solved group."""
        solved_words: set = set()
        for group in state.puzzle.groups:
            if group.color in state.solved_groups:
                solved_words.update(group.words)

        return list(set(state.puzzle.words) - solved_words)

    @staticmethod
    def process_guess(state: GameState, response: str) -> str:
        """Process a guess, update state, and return result string.

        Returns one of: 'CORRECT', 'CORRECT. NEXT GUESS?', 'INCORRECT. N INCORRECT
        GUESSES REMAINING', 'INVALID_RESPONSE: ...', or 'GAME_ALREADY_FINISHED'.
        """
        if state.finished:
            return "GAME_ALREADY_FINISHED"

        words = ConnectionsGameLogic.parse_response(response)

        validation_error = ConnectionsGameLogic.validate_guess(state, words)
        if validation_error:
            state.invalid_count += 1
            remaining_words = ConnectionsGameLogic.get_remaining_words(state)
            invalid_message = (
                f"INVALID_RESPONSE: {validation_error}. "
                f"Available words: {', '.join(sorted(remaining_words))}. "
                f"You provided: {', '.join(words) if words else 'no valid words'}"
            )
            if state.invalid_count >= ConnectionsGameLogic.MAX_INVALID:
                state.finished = True
            return invalid_message

        state.guess_count += 1

        for group in state.puzzle.groups:
            if set(words) == set(group.words):
                state.solved_groups.add(group.color)
                if len(state.solved_groups) >= 4:
                    state.finished = True
                    state.won = True
                    return "CORRECT"
                else:
                    return "CORRECT. NEXT GUESS?"

        state.mistake_count += 1
        if state.mistake_count >= ConnectionsGameLogic.MAX_MISTAKES:
            state.finished = True

        remaining_guesses = ConnectionsGameLogic.MAX_MISTAKES - state.mistake_count
        return f"INCORRECT. {remaining_guesses} INCORRECT GUESSES REMAINING"


def shuffle_and_split_puzzles(
    puzzles: List[Puzzle], train_ratio: float = 0.25, seed: int = 42
) -> tuple[List[Puzzle], List[Puzzle]]:
    """Shuffle puzzles and split into train/test sets.

    Args:
        puzzles: Full list of puzzles.
        train_ratio: Fraction of puzzles to use for training (default 25%).
        seed: Random seed for reproducibility.

    Returns:
        Tuple of (train_puzzles, test_puzzles).
    """
    random.seed(seed)
    shuffled = puzzles.copy()
    random.shuffle(shuffled)

    split_point = int(len(shuffled) * train_ratio)
    train_set = shuffled[:split_point]
    test_set = shuffled

    return train_set, test_set
