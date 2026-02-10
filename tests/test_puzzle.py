"""Tests for puzzle data structures and game logic."""

from src.data.puzzle import (
    ConnectionsGameLogic,
    Puzzle,
    PuzzleGroup,
    create_game_state,
)


def _make_puzzle() -> Puzzle:
    """Create a minimal valid puzzle for testing."""
    groups = [
        PuzzleGroup(name="Fruits", color="yellow", words=["APPLE", "BANANA", "CHERRY", "DATE"]),
        PuzzleGroup(name="Colors", color="green", words=["RED", "BLUE", "GREEN", "WHITE"]),
        PuzzleGroup(name="Animals", color="blue", words=["CAT", "DOG", "BIRD", "FISH"]),
        PuzzleGroup(name="Planets", color="purple", words=["MARS", "VENUS", "EARTH", "PLUTO"]),
    ]
    words = [w for g in groups for w in g.words]
    return Puzzle(id=1, date="2024-01-01", difficulty=1.5, words=words, groups=groups)


def test_validate_puzzle_valid():
    puzzle = _make_puzzle()
    ConnectionsGameLogic.validate_puzzle(puzzle)  # Should not raise


def test_validate_puzzle_wrong_word_count():
    puzzle = _make_puzzle()
    puzzle.words = puzzle.words[:15]
    try:
        ConnectionsGameLogic.validate_puzzle(puzzle)
        assert False, "Should have raised ValueError"
    except ValueError:
        pass


def test_game_state_initialization():
    puzzle = _make_puzzle()
    state = create_game_state(puzzle)
    assert state.guess_count == 0
    assert state.mistake_count == 0
    assert not state.finished
    assert not state.won


def test_correct_guess():
    puzzle = _make_puzzle()
    state = create_game_state(puzzle)
    result = ConnectionsGameLogic.process_guess(state, "APPLE, BANANA, CHERRY, DATE")
    assert "CORRECT" in result
    assert "yellow" in state.solved_groups


def test_incorrect_guess():
    puzzle = _make_puzzle()
    state = create_game_state(puzzle)
    result = ConnectionsGameLogic.process_guess(state, "APPLE, BANANA, CHERRY, RED")
    assert "INCORRECT" in result
    assert state.mistake_count == 1


def test_invalid_guess_wrong_count():
    puzzle = _make_puzzle()
    state = create_game_state(puzzle)
    result = ConnectionsGameLogic.process_guess(state, "APPLE, BANANA")
    assert "INVALID_RESPONSE" in result
    assert state.invalid_count == 1
