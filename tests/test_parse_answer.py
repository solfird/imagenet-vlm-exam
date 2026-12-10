"""parse_answer: the class name the model committed to, with any reasoning block removed."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from parse import parse_answer


def test_plain_answer_unchanged():
    assert parse_answer("tench") == "tench"


def test_strips_whitespace():
    assert parse_answer("  goldfish \n") == "goldfish"


def test_answer_after_reasoning_block():
    raw = "<|content_thinking|>A fish, orange, in a bowl.<|content_text|>goldfish<|content_model_end_sampling|>"
    assert parse_answer(raw) == "goldfish"


def test_reasoning_that_names_another_class_is_ignored():
    raw = "<|content_thinking|>Could be a tench, but the color says goldfish.<|content_text|>goldfish"
    assert parse_answer(raw) == "goldfish"


def test_last_text_block_wins():
    raw = "<|content_text|>draft<|content_thinking|>no<|content_text|>great white shark"
    assert parse_answer(raw) == "great white shark"


def test_truncated_reasoning_gives_empty_answer():
    assert parse_answer("<|content_thinking|>Let me look at the fur and the") == ""


NAMES = ["tench", "goldfish", "great white shark", "shark", "hen", "cock"]


def test_suffix_fallback_when_markers_were_dropped():
    from parse import match_name

    assert match_name("A fish, orange, in a bowl.goldfish", NAMES) == ("goldfish", "suffix")


def test_suffix_fallback_takes_the_longest_name():
    from parse import match_name

    assert match_name("Big teeth, open sea. great white shark", NAMES) == ("great white shark", "suffix")


def test_exact_answer_is_not_a_fallback():
    from parse import match_name

    assert match_name("tench", NAMES) == ("tench", "exact")


def test_no_name_at_the_end():
    from parse import match_name

    assert match_name("Let me look at the fur and the", NAMES) == ("", "none")


# Thinking-on runs (2026-12-10): Qwen4 closes its reasoning with </think> (the <think> opener is in the prompt);
# Gemma 4 wraps it in <|channel>thought ... <channel|>. Output kept with special tokens.


def test_qwen4_answer_after_think():
    assert parse_answer("The fish is orange, in a bowl.\n</think>\n\ngoldfish<|im_end|>", fmt="qwen4") == "goldfish"


def test_qwen4_direct_answer_with_empty_think():
    assert parse_answer("</think>\n\ntench", fmt="qwen4") == "tench"


def test_qwen4_cut_off_inside_reasoning_is_empty():
    assert parse_answer("Looking at the fur, it could be a tench or a", fmt="qwen4") == ""


def test_qwen4_reasoning_names_ignored():
    assert parse_answer("Maybe tench? No.</think>great white shark", fmt="qwen4") == "great white shark"


def test_gemma4_answer_after_channel():
    raw = "<|channel>thought\nOrange fish, round bowl.<channel|>goldfish<turn|>"
    assert parse_answer(raw, fmt="gemma4") == "goldfish"


def test_gemma4_cut_off_inside_channel_is_empty():
    assert parse_answer("<|channel>thought\nThe dog has a curly coat and", fmt="gemma4") == ""


def test_gemma4_reopened_channel_after_answer_is_empty():
    assert parse_answer("<|channel>thought\na<channel|>x<|channel>thought\nmore", fmt="gemma4") == ""


def test_gemma4_no_markers_at_all_is_empty():
    assert parse_answer("goldfish", fmt="gemma4") == ""


def test_thinking_answer_must_be_exact_not_suffix():
    from parse import answer_for

    assert answer_for("x</think>not a goldfish<|im_end|>", NAMES, "qwen4") == ("", "none")
    assert answer_for("x</think>goldfish<|im_end|>", NAMES, "qwen4") == ("goldfish", "exact")
    assert answer_for("<|content_thinking|>a.goldfish", NAMES, None) == ("", "none")
