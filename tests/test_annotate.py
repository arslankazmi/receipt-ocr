"""
Unit tests for annotate_my_receipts.py helper functions.
No API calls — all tests are pure Python.
"""

import pytest
from scripts.annotate_my_receipts import (
    derive_filename,
    format_total,
    make_slug,
    strip_markdown_fences,
)


class TestMakeSlug:
    def test_basic(self):
        assert make_slug("Tesco") == "tesco"

    def test_whole_foods(self):
        assert make_slug("Whole Foods Market") == "whole-foods-market"

    def test_special_chars(self):
        # M&S Simply Food → m-s-simply-food
        result = make_slug("M&S Simply Food")
        assert result == "m-s-simply-food"

    def test_max_length(self):
        long_name = "A" * 30
        result = make_slug(long_name)
        assert len(result) <= 20

    def test_leading_trailing_hyphens_stripped(self):
        # e.g. "&Store&" → "store" (no leading/trailing dash)
        result = make_slug("&Store&")
        assert not result.startswith("-")
        assert not result.endswith("-")

    def test_numbers_preserved(self):
        assert make_slug("7-Eleven") == "7-eleven"

    def test_multiple_spaces(self):
        result = make_slug("Co-op  Food")
        # Multiple spaces/hyphens collapse to single hyphen
        assert "--" not in result


class TestFormatTotal:
    def test_whole_number(self):
        assert format_total(18.5) == "18-50"

    def test_pence(self):
        assert format_total(3.99) == "3-99"

    def test_zero_pence(self):
        assert format_total(20.0) == "20-00"

    def test_large(self):
        assert format_total(123.45) == "123-45"

    def test_string_input(self):
        # Should handle numeric strings gracefully
        assert format_total("9.99") == "9-99"


class TestDeriveFilename:
    def test_basic(self):
        result = derive_filename("2026-05-19", "Tesco", 18.5, set())
        assert result == "2026-05-19_tesco_18-50.jpg"

    def test_collision_resolution(self):
        existing = {"2026-05-19_tesco_18-50.jpg"}
        result = derive_filename("2026-05-19", "Tesco", 18.5, existing)
        assert result == "2026-05-19_tesco_18-50-2.jpg"

    def test_triple_collision(self):
        existing = {
            "2026-05-19_tesco_18-50.jpg",
            "2026-05-19_tesco_18-50-2.jpg",
        }
        result = derive_filename("2026-05-19", "Tesco", 18.5, existing)
        assert result == "2026-05-19_tesco_18-50-3.jpg"

    def test_slug_truncated(self):
        # Store names longer than 20 chars get truncated
        result = derive_filename("2026-01-01", "A" * 30, 5.0, set())
        parts = result.split("_")
        assert len(parts[1]) <= 20

    def test_jpg_extension(self):
        result = derive_filename("2026-01-01", "Asda", 34.72, set())
        assert result.endswith(".jpg")


class TestStripMarkdownFences:
    def test_json_fence(self):
        text = '```json\n{"key": "value"}\n```'
        result = strip_markdown_fences(text)
        assert result == '{"key": "value"}'

    def test_plain_fence(self):
        text = '```\n{"key": "value"}\n```'
        result = strip_markdown_fences(text)
        assert result == '{"key": "value"}'

    def test_no_fence(self):
        text = '{"key": "value"}'
        result = strip_markdown_fences(text)
        assert result == '{"key": "value"}'

    def test_whitespace_stripped(self):
        text = '  ```json\n{"a": 1}\n```  '
        result = strip_markdown_fences(text)
        assert result == '{"a": 1}'

    def test_multiline_json(self):
        text = '```json\n{\n  "store": "Tesco",\n  "total": 18.5\n}\n```'
        result = strip_markdown_fences(text)
        assert result.startswith("{")
        assert result.endswith("}")
