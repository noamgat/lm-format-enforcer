import json
from typing import List

import pytest

from .test_jsonschemaparser import _test_json_schema_parsing_with_string


@pytest.mark.parametrize("string_format,valid,invalid", [
    ("date", ["2026-12-31", "2024-02-29", "2026-04-30"], ["not-valid", "", "2026-13-01", "2026-04-31", "2024-02-30", "2026-02-29", "1900-02-29", "2026-1-1", "2026-12-311"]),
    ("time", ["23:59:59Z", "00:00:00.123+05:30"], ["not-valid", "24:00:00Z", "12:60:00Z", "12:00:00", "12:00Z"]),
    ("date-time", ["2026-12-31T23:59:59Z", "2026-12-31T00:00:00.5-08:00"], ["not-valid", "2026-12-31", "2026-12-31T23:59:59", "2026-02-30T00:00:00Z"]),
    ("ipv4", ["0.0.0.0", "192.168.1.255"], ["not-valid", "256.1.1.1", "1.2.3", "1.2.3.4.5", "01.2.3.4"]),
    ("email", ["a@b.co", "first.last+tag@mail.example-site.com"], ["not-valid", "a@b", "@b.co", "a..b@c.com", ".a@b.co", "a@-b.co", "a@b-.co", "a b@c.co"]),
    ("uuid", ["123e4567-e89b-12d3-a456-426614174000", "123E4567-E89B-12D3-A456-426614174000"], ["not-valid", "123e4567e89b12d3a456426614174000", "123e4567-e89b-12d3-a456-42661417400g"]),
])
def test_string_format(string_format: str, valid: List[str], invalid: List[str]):
    schema = {"type": "object", "properties": {"key": {"type": "string", "format": string_format}}, "required": ["key"]}
    for value in valid:
        _test_json_schema_parsing_with_string(json.dumps({"key": value}), schema, True)
    for value in invalid:
        _test_json_schema_parsing_with_string(json.dumps({"key": value}), schema, False)


@pytest.mark.parametrize("value,schema", [
    # Unknown formats are not enforced
    ("not-valid", {"type": "string", "format": "custom"}),
    # The other constraints take precedence over the format
    ("abc", {"type": "string", "format": "date", "pattern": "[a-c]+"}),
    ("not-valid", {"type": "string", "format": "date", "enum": ["not-valid"]}),
    ("not-valid", {"type": "string", "format": "date", "minLength": 9, "maxLength": 9}),
])
def test_string_format_not_enforced(value: str, schema: dict):
    _test_json_schema_parsing_with_string(json.dumps(value), schema, True)
