from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest

from metax_model_preflight.util import detect_build_revision, read_json, redact


def test_redact_preserves_runtime_token_metrics_and_model_fields() -> None:
    value = {
        "generated_token_count": 2,
        "max_tokens": 2,
        "tokenizer": "Qwen/Qwen2.5",
        "pad_token_id": 151643,
    }

    assert redact(value) == value


def test_redact_removes_common_credentials_and_inline_hf_tokens() -> None:
    value = {
        "token": "plain-secret",
        "hf_token": "another-secret",
        "api-token": "third-secret",
        "accessToken": "camel-access-secret",
        "apiKey": "camel-api-secret",
        "clientSecret": "camel-client-secret",
        "serviceAccessTokenValue": "nested-camel-access-secret",
        "serviceApiKeyValue": "nested-camel-api-secret",
        "database_password": "password",
        "authorization_header": "Bearer secret",
        "cookie_value": "session=secret",
        "message": (
            "Authorization: Bearer header-secret "
            "Authorization Bearer whitespace-header-secret "
            "Bearer standalone-secret "
            "accessToken=inline-access-secret "
            "apiKey:inline-api-secret "
            "clientSecret=inline-client-secret "
            "use "
            + "hf_"
            + "abcdefghijklmnopqrstuvwxyz012345"
            + " then "
            + "ghp_"
            + "abcdefghijklmnopqrstuvwxyz012345"
            + " and "
            + "AKIA"
            + "ABCDEFGHIJKLMNOP"
            + " password=visible"
        ),
    }

    assert redact(value) == {
        "token": "<redacted>",
        "hf_token": "<redacted>",
        "api-token": "<redacted>",
        "accessToken": "<redacted>",
        "apiKey": "<redacted>",
        "clientSecret": "<redacted>",
        "serviceAccessTokenValue": "<redacted>",
        "serviceApiKeyValue": "<redacted>",
        "database_password": "<redacted>",
        "authorization_header": "<redacted>",
        "cookie_value": "<redacted>",
        "message": (
            "Authorization=<redacted> Authorization=<redacted> "
            "Bearer <redacted> accessToken=<redacted> apiKey=<redacted> "
            "clientSecret=<redacted> use <redacted-hf-token> "
            "then <redacted-github-token> "
            "and <redacted-aws-access-key> password=<redacted>"
        ),
    }


def test_build_revision_prefers_valid_explicit_value() -> None:
    with patch.dict(
        "os.environ",
        {"METAX_PREFLIGHT_BUILD_REVISION": "aBcDeF123"},
        clear=False,
    ):
        assert detect_build_revision() == "aBcDeF123"


def test_build_revision_rejects_invalid_explicit_value() -> None:
    with patch.dict(
        "os.environ",
        {"METAX_PREFLIGHT_BUILD_REVISION": "not a revision"},
        clear=False,
    ):
        assert detect_build_revision() is None


def test_read_json_rejects_non_finite_numbers(tmp_path: Path) -> None:
    path = tmp_path / "value.json"

    for constant in ("NaN", "Infinity", "-Infinity", "1e9999"):
        path.write_text(f'{{"value": {constant}}}', encoding="utf-8")
        with pytest.raises(ValueError, match="non-finite JSON number"):
            read_json(path)


def test_read_json_rejects_duplicate_object_keys(tmp_path: Path) -> None:
    path = tmp_path / "value.json"
    path.write_text(
        '{"outer": {"bits": 4, "bits": 8}}',
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="duplicate JSON object key"):
        read_json(path)
