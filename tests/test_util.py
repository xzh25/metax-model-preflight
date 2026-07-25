from __future__ import annotations

from unittest.mock import patch

from metax_model_preflight.util import detect_build_revision, redact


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
        "database_password": "password",
        "authorization_header": "Bearer secret",
        "cookie_value": "session=secret",
        "message": (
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
        "database_password": "<redacted>",
        "authorization_header": "<redacted>",
        "cookie_value": "<redacted>",
        "message": (
            "use <redacted-hf-token> then <redacted-github-token> "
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
