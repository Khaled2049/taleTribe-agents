"""A 422 must not echo the request: it can hold a decrypted provider key."""

import os

import pytest
from fastapi.testclient import TestClient

os.environ.setdefault("CREDIT_PROXY_URL", "http://localhost:8080")
os.environ.setdefault("GOOGLE_CLOUD_PROJECT", "test-project")
os.environ.setdefault("MAX_REQUESTS_PER_MINUTE_PER_USER", "1000")
os.environ.setdefault("ENABLE_LOCAL_IMAGE_GENERATION", "false")

import server

SECRET = "sk-not-for-responses"


@pytest.mark.parametrize(
    "path,payload",
    [
        ("/ai/providers/validate", {"user_id": "", "provider": "x", "api_key": SECRET}),
        ("/ai/providers/validate", {"provider": "x", "api_key": SECRET}),
        (
            "/agent/execute",
            {
                "action": "enhanceWizardInput",
                "user_id": "u",
                "provider_config": {"api_key": SECRET},
            },
        ),
        (
            "/agent/execute",
            {
                "action": "enhanceWizardInput",
                "user_id": "u",
                "parameters": {"type": SECRET, "data": SECRET},
            },
        ),
        ("/assistant/run", {"v": 1, "providerConfig": {"apiKey": SECRET}}),
    ],
)
def test_validation_errors_do_not_echo_input(path, payload):
    response = TestClient(server.app).post(path, json=payload)
    assert response.status_code == 422, response.text
    assert SECRET not in response.text
    details = response.json()["error"]["details"]
    assert details and all(set(item) == {"type", "loc", "msg"} for item in details)
