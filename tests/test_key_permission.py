"""A request past the API key check never fails with a 500 on its permission lookup."""

import asyncio

import pytest
from fastapi import FastAPI, HTTPException, Request
from fastapi.testclient import TestClient

from common import auth, model
from common.tabby_config import config
from endpoints.core.router import router
from endpoints.OAI.utils import common_

API = "test-api-key"
ADMIN = "test-admin-key"


@pytest.fixture(autouse=True)
def keys(monkeypatch):
    monkeypatch.setattr(auth, "DISABLE_AUTH", False)
    monkeypatch.setattr(auth, "AUTH_KEYS", auth.AuthKeys(api_key=API, admin_key=ADMIN))


@pytest.fixture
def client() -> TestClient:
    app = FastAPI()
    app.include_router(router)
    return TestClient(app, raise_server_exceptions=False)


@pytest.mark.parametrize(
    "headers, permission",
    [
        ({"x-api-key": API}, "api"),
        ({"authorization": f"Bearer {API}"}, "api"),
        ({"authorization": f"Bearer {ADMIN}"}, "admin"),
        ({"x-api-key": API, "x-admin-key": ADMIN}, "admin"),
        # Empty headers are ignored
        ({"x-api-key": API, "x-admin-key": ""}, "api"),
        ({"authorization": f"Bearer {API}", "x-admin-key": "", "x-api-key": ""}, "api"),
    ],
)
def test_permission_of_valid_keys(client, headers, permission):
    response = client.get("/v1/auth/permission", headers=headers)

    assert response.status_code == 200
    assert response.json() == {"permission": permission}


@pytest.mark.parametrize(
    "admin_key", ["wrong", "Bearer", "Bearer ", "Bearer wrong", "bearer-wrong"]
)
def test_bad_admin_key_is_unauthorized(client, admin_key):
    headers = {"x-api-key": API, "x-admin-key": admin_key}

    assert client.get("/v1/auth/permission", headers=headers).status_code == 401


def test_key_that_starts_with_bearer(client, monkeypatch):
    monkeypatch.setattr(auth, "AUTH_KEYS", auth.AuthKeys(api_key="bearer-key", admin_key=ADMIN))

    response = client.get("/v1/auth/permission", headers={"x-api-key": "bearer-key"})

    assert response.status_code == 200
    assert response.json() == {"permission": "api"}


@pytest.mark.parametrize("admin_key, status", [("", 200), ("wrong", 401), ("Bearer", 401)])
def test_model_list_with_admin_key_header(client, monkeypatch, tmp_path, admin_key, status):
    monkeypatch.setattr(model, "container", None)
    monkeypatch.setattr(config.model, "model_dir", str(tmp_path))
    headers = {"x-api-key": API, "x-admin-key": admin_key}

    assert client.get("/v1/models", headers=headers).status_code == status


def select_model(headers):
    raw = [(name.encode(), value.encode()) for name, value in headers.items()]
    request = Request({"type": "http", "headers": raw})
    asyncio.run(common_.load_inline_model("other", request))


@pytest.mark.parametrize("inline_loading", [False, True])
def test_model_selection_with_bad_admin_key_is_unauthorized(monkeypatch, inline_loading):
    monkeypatch.setattr(model, "container", None)
    monkeypatch.setattr(config.model, "inline_model_loading", inline_loading)

    with pytest.raises(HTTPException) as info:
        select_model({"x-api-key": API, "x-admin-key": "wrong"})

    assert info.value.status_code == 401


def test_model_selection_ignores_an_empty_admin_key(monkeypatch):
    monkeypatch.setattr(model, "container", None)
    monkeypatch.setattr(config.model, "inline_model_loading", False)

    select_model({"x-api-key": API, "x-admin-key": ""})
