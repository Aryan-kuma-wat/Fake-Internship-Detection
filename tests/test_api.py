import pytest

from fakejob.api import MAX_CHARACTERS, create_app


@pytest.fixture
def client():
    return create_app().test_client()


@pytest.mark.parametrize(
    "path",
    [
        "/",
        "/web/app.js",
        "/web/engine.js",
        "/web/style.css",
        "/web/model.json",
        "/web/rules.json",
        "/reports/metrics.json",
    ],
)
def test_demo_files_are_served(client, path):
    assert client.get(path).status_code == 200


def test_files_outside_web_are_not_served(client):
    assert client.get("/web/../README.md").status_code == 404
    assert client.get("/web/%2e%2e/README.md").status_code == 404


def test_analyse(client):
    response = client.post("/api/analyse", json={"text": "Pay Rs. 999 registration fee to start."})
    assert response.status_code == 200
    assert response.get_json()["verdict"] == "high"


@pytest.mark.parametrize("body", [None, [], {}, {"text": None}, {"text": 5}, {"text": "  "}])
def test_bad_input_gets_a_clear_error(client, body):
    response = client.post("/api/analyse", json=body)
    assert response.status_code == 400
    assert "text" in response.get_json()["error"]


def test_invalid_json(client):
    response = client.post("/api/analyse", data="{oops", content_type="application/json")
    assert response.status_code == 400


def test_oversized_input(client):
    assert client.post("/api/analyse", json={"text": "a" * (MAX_CHARACTERS + 1)}).status_code == 413
