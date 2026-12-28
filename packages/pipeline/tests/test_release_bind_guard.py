"""Regression for the unauthenticated local-service deployment boundary.

Every Uvicorn startup in these tests is intercepted. No network listener is
started, even for the synthetic non-loopback host arguments.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from isl_caption.cli import main


@pytest.fixture
def intercepted_server(monkeypatch):
    uvicorn = pytest.importorskip("uvicorn")
    pytest.importorskip("fastapi")
    from isl_caption import api

    created = []
    started = []
    app = object()

    def create_app(**kwargs):
        created.append(kwargs)
        return app

    def run(actual_app, **kwargs):
        assert actual_app is app
        started.append(kwargs)

    monkeypatch.setattr(api, "create_app", create_app)
    monkeypatch.setattr(uvicorn, "run", run)
    return created, started


@pytest.mark.parametrize("host", ["0.0.0.0", "::", "192.0.2.10", "public.example.invalid"])
def test_non_loopback_requires_deliberate_isolated_network_opt_in(host, intercepted_server, capsys):
    created, started = intercepted_server
    assert main(["serve", "--host", host]) == 2
    assert created == started == []
    diagnostic = capsys.readouterr().err
    assert "--allow-isolated-network-bind" in diagnostic
    assert "not a public authenticated service" in diagnostic


@pytest.mark.parametrize("args,expected_host", [
    ([], "127.0.0.1"),
    (["--host", "127.0.0.1"], "127.0.0.1"),
    (["--host", "::1"], "::1"),
    (["--host", "localhost"], "localhost"),
])
def test_loopback_cli_behavior_unchanged(args, expected_host, intercepted_server):
    created, started = intercepted_server
    assert main(["serve", *args, "--port", "8123"]) == 0
    assert len(created) == len(started) == 1
    assert started[0]["host"] == expected_host
    assert started[0]["port"] == 8123


def test_explicit_isolated_network_opt_in_is_not_public_auth(intercepted_server, capsys):
    created, started = intercepted_server
    assert main(["serve", "--host", "0.0.0.0", "--allow-isolated-network-bind"]) == 0
    assert len(created) == len(started) == 1
    assert started[0]["host"] == "0.0.0.0"
    diagnostic = capsys.readouterr().err
    assert "isolated" in diagnostic
    assert "not a public authenticated service" in diagnostic


def test_docker_entrypoint_keeps_explicit_internal_bind_and_host_ports_loopback(intercepted_server):
    """Exercise the exact image CLI arguments, without requiring Docker in unit tests."""
    root = Path(__file__).resolve().parents[3]
    dockerfile = (root / "deploy/Dockerfile.pipeline").read_text(encoding="utf-8")
    command = json.loads(next(line[4:] for line in dockerfile.splitlines() if line.startswith("CMD ")))
    assert command[0:2] == ["isl-caption", "serve"]
    assert "--allow-isolated-network-bind" in command
    assert command[command.index("--host") + 1] == "0.0.0.0"

    compose = (root / "deploy/docker-compose.yml").read_text(encoding="utf-8")
    # The only published ports must remain host-loopback; internal container
    # listeners are reachable from the Compose network, not from the Internet.
    published = []
    lines = compose.splitlines()
    for index, line in enumerate(lines):
        if line.strip() != "ports:":
            continue
        for item in lines[index + 1:]:
            if not item.strip().startswith("- "):
                break
            published.append(item.strip()[2:].strip('"\''))
    assert published == ["127.0.0.1:8000:8000", "127.0.0.1:${WEB_PORT:-8080}:80"]

    assert main(command[1:]) == 0
    created, started = intercepted_server
    assert len(created) == len(started) == 1
    assert started[0]["host"] == "0.0.0.0" and started[0]["port"] == 8000
