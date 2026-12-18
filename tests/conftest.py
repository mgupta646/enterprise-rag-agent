from pathlib import Path

import pytest

from rag_agent.agent import Agent

TENANT = Path(__file__).resolve().parent.parent / "data" / "tenants" / "harborview"


@pytest.fixture
def agent(tmp_path) -> Agent:
    return Agent(TENANT, provider_name="offline", state_dir=tmp_path)
