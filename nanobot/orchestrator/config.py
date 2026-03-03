"""Orchestrator configuration schemas."""

import yaml
from pathlib import Path
from typing import Dict, List, Optional
from pydantic import BaseModel, Field

class AgentConfig(BaseModel):
    name: str
    description: Optional[str] = None
    system_prompt: Optional[str] = None
    model: Optional[str] = None
    temperature: float = 0.7
    max_iterations: int = 15

class OrchestratorConfig(BaseModel):
    agents: List[AgentConfig] = Field(default_factory=list)
    communication: Dict[str, str] = Field(default_factory=dict)

def load_orchestrator_config(path: Path) -> OrchestratorConfig:
    """Load and parse the orchestrator YAML configuration."""
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return OrchestratorConfig.model_validate(data)
