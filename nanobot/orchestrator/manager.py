"""Orchestrator manager."""

import asyncio
from pathlib import Path
from typing import Any, Dict

from loguru import logger

from nanobot.agent.subagent import SubagentManager
from nanobot.config.loader import load_config
from nanobot.providers.base import LLMProvider
from nanobot.orchestrator.config import OrchestratorConfig, load_orchestrator_config
from nanobot.bus.queue import MessageBus
from nanobot.config.schema import Config

class SwarmOrchestrator:
    def __init__(self, config_path: Path, workspace: Path, bus: MessageBus, provider: LLMProvider, base_config: Config):
        self.config_path = config_path
        self.workspace = workspace
        self.bus = bus
        self.provider = provider
        self.base_config = base_config
        self.config = load_orchestrator_config(self.config_path)
        self.agents: Dict[str, SubagentManager] = {}

    def setup_agents(self):
        for agent_cfg in self.config.agents:
            # Create a specialized SubagentManager for each agent
            manager = SubagentManager(
                provider=self.provider,
                workspace=self.workspace,
                bus=self.bus,
                model=agent_cfg.model or self.base_config.agents.defaults.model,
                temperature=agent_cfg.temperature,
                max_tokens=self.base_config.agents.defaults.max_tokens,
                reasoning_effort=self.base_config.agents.defaults.reasoning_effort,
                brave_api_key=self.base_config.tools.web.search.api_key or None,
                web_proxy=self.base_config.tools.web.proxy or None,
                exec_config=self.base_config.tools.exec,
                restrict_to_workspace=self.base_config.tools.restrict_to_workspace,
            )

            # SubagentManager uses _build_subagent_prompt which is hardcoded.
            # We will override the prompt for this specific agent.
            def build_custom_prompt(cfg=agent_cfg, orig_func=manager._build_subagent_prompt):
                base_prompt = orig_func()
                if cfg.system_prompt:
                    base_prompt = base_prompt.replace("You are a subagent spawned by the main agent to complete a specific task.", cfg.system_prompt)
                return base_prompt

            manager._build_subagent_prompt = build_custom_prompt
            self.agents[agent_cfg.name] = manager
            logger.info("Initialized agent: {}", agent_cfg.name)

    async def dispatch_task(self, agent_name: str, task: str, session_key: str | None = None) -> str:
        if agent_name not in self.agents:
            raise ValueError(f"Agent {agent_name} not found in orchestrator config.")

        manager = self.agents[agent_name]
        logger.info("Dispatching task to {}: {}", agent_name, task)
        return await manager.spawn(task, label=f"Orchestrated Task ({agent_name})", session_key=session_key)

    async def run(self):
        self.setup_agents()
        logger.info("Swarm orchestrator started with {} agents.", len(self.agents))
