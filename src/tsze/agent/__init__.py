"""Subpacote do agente consumidor TS-Zé."""

from tsze.agent.loop import AgentAnswer, AgentConfig, AnswerStatus, TSZeAgent
from tsze.agent.prompts import PROMPT_VERSION, build_system_prompt
from tsze.agent.tools import ToolRouter, get_agent_tool_definitions

__all__ = [
    "AgentAnswer",
    "AgentConfig",
    "AnswerStatus",
    "PROMPT_VERSION",
    "TSZeAgent",
    "ToolRouter",
    "build_system_prompt",
    "get_agent_tool_definitions",
]
