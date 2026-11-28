"""AIDE 式编码 agent（受限工具 + 方案树归档）。"""

from .coder import AgentOutcome, CodingAgent, parse_metric
from .tools import ToolResult, Workspace, seed_workspace

__all__ = ["AgentOutcome", "CodingAgent", "Workspace", "ToolResult", "parse_metric", "seed_workspace"]
