from enum import Enum
from dataclasses import dataclass, field
from typing import List, Optional, Any, Dict
from .prompt import system_prompt


# === ENUMS ===

class AgentMode(Enum):
    """Different modes an agent can operate in"""
    SUBAGENT = "subagent"
    BUILD = "build"
    PLAN = "plan"


class MessageRole(Enum):
    """Who sent the message"""
    USER = "user"
    ASSISTANT = "assistant"
    SYSTEM = "system"


class ToolCallStatus(Enum):
    """Status of a tool call"""
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    ERROR = "error"


# === DATA CLASSES ===

@dataclass
class ToolCall:
    """A tool call requested by the LLM"""
    id: str
    name: str
    arguments: Dict[str, Any]
    status: ToolCallStatus = ToolCallStatus.PENDING
    result: Optional[str] = None


@dataclass
class Message:
    """A message in the conversation"""
    role: MessageRole
    content: str
    tool_calls: Optional[List[ToolCall]] = None  # For assistant messages with tool calls


@dataclass
class LLMResponse:
    """Response from the LLM"""
    content: str  # The text response
    tool_calls: List[ToolCall] = field(default_factory=list)  # Any tool calls

    @property
    def has_tool_calls(self) -> bool:
        """Check if response includes tool calls"""
        return len(self.tool_calls) > 0


@dataclass
class Agent:
    """Agent configuration"""
    name: str
    model: str = "gpt-4o"
    system_prompt: str = system_prompt
    max_steps: int = 10
    mode: AgentMode = AgentMode.BUILD
