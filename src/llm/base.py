from abc import ABC, abstractmethod
from typing import List, Optional, Dict, Any

from ..types import Message, LLMResponse


class BaseLLM(ABC):
    """
    Abstract base class for LLM providers.
    Implement this for OpenAI, Anthropic, etc.
    """

    @abstractmethod
    def chat(
        self,
        messages: List[Message],
        tools: Optional[List[Dict[str, Any]]] = None
    ) -> LLMResponse:
        """
        Send messages to the LLM and get a response.

        Args:
            messages: List of conversation messages
            tools: Optional list of tool definitions (for function calling)

        Returns:
            LLMResponse with content and optional tool_calls
        """
        pass
