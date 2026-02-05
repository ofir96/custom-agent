from email import message
from typing import List, Optional, Dict, Any
from openai import OpenAI

from .base import BaseLLM
from ..types import Message, LLMResponse, ToolCall, MessageRole
from ..prompt import system_prompt

class OpenAILLM(BaseLLM):
    """OpenAI implementation of BaseLLM"""

    def __init__(self, api_key: str, model: str = "gpt-4o"):
        self.client = OpenAI(api_key=api_key)
        self.model = model

    def chat(
        self,
        messages: List[Message],
        tools: Optional[List[Dict[str, Any]]] = None
    ):
        """Send messages to OpenAI and get response"""

        # Convert our Message format to OpenAI format
        openai_messages = self._convert_messages(messages)

        # Build the API call arguments
        kwargs = {
            "model": self.model,
            "messages": openai_messages,
        }

        # Add tools if provided
        if tools:
            kwargs["tools"] = tools

        # Call OpenAI API
        response = self.client.chat.completions.create(**kwargs)

        # Parse the response
        return self._parse_response(response)

    def _convert_messages(self, messages: List[Message]) -> List[Dict]:
        """Convert our Message objects to OpenAI format"""
        openai_messages = []

        for msg in messages:
            openai_msg = {
                "role": msg.role.value,  # Convert enum to string
                "content": msg.content
            }
            openai_messages.append(openai_msg)

        return openai_messages

    def _parse_response(self, response) -> LLMResponse:
        """Parse OpenAI response into our LLMResponse format"""
        choice = response.choices[0]
        message = choice.message

        # Extract content (might be None if only tool calls)
        content = message.content or ""

        # Extract tool calls if present
        tool_calls = []
        if message.tool_calls:
            for tc in message.tool_calls:
                tool_call = ToolCall(
                    id=tc.id,
                    name=tc.function.name,
                    arguments=tc.function.arguments  # This is a JSON string
                )
                tool_calls.append(tool_call)

        return LLMResponse(content=content, tool_calls=tool_calls)





