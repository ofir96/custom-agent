from typing import List, Optional, Dict, Any

from ..types import Message, MessageRole, Agent, LLMResponse
from ..llm.base import BaseLLM


class TurnLoop:
    """
    The Turn Loop - heart of the agent.

    Runs a loop that:
    1. Sends messages to LLM
    2. Processes tool calls if any
    3. Continues until LLM responds without tool calls (or max steps)
    """

    def __init__(
        self,
        llm: BaseLLM,
        agent: Agent,
        tools: Optional[List[Dict[str, Any]]] = None
    ):
        self.llm = llm
        self.agent = agent
        self.tools = tools or []
        self.messages: List[Message] = []

        # Add system message if agent has one
        if agent.system_prompt:
            self.messages.append(
                Message(role=MessageRole.SYSTEM, content=agent.system_prompt)
            )

    def run(self, user_message: str) -> str:
        """
        Run the agent loop with a user message.

        Args:
            user_message: The user's input

        Returns:
            The final assistant response text
        """
        # Add user message
        self.messages.append(
            Message(role=MessageRole.USER, content=user_message)
        )

        step = 0
        while step < self.agent.max_steps:
            print(f"[Step {step + 1}/{self.agent.max_steps}]")

            # Call LLM
            response: LLMResponse = self.llm.chat(
                messages=self.messages,
                tools=self.tools 
            )

            # Add assistant response to messages
            self.messages.append(
                Message(
                    role=MessageRole.ASSISTANT,
                    content=response.content,
                    tool_calls=response.tool_calls if response.has_tool_calls else None
                )
            )

            # Check if there are tool calls
            if response.has_tool_calls:
                print(f"  Tool calls: {[tc.name for tc in response.tool_calls]}")
                # Execute tools and add results
                # For now, we'll add a placeholder
                for tool_call in response.tool_calls:
                    tool_result = self._execute_tool(tool_call)

                    # Add tool result as a message
                    self.messages.append(
                        Message(
                            role=MessageRole.USER,  # r
                            content=f"Tool {tool_call.name} result: {tool_result}"
                        )
                    )
            else:
                print(f"  Done! Final response received.")
                return response.content

            step += 1

        # Max steps reached
        print(f"  Max steps ({self.agent.max_steps}) reached!")
        return self.messages[-1].content if self.messages else "Max steps reached"

    def _execute_tool(self, tool_call) -> str:
        """
        Execute a tool call.

        TODO: Implement actual tool execution
        For now returns a placeholder.
        """
        # This is where you'll add tool execution logic
        return f"[Tool {tool_call.name} executed with args: {tool_call.arguments}]"
