
import os
from src.types import Agent
from src.llm.openai import OpenAILLM
from src.runtime.loop import TurnLoop


def main():
    # Get API key from environment
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        print("Error: OPENAI_API_KEY environment variable not set")
        return

    # Create agent configuration
    agent = Agent(
        name="simple-agent",
        model="gpt-4o-mini",
        system_prompt="You are a helpful coding assistant. Be concise.",
        max_steps=5
    )

    # Create LLM client
    llm = OpenAILLM(api_key=api_key, model=agent.model)

    # Create turn loop
    loop = TurnLoop(llm=llm, agent=agent)

    # Run with a test message
    print("-" * 50)
    print("running Agent")
    print("=" * 50)

    user_input = input("\nYou: ")
    response = loop.run(user_input)

    print(f"\nAssistant: {response}")


if __name__ == "__main__":
    main()
