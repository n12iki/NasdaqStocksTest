from google.adk.agents.llm_agent import Agent
from tools.data.database_tools import get_data


root_agent = Agent(
    model="gemini-3.8-flash",
    name="root_agent",
    description="A helpful assistant for user questions.",
    instruction="Answer user questions to the best of your knowledge",
    tools=[get_data],
)
