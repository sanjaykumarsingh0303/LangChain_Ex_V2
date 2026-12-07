from langchain.agents import create_agent
from langchain.agents.middleware import (
    ModelCallLimitMiddleware,
    ToolCallLimitMiddleware,
)
from langchain.agents.structured_output import ToolStrategy
from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field


class WordCountAnswer(BaseModel):
    """Final answer from the word-count agent."""

    word_count: int = Field(description="Number of words in the text")
    sentence: str = Field(description="One short sentence stating that count")


model = init_chat_model("gemini-3.5-flash", model_provider="google_genai")
tool_limit = ToolCallLimitMiddleware(tool_name="word_count", run_limit=2)
call_limit = ModelCallLimitMiddleware(run_limit=5)


def word_count(text: str) -> int:
    """Count the words in a piece of text."""
    return len(text.split())


agent = create_agent(
    model=model,
    tools=[word_count],
    system_prompt=SystemMessage(
        content="You are a helpful assistant. Use tools when they help."
    ),
    middleware=[call_limit, tool_limit],
    response_format=ToolStrategy[WordCountAnswer](WordCountAnswer),
)


result = agent.invoke(
    {
        "messages": [
            HumanMessage(content="How many words are in 'LangChain agents call tools'?")
        ]
    }
)


answer = result["structured_response"]
print(answer.word_count)
print(answer.sentence)
