"""ProviderStrategy: Gemini fills the schema itself.

ToolStrategy (word_count_agent.py) makes the model call an extra tool
to return the fields. ProviderStrategy asks the model for JSON that
already matches the class, then LangChain parses it into that class.

Run:
    python provider_strategy.py
"""

from langchain.agents import create_agent
from langchain.agents.structured_output import ProviderStrategy
from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage
from pydantic import BaseModel, Field


class CityFact(BaseModel):
    """Answer shape filled by the model."""

    city: str = Field(description="City named in the question")
    country: str = Field(description="Country that city is in")
    sentence: str = Field(description="One short sentence stating the country")


model = init_chat_model("gemini-3.5-flash", model_provider="google_genai")

agent = create_agent(
    model=model,
    system_prompt="Answer using only the structured fields.",
    response_format=ProviderStrategy[CityFact](CityFact),
)

result = agent.invoke(
    {"messages": [HumanMessage(content="Which country is Paris in?")]}
)

answer = result["structured_response"]
print(answer.model_dump_json())
print(answer)
print(answer.city)
print(answer.country)
print(answer.sentence)
