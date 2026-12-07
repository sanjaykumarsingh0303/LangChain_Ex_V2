from langchain.agents import create_agent
from langchain.agents.middleware import after_agent, before_agent, wrap_tool_call
from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage

model = init_chat_model("gemini-3.5-flash", model_provider="google_genai")


@before_agent
def mark_start(state, runtime):
    print("1. before_agent")


@wrap_tool_call
def around_tool(request, handler):
    print("2. before tool", request.tool_call["name"])
    result = handler(request)
    print("3. after tool", result.content)
    return result


@after_agent
def mark_end(state, runtime):
    print("4. after_agent")


def word_count(text: str) -> int:
    """Count the words in a piece of text."""
    return len(text.split())


agent = create_agent(
    model=model,
    tools=[word_count],
    middleware=[mark_start, around_tool, mark_end],
)

agent.invoke(
    {
        "messages": [
            HumanMessage(content="How many words are in 'LangChain agents call tools'?")
        ]
    }
)
