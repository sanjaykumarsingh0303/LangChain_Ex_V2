from langchain.agents import create_agent
from langchain.agents.middleware import HumanInTheLoopMiddleware
from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command


def word_count(text: str) -> int:
    """Count the words in a piece of text."""
    return len(text.split())


model = init_chat_model("gemini-3.5-flash", model_provider="google_genai")

# Pause when the model wants to call word_count.
review = HumanInTheLoopMiddleware(interrupt_on={"word_count": True})

agent = create_agent(
    model=model,
    tools=[word_count],
    system_prompt="You are a helpful assistant. Use tools when they help.",
    middleware=[review],
    checkpointer=InMemorySaver(),
)

config = {"configurable": {"thread_id": "word-count-1"}}

paused = agent.invoke(
    {
        "messages": [
            HumanMessage(content="How many words are in 'LangChain agents call tools'?")
        ]
    },
    config,
    version="v2",
)
action = paused.interrupts[0].value["action_requests"][0]
print(f"Tool: {action['name']}")
print(f"Args: {action['args']}")

choice = input("Approve this tool call? [y/n]: ").strip().lower()
if choice == "y":
    decision = {"type": "approve"}
else:
    decision = {"type": "reject", "message": "User rejected the tool call."}

continued = agent.invoke(
    Command(resume={"decisions": [decision]}),
    config,
    version="v2",
)
content = continued.value["messages"][-1].content
if isinstance(content, list):
    content = "".join(
        block.get("text", "") for block in content if isinstance(block, dict)
    )
print(content)
