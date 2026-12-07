from langchain.agents import create_agent
from langchain.agents.middleware import SummarizationMiddleware
from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage

model = init_chat_model("gemini-3.5-flash", model_provider="google_genai")

# Summarize once the chat reaches 4 messages. Keep the last 2 as they are.
shorten = SummarizationMiddleware(
    model=model,
    trigger=("messages", 4),
    keep=("messages", 2),
)

agent = create_agent(
    model=model,
    system_prompt="Answer in one short sentence.",
    middleware=[shorten],
)

messages = [
    HumanMessage(content="My name is Sanjay."),
    HumanMessage(content="I am learning LangChain."),
    HumanMessage(content="I use Gemini."),
    HumanMessage(content="I wrote a word_count tool."),
    HumanMessage(content="That tool counts words in a sentence."),
    HumanMessage(content="What is my name?"),
]

result = agent.invoke({"messages": messages})

for message in result["messages"]:
    print(type(message).__name__, "->", message.content)
