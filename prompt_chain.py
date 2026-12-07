"""Small LangChain example: a prompt piped into a chat model.

Run:
    source .venv/bin/activate
    python prompt_chain.py

Set GOOGLE_API_KEY or GEMINI_API_KEY to call Gemini. Without a key, a
local stand-in model replies so you can still see the chain run.
"""

import os

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

prompt = ChatPromptTemplate.from_messages(
    [
        ("system", "Answer in one short sentence."),
        ("human", "{question}"),
    ]
)


def build_model():
    if os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY"):
        from langchain.chat_models import init_chat_model

        # google_genai is the Gemini API (AI Studio key), not Vertex AI.
        return init_chat_model("gemini-3.5-flash", model_provider="google_genai")

    from langchain_core.language_models.fake_chat_models import FakeListChatModel

    return FakeListChatModel(
        responses=[
            "LangChain is a framework for building applications with language models."
        ]
    )


chain = prompt | build_model() | StrOutputParser()


if __name__ == "__main__":
    question = "What is LangChain?"
    answer = chain.invoke({"question": question})
    print(f"Q: {question}")
    print(f"A: {answer}")
    if not (os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")):
        print(
            "\n(No GOOGLE_API_KEY or GEMINI_API_KEY set, so this used a local stand-in model.)"
        )
