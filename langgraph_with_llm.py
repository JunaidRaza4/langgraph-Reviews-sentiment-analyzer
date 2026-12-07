import os
from typing import Literal, TypedDict
from pydantic import BaseModel, Field
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import StateGraph, START, END


class SentimentSchema(BaseModel):
    sentiment: Literal["Positive", "Negative", "Neutral"] = Field(
        description="Overall sentiment of the review."
    )
    reason: str = Field(
        description="Short reason explaining why this sentiment was chosen."
    )


class ReviewState(TypedDict):
    review: str
    sentiment: str
    response: str


def get_llm() -> ChatGoogleGenerativeAI:
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise ValueError("GOOGLE_API_KEY environment variable set nahi hai.")
    return ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        google_api_key=api_key,
        temperature=0.1,
    )


def build_workflow():
    llm = get_llm()
    structured_llm = llm.with_structured_output(SentimentSchema)

    def find_sentiment(state: ReviewState) -> dict:
        prompt = f"Find the sentiment of this review:\n{state['review']}"
        result: SentimentSchema = structured_llm.invoke(prompt)
        formatted_response = f"Sentiment: {result.sentiment} | Reason: {result.reason}"
        return {
            "sentiment": result.sentiment,
            "response": formatted_response,
        }

    graph = StateGraph(ReviewState)
    graph.add_node("find_sentiment", find_sentiment)
    graph.add_edge(START, "find_sentiment")
    graph.add_edge("find_sentiment", END)
    return graph.compile()


if __name__ == "__main__":
    workflow = build_workflow()
    sample_review = "Film achi thi or maza bhi aya magar Hero ka Role acha nai tha"
    output = workflow.invoke({"review": sample_review})
    print("Sentiment:", output["sentiment"])
    print("Response:", output["response"])