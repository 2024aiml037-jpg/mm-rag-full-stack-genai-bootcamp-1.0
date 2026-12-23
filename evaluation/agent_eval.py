"""Score a saved bank policy lookup trace without calling a tool or an LLM."""

import os

from ragas.messages import AIMessage, HumanMessage, ToolCall, ToolMessage
from ragas.metrics.collections import ToolCallAccuracy


def main() -> int:
    os.environ.setdefault("RAGAS_DO_NOT_TRACK", "true")
    conversation = [
        HumanMessage(content="Where do I freeze a misplaced debit card?"),
        AIMessage(
            content="",
            tool_calls=[ToolCall(name="lookup_policy", args={"topic": "debit_card_freeze"})],
        ),
        ToolMessage(content="Open the mobile app and freeze the card under Cards."),
        AIMessage(content="Open the mobile app and freeze the card under Cards."),
    ]
    expected = [ToolCall(name="lookup_policy", args={"topic": "debit_card_freeze"})]
    score = ToolCallAccuracy().score(
        user_input=conversation, reference_tool_calls=expected
    ).value
    print(f"tool_call_accuracy={score:.2f}")
    return 0 if score == 1.0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
