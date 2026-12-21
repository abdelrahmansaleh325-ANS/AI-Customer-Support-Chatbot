"""Small reproducible evaluation set for the FAQ retrieval baseline."""
from pathlib import Path
from src.chatbot import CustomerSupportBot

bot = CustomerSupportBot(Path(__file__).parent / "data" / "faq.json")
examples = [
    ("Where is my order?", "orders"),
    ("How many days does shipping take?", "shipping"),
    ("I need to send my item back", "returns"),
    ("I cannot remember my login password", "account"),
    ("What movies are popular?", None),
]

correct = 0
for question, expected_category in examples:
    result = bot.answer(question)
    predicted = None if result.escalated else result.category
    is_correct = predicted == expected_category
    correct += int(is_correct)
    print(f"Question: {question}\nExpected: {expected_category} | Predicted: {predicted} | "
          f"Similarity: {result.confidence:.3f} | Correct: {is_correct}\n")

print(f"Exact category / escalation accuracy: {correct}/{len(examples)} = {correct / len(examples):.1%}")
