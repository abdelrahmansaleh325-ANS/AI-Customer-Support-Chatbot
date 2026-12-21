from pathlib import Path
from src.chatbot import CustomerSupportBot

FAQ_PATH = Path(__file__).parents[1] / "data" / "faq.json"


def test_known_question_returns_relevant_answer():
    bot = CustomerSupportBot(FAQ_PATH)
    result = bot.answer("How do I track my package?")
    assert result.answer
    assert result.category == "orders"
    assert result.escalated is False


def test_unknown_question_escalates():
    bot = CustomerSupportBot(FAQ_PATH, confidence_threshold=0.30)
    result = bot.answer("Can you recommend a movie for tonight?")
    assert result.escalated is True
    assert result.category is None


def test_empty_message_is_handled():
    bot = CustomerSupportBot(FAQ_PATH)
    result = bot.answer("   ")
    assert "enter a question" in result.answer.lower()
