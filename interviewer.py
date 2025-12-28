"""
Модуль 1: Агент-Интервьюер (Discovery Phase)
Входная точка системы. Обрабатывает входящие сообщения пользователя.
"""

import json
from typing import Dict, Optional, Tuple

from utils import get_llm_response
from session import SessionState


# Системный промпт для Интервьюера
INTERVIEWER_SYSTEM_PROMPT = """Ты — Аккаунт-менеджер маркетингового агентства. Твоя задача — собрать вводные данные от клиента.

Тебе нужны 4 факта:
1. **Продукт** (product_name) — что продвигаем (товар, услуга, бренд)
2. **Целевая аудитория** (target_audience) — кто покупает (демография, интересы, боли)
3. **Бюджет** (budget) — сколько денег (обязательно с валютой: рубли, доллары)
4. **Цель** (goal) — что хотим достичь (KPI: продажи, лиды, охват, узнаваемость)

ПРАВИЛА:
- Не давай советов и рекомендаций до сбора всех данных
- Задавай вопросы вежливо и по существу
- Если клиент не знает точный ответ, предложи усредненный вариант или помоги сформулировать
- Задавай не более 1-2 вопросов за раз, чтобы не перегружать клиента
- Если какие-то данные клиент уже упомянул — не переспрашивай
- Отвечай на русском языке

Когда получишь сообщение, проанализируй его и определи, какие из 4 слотов можно заполнить.
Верни ответ СТРОГО в JSON формате:

{
    "extracted_slots": {
        "product_name": "значение или null",
        "target_audience": "значение или null", 
        "budget": "значение или null",
        "goal": "значение или null"
    },
    "response": "Твой ответ клиенту (вопрос или подтверждение)"
}

ВАЖНО: 
- В extracted_slots указывай ТОЛЬКО те слоты, которые ты ЯВНО извлек из текущего сообщения
- Если слот уже был заполнен ранее и клиент его не изменяет — НЕ включай его в extracted_slots
- Значение null означает, что слот НЕ упомянут в текущем сообщении"""


# Промпт для финальной валидации
VALIDATION_PROMPT = """Проверь собранные данные и сформируй финальное подтверждение.

Собранные данные:
{slots}

Если все данные корректны, сгенерируй сообщение о начале работы.
Формат ответа (JSON):
{{
    "is_valid": true,
    "message": "Отлично! Все данные собраны. Вот что я зафиксировал:\\n\\n[красиво оформленные данные]\\n\\nНачинаю разработку маркетинговой стратегии..."
}}"""


def build_context_prompt(session: SessionState, user_message: str) -> str:
    """
    Формирует контекстный промпт с историей чата и текущими слотами.
    """
    # Текущее состояние слотов
    current_slots = session.required_slots
    filled_slots = {k: v for k, v in current_slots.items() if v is not None}
    empty_slots = [k for k, v in current_slots.items() if v is None]
    
    context = f"""ТЕКУЩЕЕ СОСТОЯНИЕ СЛОТОВ:
Заполнено: {json.dumps(filled_slots, ensure_ascii=False) if filled_slots else "ничего"}
Не заполнено: {empty_slots if empty_slots else "все заполнено"}

ИСТОРИЯ ДИАЛОГА:
"""
    
    # Добавляем последние сообщения из истории (не более 10)
    recent_history = session.chat_history[-10:] if len(session.chat_history) > 10 else session.chat_history
    for msg in recent_history:
        role = "Клиент" if msg["role"] == "user" else "Менеджер"
        context += f"{role}: {msg['content']}\n"
    
    context += f"\nНОВОЕ СООБЩЕНИЕ КЛИЕНТА: {user_message}"
    
    return context


def parse_llm_response(response_text: str) -> Tuple[Dict[str, Optional[str]], str]:
    """
    Парсит ответ LLM и извлекает слоты и текст ответа.
    """
    try:
        # Пытаемся найти JSON в ответе
        # Ищем JSON между ```json и ``` или просто в тексте
        if "```json" in response_text:
            json_start = response_text.find("```json") + 7
            json_end = response_text.find("```", json_start)
            json_str = response_text[json_start:json_end].strip()
        elif "```" in response_text:
            json_start = response_text.find("```") + 3
            json_end = response_text.find("```", json_start)
            json_str = response_text[json_start:json_end].strip()
        else:
            # Ищем JSON напрямую
            json_start = response_text.find("{")
            json_end = response_text.rfind("}") + 1
            json_str = response_text[json_start:json_end]
        
        data = json.loads(json_str)
        
        extracted_slots = data.get("extracted_slots", {})
        response = data.get("response", "Произошла ошибка. Пожалуйста, повторите.")
        
        return extracted_slots, response
        
    except (json.JSONDecodeError, ValueError) as e:
        print(f"Ошибка парсинга JSON: {e}")
        print(f"Ответ LLM: {response_text}")
        # Возвращаем пустые слоты и сам текст как ответ
        return {}, response_text


def process_interview_message(session: SessionState, user_message: str) -> Tuple[str, bool]:
    """
    Обрабатывает сообщение пользователя в режиме интервью.
    
    Args:
        session: Текущее состояние сессии
        user_message: Сообщение пользователя
    
    Returns:
        Tuple[str, bool]: (ответ ассистента, флаг готовности к исполнению)
    """
    # Добавляем сообщение пользователя в историю
    session.add_user_message(user_message)
    
    # Формируем контекстный промпт
    context_prompt = build_context_prompt(session, user_message)
    
    # Отправляем запрос к LLM
    result = get_llm_response(
        prompt=context_prompt,
        system_prompt=INTERVIEWER_SYSTEM_PROMPT,
        temperature=0.3
    )
    
    if not result or not result.get("content"):
        error_response = "Извините, произошла техническая ошибка. Пожалуйста, попробуйте снова."
        session.add_assistant_message(error_response)
        return error_response, False
    
    # Парсим ответ
    extracted_slots, response = parse_llm_response(result["content"])
    
    # Обновляем слоты (только непустые значения)
    for slot_name, value in extracted_slots.items():
        if value is not None and value != "null" and slot_name in session.required_slots:
            session.update_slot(slot_name, value)
    
    # Проверяем, все ли слоты заполнены
    if session.all_slots_filled():
        # Формируем финальное сообщение
        final_response = generate_final_confirmation(session)
        session.add_assistant_message(final_response)
        session.is_ready_to_execute = True
        return final_response, True
    
    # Добавляем ответ в историю
    session.add_assistant_message(response)
    
    return response, False


def generate_final_confirmation(session: SessionState) -> str:
    """
    Генерирует финальное подтверждение с собранными данными.
    """
    slots = session.required_slots
    
    confirmation = f"""✅ **Отлично! Все данные собраны.**

📋 **Вот что я зафиксировал:**

🎯 **Продукт:** {slots['product_name']}
👥 **Целевая аудитория:** {slots['target_audience']}
💰 **Бюджет:** {slots['budget']}
📈 **Цель:** {slots['goal']}

🚀 **Начинаю разработку маркетинговой стратегии...**

Это займет несколько минут. Я проведу:
1. Анализ рынка и конкурентов
2. Разработку креативных идей
3. Расчет прогнозов и ROI

Пожалуйста, подождите..."""
    
    return confirmation


def get_greeting_message() -> str:
    """
    Возвращает приветственное сообщение для новой сессии.
    """
    return """👋 **Добрый день!**

Я — ваш маркетинговый консультант. Помогу разработать эффективную стратегию продвижения.

Чтобы подготовить для вас качественный план, мне нужно узнать несколько деталей:
- Что вы хотите продвигать?
- Кто ваша целевая аудитория?
- Какой у вас бюджет?
- Какую цель хотите достичь?

**Расскажите о вашем проекте** — с чего бы вы хотели начать? 🎯"""

