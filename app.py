"""
Gradio интерфейс для маркетингового AI-агента.
Запуск: python app.py
"""

import gradio as gr
import threading
import queue
from typing import Generator, Tuple

from session import SessionState, session_manager
from interviewer import process_interview_message, get_greeting_message
from agents import MarketingCrew


# ==================== СТИЛИ ====================

CUSTOM_CSS = """
/* Основные цвета */
:root {
    --primary: #6366f1;
    --primary-dark: #4f46e5;
    --secondary: #8b5cf6;
    --accent: #10b981;
    --bg-dark: #0f172a;
    --bg-card: #1e293b;
    --bg-input: #334155;
    --text-primary: #f1f5f9;
    --text-secondary: #94a3b8;
    --border: #475569;
}

/* Основной контейнер */
.gradio-container {
    background: linear-gradient(135deg, var(--bg-dark) 0%, #1a1f2e 50%, var(--bg-dark) 100%) !important;
    font-family: 'Inter', -apple-system, sans-serif !important;
}

/* Текстовые поля */
textarea, input[type="text"] {
    background: var(--bg-input) !important;
    border: 1px solid var(--border) !important;
    border-radius: 8px !important;
    color: var(--text-primary) !important;
}

textarea:focus, input[type="text"]:focus {
    border-color: var(--primary) !important;
    box-shadow: 0 0 0 2px rgba(99, 102, 241, 0.2) !important;
}

/* Кнопки */
.primary-btn {
    background: linear-gradient(135deg, var(--primary), var(--secondary)) !important;
    border: none !important;
    border-radius: 8px !important;
    color: white !important;
    font-weight: 600 !important;
    padding: 12px 24px !important;
}

.primary-btn:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 8px 25px rgba(99, 102, 241, 0.4) !important;
}

.secondary-btn {
    background: transparent !important;
    border: 2px solid var(--border) !important;
    border-radius: 8px !important;
    color: var(--text-secondary) !important;
}

.secondary-btn:hover {
    border-color: var(--primary) !important;
    color: var(--text-primary) !important;
}

/* Результат */
.result-box {
    background: var(--bg-card) !important;
    border: 1px solid var(--border) !important;
    border-radius: 12px !important;
    padding: 1.5rem !important;
    min-height: 400px !important;
}

.result-box h1, .result-box h2, .result-box h3 {
    color: var(--primary) !important;
}

.result-box strong {
    color: var(--accent) !important;
}

/* Логи */
.logs-box textarea {
    background: #0d1117 !important;
    color: var(--accent) !important;
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 0.85rem !important;
    line-height: 1.4 !important;
}
"""


# ==================== ГЛОБАЛЬНОЕ СОСТОЯНИЕ ====================

current_session: SessionState = None


# ==================== ФУНКЦИИ ====================

def get_status_text(session: SessionState) -> str:
    """Возвращает текст статуса слотов."""
    if not session:
        return "📊 Начните диалог, чтобы собрать данные"
    
    slots = session.required_slots
    filled = sum(1 for v in slots.values() if v)
    
    status = f"📊 Собрано данных: {filled}/4\n\n"
    
    icons = {
        "product_name": "🎯 Продукт",
        "target_audience": "👥 ЦА",
        "budget": "💰 Бюджет",
        "goal": "📈 Цель"
    }
    
    for key, label in icons.items():
        value = slots.get(key)
        if value:
            display = value[:30] + "..." if len(str(value)) > 30 else value
            status += f"✅ {label}: {display}\n"
        else:
            status += f"⏳ {label}: не указано\n"
    
    return status


def run_analysis_streaming(session: SessionState) -> Generator[Tuple[str, str], None, None]:
    """Запускает анализ с реалтайм логами."""
    log_queue = queue.Queue()
    result_holder = {"result": None, "error": None}
    logs_buffer = []
    
    def log_callback(message: str):
        """Callback для записи логов в очередь."""
        log_queue.put(message)
    
    def run_crew():
        """Запускает анализ в отдельном потоке."""
        try:
            crew = MarketingCrew(log_callback=log_callback)
            result_holder["result"] = crew.run(session.required_slots)
        except Exception as e:
            result_holder["error"] = str(e)
        finally:
            log_queue.put(None)  # Сигнал завершения
    
    # Запускаем в отдельном потоке
    thread = threading.Thread(target=run_crew)
    thread.start()
    
    # Читаем логи в реальном времени
    while True:
        try:
            msg = log_queue.get(timeout=0.1)
            if msg is None:  # Сигнал завершения
                break
            logs_buffer.append(msg)
            yield "\n".join(logs_buffer), ""
        except queue.Empty:
            if not thread.is_alive():
                break
    
    thread.join()
    
    # Возвращаем финальный результат
    final_logs = "\n".join(logs_buffer)
    if result_holder["error"]:
        yield final_logs, f"❌ Ошибка: {result_holder['error']}"
    else:
        yield final_logs, result_holder["result"]


def chat_handler(message: str, history: list) -> Generator[Tuple[list, str, str, str], None, None]:
    """Обрабатывает сообщение с реалтайм обновлениями."""
    global current_session
    
    # Создаём сессию если нет
    if not current_session:
        current_session = session_manager.create_session()
    
    if not message.strip():
        yield history, get_status_text(current_session), "", ""
        return
    
    # Обрабатываем через интервьюера
    response, is_ready = process_interview_message(current_session, message)
    
    # Добавляем в историю
    history = history + [(message, response)]
    status = get_status_text(current_session)
    
    yield history, status, "", ""
    
    # Если готовы к анализу
    if is_ready and not current_session.execution_result:
        history = history + [(None, "⏳ **Запускаю AI-агентов...** Следите за логами справа →")]
        yield history, status, "", "🚀 Инициализация агентов...\n"
        
        # Запускаем анализ со streaming логами
        for logs, result in run_analysis_streaming(current_session):
            if result:
                current_session.execution_result = result
                history = history + [(None, "✅ **Готово!** Результат ниже ⬇️")]
                yield history, status, result, logs
            else:
                yield history, status, "", logs


def new_session_handler():
    """Создаёт новую сессию."""
    global current_session
    current_session = session_manager.create_session()
    greeting = get_greeting_message()
    return [(None, greeting)], get_status_text(current_session), WELCOME_TEXT, ""


# ==================== ИНТЕРФЕЙС ====================

WELCOME_TEXT = """### 👋 Добро пожаловать!

Этот AI-агент поможет разработать **маркетинговую стратегию**.

**Как это работает:**

1. 💬 **Расскажите о продукте** в чате слева
2. 📊 **Ответьте на вопросы** — бот соберёт данные
3. 🤖 **AI-агенты проведут анализ:**
   - 🔍 Исследуют рынок и конкурентов
   - 💡 Разработают креативные идеи  
   - 📈 Рассчитают прогнозы и ROI

**Результат:** готовая стратегия с бюджетами!
"""

EXAMPLES = [
    ["Хочу продвигать онлайн-курсы по Python"],
    ["Запускаю доставку шаурмы, бюджет 50к"],
    ["Нужна реклама для фитнес-приложения"],
]

# Создаём начальную сессию
current_session = session_manager.create_session()
INITIAL_GREETING = get_greeting_message()
INITIAL_STATUS = get_status_text(current_session)

with gr.Blocks(css=CUSTOM_CSS, theme=gr.themes.Base(), title="Marketing AI") as demo:
    
    gr.Markdown("""
# 🚀 Marketing AI Assistant
### Интеллектуальный помощник для маркетинговой стратегии
    """)
    
    with gr.Row():
        # Левая колонка - чат
        with gr.Column(scale=1):
            chatbot = gr.Chatbot(
                value=[(None, INITIAL_GREETING)],
                label="💬 Диалог",
                height=350
            )
            
            msg_input = gr.Textbox(
                label="Ваше сообщение",
                placeholder="Расскажите о вашем продукте...",
                lines=2
            )
            
            with gr.Row():
                send_btn = gr.Button(
                    "📤 Отправить",
                    variant="primary",
                    elem_classes=["primary-btn"]
                )
                clear_btn = gr.Button(
                    "🔄 Новая сессия",
                    variant="secondary",
                    elem_classes=["secondary-btn"]
                )
            
            status_output = gr.Textbox(
                value=INITIAL_STATUS,
                label="📋 Статус данных",
                lines=6,
                interactive=False
            )
            
            gr.Examples(
                examples=EXAMPLES,
                inputs=msg_input,
                label="💡 Примеры"
            )
        
        # Правая колонка - результат и логи
        with gr.Column(scale=2):
            result_output = gr.Markdown(
                value=WELCOME_TEXT,
                elem_classes=["result-box"]
            )
            
            logs_output = gr.Textbox(
                label="🔧 Логи агентов (realtime)",
                lines=12,
                interactive=False,
                elem_classes=["logs-box"]
            )
    
    gr.Markdown("---\n*Powered by DeepSeek V3 🤖 | Researcher → Strategist → Analyst*")
    
    # События
    send_btn.click(
        fn=chat_handler,
        inputs=[msg_input, chatbot],
        outputs=[chatbot, status_output, result_output, logs_output]
    ).then(
        fn=lambda: "",
        outputs=[msg_input]
    )
    
    msg_input.submit(
        fn=chat_handler,
        inputs=[msg_input, chatbot],
        outputs=[chatbot, status_output, result_output, logs_output]
    ).then(
        fn=lambda: "",
        outputs=[msg_input]
    )
    
    clear_btn.click(
        fn=new_session_handler,
        outputs=[chatbot, status_output, result_output, logs_output]
    )


# ==================== ЗАПУСК ====================

if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
        show_error=True
    )
