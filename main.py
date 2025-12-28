"""
Главный контроллер системы.
Точка входа и функция handle_request для обработки запросов.
"""

import os
import json
from typing import Dict, Any, Optional, Tuple
from dataclasses import asdict

from dotenv import load_dotenv
load_dotenv()

from session import SessionState, SessionManager, session_manager
from interviewer import process_interview_message, get_greeting_message
from agents import run_marketing_analysis


# ==================== MAIN CONTROLLER ====================

def handle_request(
    user_message: str,
    session_id: Optional[str] = None
) -> Tuple[str, str, Dict[str, Any]]:
    """
    Главная функция-контроллер для обработки запросов.
    
    Args:
        user_message: Сообщение от пользователя
        session_id: ID существующей сессии (опционально)
    
    Returns:
        Tuple[str, str, Dict]: (ответ_ассистента, session_id, состояние_сессии)
    """
    
    # Получаем или создаем сессию
    session = session_manager.get_or_create_session(session_id)
    
    # Если сессия уже выполнила анализ — возвращаем результат
    if session.execution_result:
        return (
            "Анализ уже выполнен. Создайте новую сессию для нового запроса.",
            session.session_id,
            session.to_dict()
        )
    
    # Если режим исполнения уже активен — ждем завершения
    if session.is_ready_to_execute and not session.execution_result:
        # Запускаем анализ
        response = execute_marketing_analysis(session)
        return response, session.session_id, session.to_dict()
    
    # Режим интервью — обрабатываем сообщение
    response, is_ready = process_interview_message(session, user_message)
    
    # Если все слоты заполнены — автоматически запускаем анализ
    if is_ready:
        # Возвращаем сообщение о начале анализа
        # Сам анализ будет запущен при следующем вызове или асинхронно
        pass
    
    return response, session.session_id, session.to_dict()


def execute_marketing_analysis(session: SessionState) -> str:
    """
    Запускает маркетинговый анализ для заполненной сессии.
    
    Args:
        session: Сессия с заполненными слотами
    
    Returns:
        Результат анализа (Markdown отчет)
    """
    
    if not session.all_slots_filled():
        return "Ошибка: не все данные собраны для анализа."
    
    client_brief = session.required_slots
    
    # Запускаем агентскую систему
    try:
        result = run_marketing_analysis(client_brief)
    except Exception as e:
        result = f"❌ Ошибка при выполнении анализа: {str(e)}"
    
    # Сохраняем результат
    session.execution_result = result
    session.add_assistant_message(result)
    
    return result


def start_new_session() -> Tuple[str, str]:
    """
    Создает новую сессию и возвращает приветствие.
    
    Returns:
        Tuple[str, str]: (приветственное_сообщение, session_id)
    """
    session = session_manager.create_session()
    greeting = get_greeting_message()
    session.add_assistant_message(greeting)
    return greeting, session.session_id


def get_session_status(session_id: str) -> Optional[Dict[str, Any]]:
    """
    Получает текущий статус сессии.
    
    Args:
        session_id: ID сессии
    
    Returns:
        Словарь с состоянием сессии или None
    """
    session = session_manager.get_session(session_id)
    if session:
        return session.to_dict()
    return None


# ==================== CLI INTERFACE ====================

def run_cli():
    """
    Запускает интерактивный CLI интерфейс для тестирования.
    """
    print("=" * 60)
    print("🚀 Маркетинговый AI-ассистент")
    print("=" * 60)
    print("Введите 'exit' для выхода, 'new' для новой сессии")
    print("=" * 60)
    print()
    
    # Создаем новую сессию
    greeting, session_id = start_new_session()
    print(f"📝 Session ID: {session_id}")
    print()
    print(f"🤖 Ассистент:\n{greeting}")
    print()
    
    while True:
        try:
            user_input = input("👤 Вы: ").strip()
            
            if not user_input:
                continue
            
            if user_input.lower() == "exit":
                print("\n👋 До свидания!")
                break
            
            if user_input.lower() == "new":
                greeting, session_id = start_new_session()
                print(f"\n📝 Новая сессия: {session_id}")
                print(f"\n🤖 Ассистент:\n{greeting}\n")
                continue
            
            if user_input.lower() == "status":
                status = get_session_status(session_id)
                print(f"\n📊 Статус сессии:\n{json.dumps(status, ensure_ascii=False, indent=2)}\n")
                continue
            
            # Обрабатываем сообщение
            response, _, state = handle_request(user_input, session_id)
            
            print(f"\n🤖 Ассистент:\n{response}\n")
            
            # Если готовы к анализу — запускаем
            if state.get("is_ready_to_execute") and not state.get("execution_result"):
                print("⏳ Запускаю анализ... Это может занять несколько минут.\n")
                session = session_manager.get_session(session_id)
                if session:
                    result = execute_marketing_analysis(session)
                    print(f"🤖 Результат анализа:\n{result}\n")
            
        except KeyboardInterrupt:
            print("\n\n👋 До свидания!")
            break
        except Exception as e:
            print(f"\n❌ Ошибка: {e}\n")


# ==================== API INTERFACE (для FastAPI/Flask) ====================

def api_handle_message(request_data: Dict[str, Any]) -> Dict[str, Any]:
    """
    API endpoint для обработки сообщений.
    Формат для интеграции с FastAPI/Flask.
    
    Args:
        request_data: {"message": str, "session_id": str (optional)}
    
    Returns:
        {"response": str, "session_id": str, "state": dict}
    """
    message = request_data.get("message", "")
    session_id = request_data.get("session_id")
    
    if not message:
        # Если нет сообщения — создаем новую сессию
        greeting, new_session_id = start_new_session()
        return {
            "response": greeting,
            "session_id": new_session_id,
            "state": get_session_status(new_session_id)
        }
    
    response, sid, state = handle_request(message, session_id)
    
    # Автозапуск анализа если готово
    if state.get("is_ready_to_execute") and not state.get("execution_result"):
        session = session_manager.get_session(sid)
        if session:
            analysis_result = execute_marketing_analysis(session)
            return {
                "response": response + "\n\n---\n\n" + analysis_result,
                "session_id": sid,
                "state": session.to_dict()
            }
    
    return {
        "response": response,
        "session_id": sid,
        "state": state
    }


# ==================== ENTRY POINT ====================

if __name__ == "__main__":
    run_cli()

