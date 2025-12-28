"""
Модуль управления состоянием сессии.
Хранит контекст для каждого пользователя/сессии.
"""

import uuid
from typing import Dict, List, Optional, Any
from dataclasses import dataclass, field
from datetime import datetime


@dataclass
class SessionState:
    """Состояние сессии пользователя."""
    
    session_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    created_at: datetime = field(default_factory=datetime.now)
    
    # История чата
    chat_history: List[Dict[str, str]] = field(default_factory=list)
    
    # Обязательные слоты для заполнения
    required_slots: Dict[str, Optional[str]] = field(default_factory=lambda: {
        "product_name": None,      # Что продвигаем
        "target_audience": None,   # Кто покупает
        "budget": None,            # Деньги (с валютой)
        "goal": None               # Цель (KPI)
    })
    
    # Флаг готовности к исполнению
    is_ready_to_execute: bool = False
    
    # Результат выполнения CrewAI (если есть)
    execution_result: Optional[str] = None
    
    def add_user_message(self, content: str) -> None:
        """Добавить сообщение пользователя в историю."""
        self.chat_history.append({
            "role": "user",
            "content": content
        })
    
    def add_assistant_message(self, content: str) -> None:
        """Добавить сообщение ассистента в историю."""
        self.chat_history.append({
            "role": "assistant",
            "content": content
        })
    
    def update_slot(self, slot_name: str, value: str) -> None:
        """Обновить значение слота."""
        if slot_name in self.required_slots:
            self.required_slots[slot_name] = value
    
    def get_empty_slots(self) -> List[str]:
        """Получить список незаполненных слотов."""
        return [k for k, v in self.required_slots.items() if v is None]
    
    def all_slots_filled(self) -> bool:
        """Проверить, все ли слоты заполнены."""
        return all(v is not None for v in self.required_slots.values())
    
    def get_slots_summary(self) -> str:
        """Получить читаемое описание заполненных слотов."""
        slot_names = {
            "product_name": "Продукт",
            "target_audience": "Целевая аудитория",
            "budget": "Бюджет",
            "goal": "Цель"
        }
        
        lines = []
        for key, value in self.required_slots.items():
            status = value if value else "❓ Не указано"
            lines.append(f"• {slot_names[key]}: {status}")
        return "\n".join(lines)
    
    def to_dict(self) -> Dict[str, Any]:
        """Преобразовать в словарь для сериализации."""
        return {
            "session_id": self.session_id,
            "created_at": self.created_at.isoformat(),
            "chat_history": self.chat_history,
            "required_slots": self.required_slots,
            "is_ready_to_execute": self.is_ready_to_execute,
            "execution_result": self.execution_result
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "SessionState":
        """Создать из словаря."""
        session = cls()
        session.session_id = data.get("session_id", session.session_id)
        session.created_at = datetime.fromisoformat(data["created_at"]) if "created_at" in data else session.created_at
        session.chat_history = data.get("chat_history", [])
        session.required_slots = data.get("required_slots", session.required_slots)
        session.is_ready_to_execute = data.get("is_ready_to_execute", False)
        session.execution_result = data.get("execution_result")
        return session


class SessionManager:
    """Менеджер сессий для хранения контекста нескольких пользователей."""
    
    def __init__(self):
        self._sessions: Dict[str, SessionState] = {}
    
    def create_session(self) -> SessionState:
        """Создать новую сессию."""
        session = SessionState()
        self._sessions[session.session_id] = session
        return session
    
    def get_session(self, session_id: str) -> Optional[SessionState]:
        """Получить сессию по ID."""
        return self._sessions.get(session_id)
    
    def get_or_create_session(self, session_id: Optional[str] = None) -> SessionState:
        """Получить существующую сессию или создать новую."""
        if session_id and session_id in self._sessions:
            return self._sessions[session_id]
        return self.create_session()
    
    def delete_session(self, session_id: str) -> bool:
        """Удалить сессию."""
        if session_id in self._sessions:
            del self._sessions[session_id]
            return True
        return False
    
    def list_sessions(self) -> List[str]:
        """Получить список всех ID сессий."""
        return list(self._sessions.keys())


# Глобальный менеджер сессий
session_manager = SessionManager()

