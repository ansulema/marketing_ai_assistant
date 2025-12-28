import os
import re
import sys
import time
import asyncio
import json
from io import StringIO
from typing import List, Optional, Callable, Dict, Any
from dataclasses import dataclass

import aiohttp
import requests
import numpy as np
from dotenv import load_dotenv
import urllib3
from tqdm.asyncio import tqdm_asyncio

load_dotenv()
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

from tavily import TavilyClient


# ==================== TOOLS ====================

def python_repl(code: str) -> str:
    """
    Выполняет Python код и возвращает результат.
    
    Args:
        code: Python код для выполнения
    
    Returns:
        Результат выполнения или сообщение об ошибке
    """
    old_stdout = sys.stdout
    redirected_output = StringIO()
    sys.stdout = redirected_output
    
    try:
        # Создаем локальное окружение для выполнения
        local_env = {"__builtins__": __builtins__}
        exec(code, local_env, local_env)
        output = redirected_output.getvalue()
        return output if output else "Код выполнен успешно (нет вывода)"
    except Exception as e:
        return f"Ошибка выполнения: {type(e).__name__}: {str(e)}"
    finally:
        sys.stdout = old_stdout


# Описание PythonREPL tool для LLM
PYTHON_REPL_TOOL = {
    "type": "function",
    "function": {
        "name": "python_repl",
        "description": "Выполняет Python код для математических расчетов. Используй для вычислений CPC, ROI, охвата, конверсий и других метрик. Все расчеты должны выводиться через print().",
        "parameters": {
            "type": "object",
            "properties": {
                "code": {
                    "type": "string",
                    "description": "Python код для выполнения. Используй print() для вывода результатов."
                }
            },
            "required": ["code"]
        }
    }
}

def web_search(query: str, max_results: int = 5) -> List[dict]:
    """
    Поиск информации в интернете через Tavily API.
    
    Args:
        query: Поисковый запрос
        max_results: Максимальное количество результатов (по умолчанию 5)
    
    Returns:
        Список результатов поиска с ключами: url, title, content
    """
    client = TavilyClient(os.environ.get("TAVILY_TOKEN"))
    response = client.search(query=query, max_results=max_results)
    
    results = []
    for r in response.get("results", []):
        results.append({
            "url": r.get("url"),
            "title": r.get("title"),
            "content": r.get("content")
        })
    return results


# Описание tool для LLM
WEB_SEARCH_TOOL = {
    "type": "function",
    "function": {
        "name": "web_search",
        "description": "Поиск актуальной информации в интернете. Используй для вопросов о текущих событиях, новостях, фактах, которые могут меняться со временем.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Поисковый запрос на русском или английском языке"
                },
                "max_results": {
                    "type": "integer",
                    "description": "Количество результатов (по умолчанию 5)",
                    "default": 5
                }
            },
            "required": ["query"]
        }
    }
}


# ==================== LLM ====================

def get_llm_response(
    prompt: str = None,
    messages: List[Dict[str, str]] = None,
    system_prompt: str = "Ты аналитик данных.",
    tools: Optional[List[dict]] = None,
    tool_choice: str = "auto",
    temperature: float = 0.1,
    max_tokens: int = 4096
) -> Optional[dict]:
    """
    Синхронный запрос к LLM с поддержкой tools и chat_history.
    
    Args:
        prompt: Текст запроса (если не передан messages)
        messages: История сообщений в формате OpenAI (альтернатива prompt)
        system_prompt: Системный промпт
        tools: Список инструментов в формате OpenAI
        tool_choice: "auto", "none", или {"type": "function", "function": {"name": "..."}}
        temperature: Температура генерации (0.0 - 1.0)
        max_tokens: Максимальное количество токенов в ответе
    
    Returns:
        dict с ключами:
            - content: текстовый ответ (если есть)
            - tool_calls: список вызовов инструментов (если есть)
    """
    url = "https://api.eliza.yandex.net/internal/deepseek-v3-1-terminus/v1/chat/completions"
    
    # Формируем messages
    if messages:
        all_messages = [{"role": "system", "content": system_prompt}] + messages
    else:
        all_messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt}
        ]
    
    payload = {
        "model": "deepseek-v3",
        "messages": all_messages,
        "max_tokens": max_tokens,
        "temperature": temperature
    }
    
    # Добавляем tools если они переданы
    if tools:
        payload["tools"] = tools
        payload["tool_choice"] = tool_choice
    
    headers = {
        "Authorization": f"Bearer {os.environ.get('SOY_TOKEN')}",
        "Content-Type": "application/json"
    }

    try:
        response = requests.post(url, json=payload, headers=headers, verify=False, timeout=1200)
        response.raise_for_status()
        message = response.json()['response']['choices'][0]['message']
        return {
            "content": message.get('content'),
            "tool_calls": message.get('tool_calls')
        }
    except Exception as e:
        print(f"Error: {e}")
        return None


def execute_tool_call(tool_call: dict) -> str:
    """
    Выполняет вызов инструмента и возвращает результат.
    
    Args:
        tool_call: Объект tool_call из ответа LLM
    
    Returns:
        Результат выполнения инструмента
    """
    func_name = tool_call["function"]["name"]
    args = json.loads(tool_call["function"]["arguments"])
    
    # Маппинг имен функций на реальные функции
    tool_functions = {
        "web_search": web_search,
        "python_repl": python_repl
    }
    
    if func_name in tool_functions:
        try:
            result = tool_functions[func_name](**args)
            if isinstance(result, list):
                return json.dumps(result, ensure_ascii=False, indent=2)
            return str(result)
        except Exception as e:
            return f"Ошибка выполнения {func_name}: {str(e)}"
    else:
        return f"Неизвестный инструмент: {func_name}"


# Список всех доступных инструментов
ALL_TOOLS = [WEB_SEARCH_TOOL, PYTHON_REPL_TOOL]