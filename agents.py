"""
Агентская система на чистом Python.
Реализует трех агентов для маркетингового анализа:
- Market Researcher (Исследователь)
- Creative Strategist (Креатор)
- Chief Analyst (Аналитик)
"""

import json
import re
from typing import Dict, List, Optional, Any, Callable
from dataclasses import dataclass, field
from abc import ABC, abstractmethod

from utils import get_llm_response, web_search, python_repl, execute_tool_call, WEB_SEARCH_TOOL, PYTHON_REPL_TOOL


# ==================== BASE AGENT ====================

@dataclass
class AgentResult:
    """Результат работы агента."""
    success: bool
    output: str
    tool_calls: List[Dict] = field(default_factory=list)
    tool_results: List[str] = field(default_factory=list)


class BaseAgent(ABC):
    """Базовый класс агента."""
    
    def __init__(
        self,
        name: str,
        role: str,
        goal: str,
        backstory: str,
        tools: List[Dict] = None,
        max_iterations: int = 5,
        temperature: float = 0.3,
        log_callback: Callable[[str], None] = None
    ):
        self.name = name
        self.role = role
        self.goal = goal
        self.backstory = backstory
        self.tools = tools or []
        self.max_iterations = max_iterations
        self.temperature = temperature
        self.log_callback = log_callback or print
        
        # Маппинг инструментов
        self.tool_functions = {
            "web_search": web_search,
            "python_repl": python_repl
        }
    
    def _log(self, message: str):
        """Логирует через callback."""
        self.log_callback(message)
    
    def _build_system_prompt(self) -> str:
        """Формирует системный промпт для агента."""
        tools_desc = ""
        if self.tools:
            tools_list = []
            for t in self.tools:
                func = t.get("function", {})
                tools_list.append(f"- {func.get('name')}: {func.get('description')}")
            tools_desc = "\n\nДОСТУПНЫЕ ИНСТРУМЕНТЫ:\n" + "\n".join(tools_list)
        
        return f"""Ты — {self.role}.

ТВОЯ ЦЕЛЬ: {self.goal}

О ТЕБЕ: {self.backstory}
{tools_desc}

ПРАВИЛА:
- Отвечай на русском языке
- Будь конкретен и структурирован
- Если используешь инструменты, дождись результата перед выводами
- Форматируй ответ в Markdown"""
    
    def _execute_tool(self, tool_call: Dict) -> str:
        """Выполняет вызов инструмента с подробным логированием."""
        func_name = tool_call.get("function", {}).get("name")
        args_str = tool_call.get("function", {}).get("arguments", "{}")
        
        try:
            args = json.loads(args_str)
        except json.JSONDecodeError:
            return f"Ошибка парсинга аргументов: {args_str}"
        
        # Логируем вызов инструмента
        if func_name == "web_search":
            query = args.get("query", "")
            self._log(f"      🔍 Поиск: \"{query}\"")
        elif func_name == "python_repl":
            code = args.get("code", "")
            self._log(f"      💻 Код:\n{self._indent_code(code)}")
        
        if func_name in self.tool_functions:
            try:
                result = self.tool_functions[func_name](**args)
                
                # Логируем результат
                if func_name == "web_search":
                    if isinstance(result, list) and result:
                        self._log(f"      ✅ Найдено {len(result)} результатов:")
                        for i, r in enumerate(result[:3], 1):
                            title = r.get('title', '')[:60]
                            self._log(f"         {i}. {title}...")
                    else:
                        self._log(f"      ⚠️ Ничего не найдено")
                elif func_name == "python_repl":
                    result_preview = str(result)[:200]
                    self._log(f"      📊 Результат:\n{self._indent_code(result_preview)}")
                
                if isinstance(result, list):
                    return json.dumps(result, ensure_ascii=False, indent=2)
                return str(result)
            except Exception as e:
                self._log(f"      ❌ Ошибка: {e}")
                return f"Ошибка выполнения {func_name}: {str(e)}"
        
        return f"Неизвестный инструмент: {func_name}"
    
    def _indent_code(self, code: str, indent: str = "         ") -> str:
        """Добавляет отступы к многострочному коду."""
        lines = code.strip().split('\n')
        return '\n'.join(indent + line for line in lines[:10])  # Макс 10 строк
    
    def run(self, task: str, context: str = "") -> AgentResult:
        """
        Запускает агента для выполнения задачи.
        
        Args:
            task: Описание задачи
            context: Контекст от предыдущих агентов
        
        Returns:
            AgentResult с результатом работы
        """
        self._log(f"\n{'='*60}")
        self._log(f"🤖 Агент: {self.name}")
        self._log(f"📋 Задача: {task[:100]}...")
        self._log(f"{'='*60}\n")
        
        messages = []
        all_tool_calls = []
        all_tool_results = []
        last_content = ""
        
        # Формируем начальный промпт
        full_prompt = f"ЗАДАЧА:\n{task}"
        if context:
            full_prompt = f"КОНТЕКСТ ОТ ПРЕДЫДУЩИХ АГЕНТОВ:\n{context}\n\n{full_prompt}"
        
        messages.append({"role": "user", "content": full_prompt})
        
        # Итеративное выполнение с инструментами
        for iteration in range(self.max_iterations):
            self._log(f"  ⏳ Итерация {iteration + 1}/{self.max_iterations}")
            
            # Запрос к LLM
            result = get_llm_response(
                messages=messages,
                system_prompt=self._build_system_prompt(),
                tools=self.tools if self.tools else None,
                temperature=self.temperature
            )
            
            if not result:
                return AgentResult(
                    success=False,
                    output="Ошибка: не удалось получить ответ от LLM"
                )
            
            content = result.get("content", "")
            tool_calls = result.get("tool_calls", [])
            
            # Сохраняем последний контент
            if content:
                last_content = content
            
            # Если есть tool_calls - выполняем их
            if tool_calls:
                self._log(f"  🔧 Вызов инструментов: {len(tool_calls)}")
                
                # Добавляем ответ ассистента с tool_calls
                messages.append({
                    "role": "assistant",
                    "content": content,
                    "tool_calls": tool_calls
                })
                
                # Выполняем каждый инструмент
                for tc in tool_calls:
                    func_name = tc.get("function", {}).get("name", "unknown")
                    self._log(f"    → {func_name}")
                    
                    tool_result = self._execute_tool(tc)
                    all_tool_calls.append(tc)
                    all_tool_results.append(tool_result)
                    
                    # Добавляем результат инструмента
                    messages.append({
                        "role": "tool",
                        "tool_call_id": tc.get("id", ""),
                        "content": tool_result[:3000]  # Ограничиваем размер
                    })
                
                # Продолжаем цикл для получения финального ответа
                continue
            
            # Если нет tool_calls - это финальный ответ
            if content:
                self._log(f"  ✅ Получен финальный ответ")
                return AgentResult(
                    success=True,
                    output=content,
                    tool_calls=all_tool_calls,
                    tool_results=all_tool_results
                )
        
        # Если достигли лимита итераций - собираем результаты из tool_results
        self._log(f"  ⚠️ Достигнут лимит итераций, формируем отчет из собранных данных")
        
        # Формируем финальный ответ из собранных данных
        if all_tool_results:
            # Собираем все результаты поиска в один текст
            combined_results = []
            for i, tr in enumerate(all_tool_results[:5], 1):
                # Ограничиваем каждый результат
                result_text = tr[:1500] if len(tr) > 1500 else tr
                combined_results.append(f"### Результат поиска {i}:\n{result_text}")
            
            combined_text = "\n\n".join(combined_results)
            
            # Просим LLM сформировать отчет на основе собранных данных
            summary_prompt = f"""ЗАДАЧА: На основе собранных данных сформируй структурированный отчет об исследовании рынка.

СОБРАННЫЕ ДАННЫЕ ИЗ ПОИСКА:
{combined_text}

ТРЕБОВАНИЯ К ОТЧЕТУ:
1. Выдели ключевые метрики (CPC, CTR, CR) если они найдены
2. Перечисли конкурентов если они найдены  
3. Отметь тренды если они найдены
4. Если данных не хватает - используй консервативные оценки и укажи это

Ответ в формате Markdown."""
            
            summary_result = get_llm_response(
                prompt=summary_prompt,
                system_prompt=self._build_system_prompt(),
                temperature=0.3
            )
            
            if summary_result and summary_result.get("content"):
                last_content = summary_result["content"]
                self._log(f"  ✅ Отчет сформирован из собранных данных")
        
        return AgentResult(
            success=True,
            output=last_content if last_content else "Не удалось сформировать отчет",
            tool_calls=all_tool_calls,
            tool_results=all_tool_results
        )


# ==================== СПЕЦИАЛИЗИРОВАННЫЕ АГЕНТЫ ====================

class MarketResearcher(BaseAgent):
    """Агент для исследования рынка."""
    
    def __init__(self):
        super().__init__(
            name="Market Researcher",
            role="Маркетинговый аналитик-исследователь",
            goal="Найти актуальные данные о рынке, конкурентах и бенчмарках (CPC, CTR, CR)",
            backstory="""Ты — опытный маркетинговый аналитик с 10-летним стажем.
            Специализируешься на исследовании рынков и конкурентном анализе.
            Всегда ищешь актуальные данные и подкрепляешь выводы цифрами.
            Если поиск не дал результатов — честно об этом сообщаешь и используешь общие знания.""",
            tools=[WEB_SEARCH_TOOL],
            max_iterations=5,
            temperature=0.3
        )


class CreativeStrategist(BaseAgent):
    """Агент для разработки креативных идей."""
    
    def __init__(self):
        super().__init__(
            name="Creative Strategist",
            role="Креативный директор рекламного агентства",
            goal="Разработать 5 эффективных маркетинговых инициатив",
            backstory="""Ты — креативный директор с опытом работы в топовых рекламных агентствах.
            Умеешь превращать данные в яркие идеи и эффективные кампании.
            Знаешь все современные каналы: таргет, контент, influencer-маркетинг, PR, SEO.
            Всегда адаптируешь идеи под бюджет и цели клиента.""",
            tools=[],  # Креатор работает без инструментов
            max_iterations=3,
            temperature=0.5
        )


class ChiefAnalyst(BaseAgent):
    """Агент для расчета прогнозов и ROI."""
    
    def __init__(self):
        super().__init__(
            name="Chief Analyst",
            role="Ведущий аналитик данных",
            goal="Рассчитать прогнозы и ROI для каждой маркетинговой инициативы через Python код",
            backstory="""Ты — ведущий аналитик данных с математическим образованием.
            НИКОГДА не называешь цифры без расчетов — только результаты выполнения кода.
            Для каждой метрики пишешь и выполняешь Python скрипт.
            Считаешь: охват, клики, лиды, ROI, Score эффективности.
            Если данных нет — используешь консервативные оценки и указываешь это.
            
            ФОРМАТИРОВАНИЕ ОТЧЁТА:
            - После каждого заголовка ### ставь пустую строку
            - После каждой строки **Суть:**, **Прогноз:**, **Почему:** ставь пустую строку
            - Между инициативами ставь разделитель ---
            - Используй Markdown с правильными отступами""",
            tools=[PYTHON_REPL_TOOL],
            max_iterations=7,  # Больше итераций для исправления кода
            temperature=0.1
        )


# ==================== ОРКЕСТРАТОР ====================

class MarketingCrew:
    """Оркестратор команды маркетинговых агентов."""
    
    def __init__(self, log_callback: Callable[[str], None] = None):
        self.log_callback = log_callback or print
        self.researcher = MarketResearcher()
        self.researcher.log_callback = self.log_callback
        self.strategist = CreativeStrategist()
        self.strategist.log_callback = self.log_callback
        self.analyst = ChiefAnalyst()
        self.analyst.log_callback = self.log_callback
    
    def _log(self, message: str):
        """Логирует сообщение через callback."""
        self.log_callback(message)
    
    def run(self, client_brief: Dict[str, str]) -> str:
        """
        Запускает полный анализ с тремя агентами.
        
        Args:
            client_brief: Словарь с данными клиента
                - product_name: Что продвигаем
                - target_audience: Целевая аудитория
                - budget: Бюджет
                - goal: Цель
        
        Returns:
            Финальный Markdown отчет
        """
        self._log("\n" + "=" * 70)
        self._log("🚀 ЗАПУСК МАРКЕТИНГОВОГО АНАЛИЗА")
        self._log("=" * 70)
        
        brief_text = f"""
Продукт: {client_brief['product_name']}
Целевая аудитория: {client_brief['target_audience']}
Бюджет: {client_brief['budget']}
Цель: {client_brief['goal']}
"""
        self._log(f"\n📋 Данные клиента:{brief_text}")
        
        # ===== ШАГ 1: Исследование рынка =====
        research_task = f"""Проведи исследование рынка для клиента.

ВВОДНЫЕ ДАННЫЕ:
{brief_text}

ЗАДАЧИ:
1. Найди средние показатели по рынку для этой ниши:
   - CPC (цена клика) для разных каналов
   - CTR (кликабельность)
   - CR (конверсия сайта в заявку/покупку)
   
2. Найди 3-5 прямых конкурентов и опиши их офферы

3. Найди актуальные маркетинговые тренды (2024-2025)

ВАЖНО: Если поиск не дал результатов, используй общие знания, но пометь это.
Все цифры должны быть с источниками или пометкой об их природе.

ФОРМАТ ОТВЕТА (Markdown):
## Бенчмарки рынка
- CPC: X руб. (источник)
- CTR: X%
- CR: X%

## Анализ конкурентов
...

## Тренды 2024-2025
..."""

        research_result = self.researcher.run(research_task)
        
        if not research_result.success:
            return f"❌ Ошибка на этапе исследования: {research_result.output}"
        
        research_output = research_result.output
        self._log(f"\n📊 Исследование завершено ({len(research_output)} символов)")
        
        # ===== ШАГ 2: Креативные идеи =====
        creative_task = f"""На основе исследования рынка разработай 5 маркетинговых инициатив.

ДАННЫЕ КЛИЕНТА:
{brief_text}

ДЛЯ КАЖДОЙ ИНИЦИАТИВЫ УКАЖИ:
1. Название и тип (Paid Ads, Content Marketing, Influencer, PR, Email, SEO)
2. Суть идеи (2-3 предложения)
3. Механика реализации (конкретные шаги)
4. Доля бюджета (в процентах от общего)
5. Ожидаемый эффект

ТРЕБОВАНИЯ:
- Идеи должны соответствовать бюджету {client_brief['budget']}
- Идеи должны работать на цель: {client_brief['goal']}
- Разнообразие каналов (не все про таргет)

ФОРМАТ ОТВЕТА (Markdown):
### Инициатива 1: [Название]
**Тип:** [Тип канала]
**Суть:** [Описание]
**Механика:** [Шаги]
**Бюджет:** [X%]
**Эффект:** [Ожидание]

### Инициатива 2: ...
..."""

        creative_result = self.strategist.run(creative_task, context=research_output)
        
        if not creative_result.success:
            return f"❌ Ошибка на этапе креатива: {creative_result.output}"
        
        creative_output = creative_result.output
        self._log(f"\n💡 Креативные идеи готовы ({len(creative_output)} символов)")
        
        # ===== ШАГ 3: Расчеты и прогнозы =====
        analysis_task = f"""Рассчитай прогнозы для каждой маркетинговой инициативы.

БЮДЖЕТ КЛИЕНТА: {client_brief['budget']}

ИНИЦИАТИВЫ ДЛЯ АНАЛИЗА:
{creative_output}

БЕНЧМАРКИ ИЗ ИССЛЕДОВАНИЯ:
{research_output}

ЗАДАЧА:
Для КАЖДОЙ из 5 инициатив напиши и выполни Python код через python_repl:

1. Извлеки бюджет на инициативу (процент от общего)
2. Рассчитай прогноз кликов: Бюджет / CPC
3. Рассчитай прогноз лидов: Клики * CR
4. Рассчитай Score: (прогноз_лидов * 0.6 + доступность * 0.4) * 10
5. Выведи результаты через print()

Если CPC или CR не найдены — используй консервативные оценки:
- CPC: 50 руб.
- CR: 2%

В ФИНАЛЕ сформируй отсортированный по Score отчет в Markdown.

ФОРМАТ ИТОГОВОГО ОТВЕТА (СТРОГО СОБЛЮДАЙ ПУСТЫЕ СТРОКИ!):

# Маркетинговая стратегия для [Продукт]

## Анализ рынка (резюме)

- CPC: X руб.
- CR: X%

---

## План действий (по убыванию Score)

### 1. [Название] (Score: XX/100)

**Суть:** [описание на 1-2 предложения]

**Прогноз:** При бюджете X руб. и CPC Y руб. → Z кликов → W заявок

**Почему эффективно:** [обоснование]

---

### 2. [Название] (Score: XX/100)

**Суть:** ...

**Прогноз:** ...

**Почему эффективно:** ...

---

(и так для всех 5 инициатив)

## Итого

- **Общий бюджет:** X руб.
- **Прогноз заявок:** Y
- **Рекомендации:** ...

ВАЖНО: После каждого **Суть:**, **Прогноз:**, **Почему эффективно:** ставь ПУСТУЮ СТРОКУ!"""

        analysis_result = self.analyst.run(analysis_task)
        
        if not analysis_result.success:
            return f"❌ Ошибка на этапе анализа: {analysis_result.output}"
        
        analysis_output = analysis_result.output
        self._log(f"\n📈 Расчеты завершены ({len(analysis_output)} символов)")
        
        # ===== ФОРМИРОВАНИЕ ИТОГОВОГО ОТЧЕТА =====
        # Просто возвращаем результат аналитика - он уже содержит всё нужное
        final_report = f"""# Маркетинговая стратегия для {client_brief['product_name']}

## Исходные данные
- **Продукт:** {client_brief['product_name']}
- **Целевая аудитория:** {client_brief['target_audience']}
- **Бюджет:** {client_brief['budget']}
- **Цель:** {client_brief['goal']}

---

{analysis_output}
"""
        
        self._log("\n" + "=" * 70)
        self._log("✅ АНАЛИЗ ЗАВЕРШЕН")
        self._log("=" * 70)
        
        return final_report


# ==================== БЫСТРЫЙ ЗАПУСК ====================

def run_marketing_analysis(client_brief: Dict[str, str]) -> str:
    """
    Быстрый запуск маркетингового анализа.
    
    Args:
        client_brief: Словарь с данными клиента
    
    Returns:
        Финальный Markdown отчет
    """
    crew = MarketingCrew()
    return crew.run(client_brief)


# ==================== ТЕСТ ====================

if __name__ == "__main__":
    # Тестовый запуск
    test_brief = {
        "product_name": "Онлайн-курсы Python",
        "target_audience": "Начинающие разработчики 20-30 лет",
        "budget": "100000 рублей",
        "goal": "50 заявок на курс"
    }
    
    result = run_marketing_analysis(test_brief)
    print("\n" + "=" * 70)
    print("ФИНАЛЬНЫЙ ОТЧЕТ:")
    print("=" * 70)
    print(result)

