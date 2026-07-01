# Экзамен: RAG‑агент с ChromaDB и веб‑поиском

## Описание задания

В рамках экзамена вам предстоит построить **RAG‑агента** (Retrieval‑Augmented Generation) на Python, который умеет:

1. Искать ответы в локальной базе знаний, хранящейся в **ChromaDB**.
2. При необходимости обращаться к интернету через сервис **Tavily** и возвращать актуальные данные.
3. Самостоятельно выбирать источник (локальный или веб) на основе содержания запроса.
4. В ответе явно указывать, откуда пришёл материал (`chromadb` / `tavily`).

Это практическое задание является экзаменационной версией более общего проекта «Агент с RAG‑памятью», но использует **ChromaDB** вместо Qdrant и Tavily вместо любого другого веб‑поиска.

---

## Стек технологий

| Технология | Назначение |
|------------|------------|
| Python 3.10+ | Язык программирования |
| **ChromaDB** | Векторное хранилище для локальных документов |
| **Ollama** (LLM + эмбеддинги) | `llama3` – генеративная модель, `nomic-embed-text` – эмбеддер |
| **Tavily** | API веб‑поиска |
| **LangChain** | Инструменты, агенты и RAG‑потоки |
| python‑dotenv | Загрузка переменных окружения |

---

## Установка

```bash
# 1. Скачиваем модели Ollama
ollama pull llama3
ollama pull nomic-embed-text

# 2. Устанавливаем зависимости Python
pip install langchain langchain-chroma langchain-tavily \
             langchain-ollama tavily-python chromadb python-dotenv
```

Создайте файл `.env` в корне проекта и добавьте туда ключ Tavily:

```dotenv
TAVILY_API_KEY=YOUR_TAVILY_API_KEY_HERE
```

---

## Структура репозитория

| Файл | Описание |
|------|----------|
| `vectorstore.py` | Создание и загрузка векторного хранилища ChromaDB. |
| `tools.py` | Два инструмента агента: локальный поиск и веб‑поиск. |
| `agent.py` | Конфигурация агента с маршрутизацией по источнику. |
| `main.py` | CLI‑чат‑цикл, вывод ответа и источника. |
| `.env` | Переменные окружения (ключ Tavily). |
| `documents/` | Папка с тестовыми `.txt` / `.md` файлами для загрузки в ChromaDB. |

---

## Подробные инструкции по каждому модулю

### 1. vectorstore.py

```python
# vectorstore.py
import os
from pathlib import Path
from langchain_ollama import OllamaEmbeddings
from langchain_chromadb import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter
from typing import List

def create_vectorstore(persist_directory: str = "./chroma_db") -> Chroma:
    """Создаёт объект Chroma с Ollama‑эмбеддингами."""
    return Chroma(
        persist_directory=persist_directory,
        embedding_function=OllamaEmbeddings(model="nomic-embed-text")
    )

def load_documents(directory: str, vectorstore: Chroma) -> None:
    """
    Читает все .txt/.md файлы из `directory`, разбивает их на чанки
    и добавляет в коллекцию `vectorstore`.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        separators=["\n\n", "\n", " ", ""]
    )
    texts: List[str] = []

    for file_path in Path(directory).glob("**/*"):
        if file_path.suffix.lower() not in {".txt", ".md"}:
            continue
        content = file_path.read_text(encoding="utf-8")
        chunks = splitter.split_text(content)
        texts.extend(chunks)

    if texts:
        vectorstore.add_texts(texts)
```

### 2. tools.py

```python
# tools.py
import os
from langchain.tools import tool
from langchain_ollama import OllamaEmbeddings
from langchain_chromadb import Chroma
from tavily import TavilySearchResults

@tool("search_local_kb")
def search_local_kb(query: str, top_k: int = 3) -> str:
    """
    Семантический поиск в локальной базе знаний (ChromaDB).
    Возвращает строку с найденными фрагментами.
    """
    vectorstore = Chroma(
        persist_directory="./chroma_db",
        embedding_function=OllamaEmbeddings(model="nomic-embed-text")
    )
    retriever = vectorstore.as_retriever(search_kwargs={"k": top_k})
    docs = retriever.get_relevant_documents(query)
    return "\n\n".join([doc.page_content for doc in docs]) or "Ничего не найдено."

@tool("web_search")
def web_search(query: str) -> str:
    """
    Поиск через Tavily. Возвращает текстовый результат.
    """
    tavily = TavilySearchResults(api_key=os.getenv("TAVILY_API_KEY"))
    results = tavily.run({"query": query, "max_results": 3})
    return "\n\n".join([f"{r['title']}\n{r['url']}" for r in results]) or "Ничего не найдено."
```

### 3. agent.py

```python
# agent.py
from langchain_ollama import Ollama
from langchain.agents import create_openai_functions_agent, AgentExecutor
from langchain.tools import Tool
import re

def _choose_tool(query: str) -> str:
    """
    Простая эвристика выбора источника.
    Если запрос содержит слова «новости», «актуальные» → web_search,
    иначе – search_local_kb.
    """
    if re.search(r"\b(новость|актуальный|текущий|сегодня)\b", query, re.I):
        return "web_search"
    return "search_local_kb"

def create_agent(tools: list[Tool]) -> AgentExecutor:
    llm = Ollama(model="llama3")
    system_prompt = (
        "Вы – RAG‑агент. При запросе от пользователя определяйте, "
        "нужен ли локальный поиск (search_local_kb) или веб‑поиск (web_search). "
        "В ответе обязательно укажите источник: 'Источник: chromadb' или 'Источник: tavily'."
    )
    agent = create_openai_functions_agent(
        llm=llm,
        tools=tools,
        system_message=system_prompt
    )
    return AgentExecutor(agent=agent, tools=tools)
```

### 4. main.py

```python
# main.py
import os
from dotenv import load_dotenv
from vectorstore import create_vectorstore, load_documents
from tools import search_local_kb, web_search
from agent import create_agent

def main():
    load_dotenv()
    # 1. Создаём/загружаем векторное хранилище
    chroma = create_vectorstore("./chroma_db")
    if not os.listdir("./chroma_db"):
        print("Загрузка документов из папки documents/ …")
        load_documents("documents", chroma)
        print("Документы загружены.")
    else:
        print("База знаний уже существует.")

    # 2. Создаём инструменты
    tools = [
        search_local_kb,
        web_search
    ]

    # 3. Инициализируем агента
    agent = create_agent(tools)

    # 4. Чат‑цикл
    print("\n=== RAG‑агент с ChromaDB и Tavily ===")
    while True:
        query = input("Запрос: ").strip()
        if not query or query.lower() == "exit":
            print("До свидания!")
            break

        result = agent.invoke({"input": query})
        # В результате агента уже будет указан источник
        print("\nОтвет:")
        print(result["output"])
        print("-" * 40)

if __name__ == "__main__":
    main()
```

---

## Как запустить проект

1. **Клонируйте репозиторий** (или создайте новый каталог и скопируйте файлы).  
2. **Разместите тестовые документы** в папке `documents/` (`.txt` или `.md`).  
3. Создайте файл `.env` с ключом Tavily:  

   ```dotenv
   TAVILY_API_KEY=YOUR_TAVILY_API_KEY_HERE
   ```

4. **Установите зависимости** (см. раздел *Установка*).  
5. Запустите программу:

   ```bash
   python main.py
   ```

6. Введите запросы, например:

   ```
   Запрос: Какие последние новости про AI-агентов?
   Запрос: Что в наших конспектах про LangGraph?
   ```

7. Для выхода напишите `exit`.

---

## Проверка выполнения

| Компонент | Проверяется |
|-----------|-------------|
| **ChromaDB** | Создаётся объект `Chroma` с OllamaEmbeddings; данные сохраняются в `./chroma_db`. |
| **Инструменты** | Два инструмента (`search_local_kb`, `web_search`) реализованы через `@tool`. |
| **Загрузка документов** | Файлы из `documents/` читаются, чанки создаются и добавляются в коллекцию. |
| **Агент** | Использует системный промпт для выбора источника; выводит ответ с пометкой источника. |
| **CLI** | Работает цикл чата, корректно обрабатывает `exit`. |

Если все пункты выполнены – вы получаете зачёт.

---

## Полезные ссылки

- [ChromaDB](https://docs.langchain.com/oss/python/integrations/vectorstores/chroma)
- [Tavily API](https://docs.langchain.com/oss/python/integrations/providers/tavily)
- [LangChain Agents](https://docs.langchain.com/oss/python/langchain/agents)
- [RecursiveCharacterTextSplitter](https://docs.langchain.com/oss/python/integrations/splitters/recursive_text_splitter)

---

## FAQ

| Вопрос | Ответ |
|--------|-------|
| Как добавить новые документы? | Запустите `python main.py` – если база пустая, она автоматически загрузит все файлы из `documents/`. Для обновления можно удалить папку `./chroma_db` и перезапустить. |
| Можно ли использовать другую LLM? | Да. Замените `Ollama(model="llama3")` на нужную модель (например, `mistral`). Убедитесь, что эмбеддер совместим. |
| Что делать, если Tavily возвращает пустой результат? | Проверьте ключ в `.env`, убедитесь, что он активен и имеет доступ к API. |

---

**Удачной работы!**
