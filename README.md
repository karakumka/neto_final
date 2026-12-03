# BRAND HEALTH MONITOR

Приложение для анализа здоровья бренда на основе новостных публикаций в медиа. Сервис загружает новости по выбранной компании, классифицирует тональность публикаций и формирует итоговый аналитический отчет с использованием локально запущенной LLM.

Демонстрация (скринкаст): [Google Drive](https://drive.google.com/file/d/1qBaRY8FBwuzK21VlCnh97g8vRmqZctBv/view?usp=drive_link)

## 1. Структура проекта

```
neto_final/
├── app.py                  # запуск Streamlit-приложения
├── main.py                 # скрипт для локального тестового запуска пайплайна
├── README.md               # описание проекта и инструкция по запуску
├── requirements.txt        # зависимости Python
├── .env.example            # пример файла с переменными окружения
├── .gitignore              # файлы и папки, исключенные из git
│
├── src/
│   ├── api_client.py       # получение новостей через API-запрос к порталу Massive
│   ├── preprocessing.py    # фильтрация и подготовка новостей
│   ├── inference.py        # загрузка модели и токенизатора, классификация тональности
│   ├── aggregation.py      # агрегация результатов и подготовка данных для LLM
│   ├── llm_client.py       # обращение к локальной LLM через Ollama
│   ├── request_parser.py   # парсинг пользовательского запроса в структурированные параметры
│   ├── report.py           # генерация финального аналитического отчета по промпту
│   └── pipeline.py         # полный end-to-end пайплайн анализа
│
├── models/
│   └── deberta_absa_ft/    # дообученная модель DeBERTa-ABSA (в репозитории не представлена из-за большого размера)
│
├── notebooks/
│   ├── project_dataset_massive.ipynb      # EDA, эксперименты с векторизаторами, эмбеддингами и классификаторами
│   └── deberta_absa_ft.ipynb              # обучение финальной модели DeBERTa-ABSA на лучших параметрах
│
└── data/
    ├── massive_train.csv         # обучающая выборка
    ├── massive_val.csv           # валидационная выборка
    ├── massive_test.csv          # тестовая выборка
    └── dataset_massive.csv       # датасет, сформированный через API-запрос к порталу Massive
```

```mermaid
sequenceDiagram
    actor User as Пользователь
    participant App as Streamlit
    participant Pipeline as pipeline.py
    participant Parser as request_parser.py
    participant LLM as Ollama<br/>Qwen3-14B
    participant API as Massive API
    participant ML as ML pipeline<br/>preprocessing + inference + aggregation
    participant Report as report.py

    User->>App: Вводит запрос
    App->>Pipeline: Запускает пайплайн

    Pipeline->>Parser: Передает запрос
    Parser->>LLM: Извлекает компанию и период
    LLM-->>Parser: Возвращает структурированные параметры
    Parser-->>Pipeline: Возвращает ticker,<br/>company_name, period_days

    Pipeline->>API: Запрашивает новости
    API-->>Pipeline: Возвращает публикации

    Pipeline->>ML: Предобработка, классификация, агрегация
    ML-->>Pipeline: Возвращает sentiment summary и статьи для отчета

    Pipeline->>Report: Передает агрегированные результаты и статьи
    Report->>LLM: Отправляет агрегированные результаты и промпт
    LLM-->>Report: Генерирует текст аналитического отчета
    Report-->>Pipeline: Возвращает текст отчета

    Pipeline-->>App: Возвращает результаты анализа
    App-->>User: Показывает отчет,<br/>графики и таблицу статей
```

## 2. Особенности реализации
### 2.1. Классификация тональности с DeBERTa-ABSA

Для определения тональности используется модель `yangheng/deberta-v3-base-absa-v1.1`, дополнительно обученная на подготовленном корпусе новостей Massive.

Модель получает пару "текст новости — название компании" и определяет тональность относительно указанной компании. Текст формируется из заголовка и описания публикации.

**Веса дообученной модели не включены в репозиторий из-за большого размера файла.** Скачать: [Google Drive](https://drive.google.com/drive/folders/1hRPt8ZdTV2WaPzXBMg0RKkrxxwaxpUvv?usp=sharing). Для запуска приложения необходимо разместить сохраненную модель и ее токенизатор
в каталоге `models/deberta_absa_ft/`.

### 2.2. Использование Ollama для локальной LLM

В проекте используется локально установленная LLM, запущенная через Ollama.

LLM выполняет две функции:

- парсинг пользовательского запроса на естественном языке;
- генерация итогового аналитического отчета.

Чтобы установить Ollama, воспользуйтесь инструкцией на официальном сайте: https://ollama.com/download

В проекте используется модель `Qwen/Qwen3-14B`. Для ее загрузки выполните следующую команду в терминале:

```
ollama pull qwen3:14b
```

Для запуска модели:

```
ollama run qwen3:14b
```

По умолчанию Ollama использует стандартный порт 11434.

## 3. Локальный запуск проекта

### 3.1. Клонирование репозитория

```
git clone https://github.com/karakumka/neto_final.git <имя_папки_проекта>
cd <имя_папки_проекта>
```

### 3.2. Установка зависимостей

Рекомендуется использовать виртуальное окружение.

`python -m venv brand-health` - общая строка для создания виртуального окружения

`brand-health\Scripts\activate` - активация окружения для Windows

`source brand-health/bin/activate` - активация окружения для Linux/macOS

`pip install -r requirements.txt` - установка зависимостей

### 3.3. Переменные окружения

Создайте файл `.env` в корне проекта и укажите:

`MASSIVE_API_KEY=<ваш_ключ_от_Massive>`

Ключ доступен в личном кабинете после регистрации на портале [Massive](https://massive.com/).

### 3.4. Подготовка DeBERTa-ABSA и Ollama

Убедитесь, что в каталоге `models/deberta_absa_ft/` размещены веса дообученной модели и файлы токенизатора. Подробнее см. раздел 2.1.

Также убедитесь, что на вашем устройстве установлена Ollama и загружена необходимая LLM. Подробнее об установке Ollama и загрузке модели см. раздел 2.2.

### 3.5. Запуск Streamlit-приложения:

```
streamlit run app.py
```

После запуска приложение будет доступно в браузере по локальному адресу, который отобразится в терминале, например: `http://localhost:8501`