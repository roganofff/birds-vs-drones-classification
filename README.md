# Bird vs Drone Classification



## Требования и установка

### 1. Установка зависимостей

Убедитесь, что у Вас установлен Python 3.10+ и виртуальное окружение активировано:

```bash
python3 -m venv .venv
source .venv/bin/activate
# или .venv\Scripts\activate на Windows

pip3 install numpy pandas matplotlib seaborn scikit-learn tensorflow
```

### 2. CUDA и GPU (опционально, для ускорения)

Если хотите использовать видеокарту NVIDIA:

```bash
nvidia-smi

pip uninstall tensorflow -y
pip3 install tensorflow[and-cuda]
```

---

## Структура проекта

```
bird-vs-drone-classification/
├── bird-vs-drone-classification.ipynb  # Основной ноутбук
├── BirdVsDrone/
│   ├── Birds/                          # Папка с изображениями птиц
│   └── Drones/                         # Папка с изображениями дронов
└── README.md                           # Этот файл
```

---

## Запуск проекта

### В Jupyter Notebook

1. Активируйте виртуальное окружение:
   ```bash
   source .venv/bin/activate
   ```

2. Запустите Jupyter:
   ```bash
   jupyter notebook
   ```

3. Откройте файл `bird-vs-drone-classification.ipynb`

4. Запустите ячейки по порядку (Shift + Enter):
   - Импорт библиотек и проверка версий
   - Загрузка и предварительная обработка данных
   - Создание модели (EfficientNetB0)
   - Обучение модели
   - Оценка результатов и построение графиков


---

## Описание моделей

### EfficientNetB0 (основная модель)

| Параметр | Значение |
|----------|----------|
| Входной размер | 224×224×3 (RGB) |
| Всего параметров | 4,050,852 |
| Обучаемых параметров | 1,281 (заморожены веса) |
| Вывод | 1 (sigmoid активация для бинарной классификации) |

**Аугментация данных:**
- RandomFlip (горизонтальное отражение)
- RandomRotation (поворот на ±20%)
- RandomZoom (зумирование ±20%)

---

## Оценка результатов

После обучения модель выводит:

1. **Графики обучения**:
   - Точность (accuracy) на тренировочном и валидационном наборах
   - Потери (loss)

2. **Метрики классификации**:
   - Precision, Recall, F1-score для каждого класса
   - Матрица ошибок (confusion matrix)

3. **Пример предсказаний**:
   - Визуализация изображений с предсказаниями модели

---

Transfer Learning с EfficientNetB0, TensorFlow/Keras, CUDA 12.4+, RandomFlip, RandomRotation, RandomZoom

---