# План миграции с FastText на RuBERT

## 1. Установка зависимостей

```bash
pip install transformers torch sentence-transformers
```

## 2. Модификация `src/features/embeddings.py`

### Добавить поддержку трансформеров:

```python
from transformers import AutoTokenizer, AutoModel
import torch

class EmbeddingModel:
    def __init__(self, model_path: Optional[str] = None, model_type: str = 'fasttext'):
        """
        Args:
            model_type: 'fasttext', 'rubert', 'sbert'
        """
        self.model_type = model_type

        if model_type in ['rubert', 'sbert']:
            self.tokenizer = None
            self.bert_model = None
            self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
```

### Метод инициализации для RuBERT:

```python
def _init_transformer(self):
    """Initialize BERT-based model"""
    if self.model_type == 'rubert':
        model_name = self.model_path or 'DeepPavlov/rubert-base-cased'
    elif self.model_type == 'sbert':
        model_name = self.model_path or 'sentence-transformers/LaBSE'

    self.tokenizer = AutoTokenizer.from_pretrained(model_name)
    self.bert_model = AutoModel.from_pretrained(model_name)
    self.bert_model.to(self.device)
    self.bert_model.eval()
```

### Метод получения эмбеддингов:

```python
def get_phrase_vector_bert(self, text: str) -> Optional[np.ndarray]:
    """Get BERT embedding for text"""
    if self.bert_model is None:
        return None

    with torch.no_grad():
        inputs = self.tokenizer(text, return_tensors='pt',
                               truncation=True, max_length=512)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        outputs = self.bert_model(**inputs)

        # Mean pooling
        embeddings = outputs.last_hidden_state
        attention_mask = inputs['attention_mask']

        mask_expanded = attention_mask.unsqueeze(-1).expand(embeddings.size()).float()
        sum_embeddings = torch.sum(embeddings * mask_expanded, 1)
        sum_mask = torch.clamp(mask_expanded.sum(1), min=1e-9)

        return (sum_embeddings / sum_mask).cpu().numpy()[0]
```

## 3. Оптимизация производительности

### Батчинг для ускорения:

```python
def compute_embeddings_batch(self, candidates: List[Candidate], batch_size: int = 32):
    """Process candidates in batches for speed"""
    texts = [' '.join([t.text for t in c.tokens]) for c in candidates]

    for i in range(0, len(texts), batch_size):
        batch = texts[i:i+batch_size]
        with torch.no_grad():
            inputs = self.tokenizer(batch, padding=True, truncation=True,
                                   return_tensors='pt', max_length=512)
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            outputs = self.bert_model(**inputs)

            # Extract embeddings...
```

### Кэширование:

```python
import hashlib
import pickle

class CachedEmbeddings:
    def __init__(self, cache_dir='./cache/embeddings'):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def get_or_compute(self, text: str, compute_fn):
        cache_key = hashlib.md5(text.encode()).hexdigest()
        cache_file = self.cache_dir / f"{cache_key}.pkl"

        if cache_file.exists():
            with open(cache_file, 'rb') as f:
                return pickle.load(f)

        embedding = compute_fn(text)
        with open(cache_file, 'wb') as f:
            pickle.dump(embedding, f)

        return embedding
```

## 4. Конфигурация

В `src/config.py` добавить:

```python
@dataclass
class ExtractionConfig:
    # Existing fields...

    # Embedding settings
    embedding_model_type: str = 'fasttext'  # 'fasttext', 'rubert', 'sbert'
    embedding_model_path: Optional[str] = None
    embedding_batch_size: int = 32
    embedding_use_cache: bool = True
    embedding_device: str = 'auto'  # 'auto', 'cpu', 'cuda'
```

## 5. Рекомендуемые модели

### Для русского языка:

1. **DeepPavlov/rubert-base-cased** (178M параметров)
   - Классический RuBERT
   - Хорошее качество
   - Медленный

2. **sentence-transformers/LaBSE** (471M параметров)
   - Multilingual, обучен на 109 языках
   - Специально для семантического поиска
   - Очень хорошее качество для similarity

3. **cointegrated/rubert-tiny2** (29M параметров)
   - Distilled версия, в 6 раз быстрее
   - Качество немного ниже
   - **Рекомендуется для начала**

4. **sberbank-ai/sbert_large_nlu_ru** (336M параметров)
   - Sber-BERT для NLU задач
   - Отличное качество

## 6. Сравнение производительности

| Модель | Размер | Скорость (CPU) | Скорость (GPU) | Качество |
|--------|--------|----------------|----------------|----------|
| FastText | 7GB | 0.001s | - | 7/10 |
| rubert-tiny2 | 125MB | 0.05s | 0.005s | 8/10 |
| rubert-base | 711MB | 0.3s | 0.01s | 9/10 |
| LaBSE | 1.8GB | 0.5s | 0.015s | 10/10 |

## 7. Миграционный путь

### Этап 1: Параллельный запуск (A/B тест)
```python
config_fasttext = ExtractionConfig(embedding_model_type='fasttext')
config_rubert = ExtractionConfig(embedding_model_type='rubert-tiny2')

# Сравнить качество на тестовой выборке
```

### Этап 2: Частичная замена
- Semantic merging: RuBERT (критично качество)
- Evaluation coverage: FastText (некритично)

### Этап 3: Полная замена
- Все компоненты на RuBERT
- Удалить FastText зависимость

## 8. Тестирование

```bash
# Benchmark на 100 документах
python scripts/benchmark_embeddings.py \
    --models fasttext rubert-tiny2 rubert-base \
    --sample 100 \
    --device cpu

# Сравнение качества
python -m evaluation.runner \
    --dataset dataset-sample-100.json \
    --embedding-models fasttext,rubert-tiny2 \
    --compare
```

## 9. Ожидаемые результаты

### Улучшение качества:
- Semantic merging: +5-10% точность
- Evaluation coverage: +10-15% корреляция с F1

### Замедление:
- rubert-tiny2 (CPU): в 50 раз медленнее FastText
- rubert-tiny2 (GPU): сопоставимо с FastText
- С кэшированием: первый прогон медленный, повторные быстрые

## 10. Рекомендация

**Для начала:**
- Использовать `cointegrated/rubert-tiny2`
- Включить кэширование эмбеддингов
- Запускать на GPU если доступно
- Использовать батчинг (batch_size=32)

**Команда для установки:**
```bash
pip install sentence-transformers
# Модель загрузится автоматически при первом использовании
```
