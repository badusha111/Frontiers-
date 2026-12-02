import numpy as np
from openai import OpenAI
from dotenv import load_dotenv
import json
import os

def cos_dict(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.ndim != 1 or a.shape != b.shape:
        raise ValueError("Нужны одномерные векторы одинаковой длины")
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)
    if norm_a == 0 or norm_b == 0:
        raise ValueError("Сходство с нулевым вектором не определено")
    return float(np.dot(a, b) / (norm_a * norm_b))

# TASK 1.
print("\nЗадание 1")
a1 = np.array([1, 0, 1], dtype=float)
a2 = np.array([2, 0, 2], dtype=float)
a3 = np.array([1, -1, 0], dtype=float)

vectors = {
    "vector1": a1.tolist(),
    "vector2": a2.tolist(),
    "vector3": a3.tolist()
}

for i, v in enumerate([a1, a2, a3], 1):
    print(f"Вектор {i}: {v}, размерность {len(v)}, модуль {np.linalg.norm(v):.3f}")
    
print("\nВекторы 1 и 2:")
cos = cos_dict(a1, a2)
print(f"Косинусное сходство {cos:.3f}")
print(f"Косинусное расстояние {1-cos:.3f}")
print(f"Евклидово расстояние {np.linalg.norm(a1-a2):.3f}")

print("\nВекторы 2 и 3:")
cos = cos_dict(a2, a3)
print(f"Косинусное сходство {cos:.3f}")
print(f"Косинусное расстояние {1-cos:.3f}")
print(f"Евклидово расстояние {np.linalg.norm(a2-a3):.3f}")

print("\nВекторы 1 и 3:")
cos = cos_dict(a1, a3)
print(f"Косинусное сходство {cos:.3f}")
print(f"Косинусное расстояние {1-cos:.3f}")
print(f"Евклидово расстояние {np.linalg.norm(a1-a3):.3f}")

with open("task1_vectors.json", "w", encoding="utf-8") as file:
    json.dump(vectors, file, indent=4)
# 1. Три координаты в каждом учебном векторе.
# 2. Их сумма равна 1 (косинусное расстояние = 1 - косинусное сходство).
# 3. Не совпали: по косинусной мере ближе вектор 2 (он сонаправлен с вектором 1, угол 0),
#    а по евклидову расстоянию ближе оба (вектор 2 и вектор 3 дают одинаковое расстояние 1.414,
#    так как косинусная мера зависит только от угла, а евклидова — ещё и от длины вектора).


#TASK 2
print("\nЗадание 2")
load_dotenv()

api_key = os.getenv("LLM_API_KEY")
base_url = os.getenv("LLM_BASE_URL")
model_name = os.getenv("EMBEDDING_MODEL")

client = OpenAI(api_key=api_key, base_url=base_url)

phrases = [
    "Магазин принимает оплату картой",
    "В магазине можно заплатить картой",
    "В магазине нельзя заплатить картой",
]

def embed(texts):
    response = client.embeddings.create(
        model=model_name,
        input=texts,
        encoding_format="float",
    )
    items = sorted(response.data, key=lambda item: item.index)
    return [item.embedding for item in items]

phrases = [
    "Магазин принимает оплату картой",
    "В магазине можно заплатить картой",
    "В магазине нельзя заплатить картой",
]

vectors = embed(phrases)

idx = 1
for phrase, vector in zip(phrases, vectors):
    norm = np.linalg.norm(vector)
    print(f"Фраза {idx}: {phrase}")
    print(f"Размерность: {len(vector)}")
    print(f"Первые три координаты: [{vector[0]:.3f}, {vector[1]:.3f}, {vector[2]:.3f}]")
    print(f"Модуль вектора {idx}: {norm:.3f}")
    print()
    idx += 1

records = []
for text, vector in zip(phrases, vectors):
    records.append({"text": text, "embedding": vector})
    
with open("task2_vectors.json", "w", encoding="utf-8") as file:
    json.dump(records, file, ensure_ascii=False, indent=2)

# 1. Эмбеддинг и индекс находятся в элементах списка response.data (item.embedding и item.index).
#    Индекс нужен, чтобы восстановить исходный порядок фраз при пакетном ответе API.
# 2. Размерность равна 1024. Она не совпадает с размерностью 3 из задания 1 и не обязана совпадать,
#    так как определяется архитектурой конкретной нейросети.
# 3. Размерность одинакова для фраз любой длины (текст сводится к вектору фиксированного размера).
#    Нормы векторов равны 1.000 (векторы L2-нормализованы).


#TASK 3
print("\nЗадание 3")
# Предположение: ближе по смыслу к первой фразе окажется вторая ("В магазине можно заплатить картой").
def cosine_similarity(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))


with open("task2_vectors.json", "r", encoding="utf-8") as file:
    records = json.load(file)

phrases = [item["text"] for item in records]
vectors = [item["embedding"] for item in records]

base_phrase, *other_phrases = phrases
base_vector, *other_vectors = vectors

print(f"Исходная фраза: {base_phrase}\n")

results = []
idx = 2
for phrase, vector in zip(other_phrases, other_vectors):
    sim = cosine_similarity(base_vector, vector)
    dist = 1 - sim
    results.append((sim, phrase))

    print(f"Фраза {idx}: {phrase}")
    print(f"Косинусное сходство: {sim:.3f}")
    print(f"Косинусное расстояние: {dist:.3f}\n")
    idx += 1

results.sort(key=lambda pair: pair[0], reverse=True)
print(f"Ближайшая фраза: {results[0][1]}")

# 1. Ближе оказалась фраза "В магазине можно заплатить картой" — совпало с предположением.
# 2. Третья фраза ("В магазине нельзя заплатить картой") добавляет отрицание "нельзя",
#    из-за чего смысл меняется на противоположный при почти тех же словах.
# 3. Нет, не означает: это косинус угла между векторами в нелинейном пространстве модели,
#    а не процент совпадения смысла (даже разные фразы одного языка могут иметь сходство ~0.6–0.7).


# TASK 4
print("\nЗадание 4")

# Предположение: ответит первый текст про оформление возврата товара в магазине.
query = "Как вернуть товар в магазин?"
texts = [
    "Чтобы оформить возврат товара, принесите покупку и чек на стойку обслуживания магазина. Сотрудник проверит условия возврата и объяснит дальнейшие действия. Перед визитом полезно изучить правила и сроки возврата. Способ получения денег зависит от обстоятельств покупки и правил магазина.",
    "В программировании функция может вернуть значение после выполнения вычислений. Такой возврат передаёт результат другой части программы и не связан с покупками. Например, функция сложения получает числа и возвращает их сумму. Вызвавший код может сохранить это значение в переменную.",
    "В ботаническом саду подписывают растения. Названия видов размещают на небольших табличках рядом с дорожкой. В саду есть растения разных климатических зон. Для некоторых видов предусмотрены отдельные теплицы.",
]

all_texts = [query] + texts
all_vectors = embed(all_texts)

records = []
for text, vector in zip(all_texts, all_vectors):
    records.append({"text": text, "embedding": vector})

with open("task4_vectors.json", "w", encoding="utf-8") as file:
    json.dump(records, file, ensure_ascii=False, indent=2)

query_vector, *candidate_vectors = all_vectors
results = [
    (cos_dict(query_vector, vector), text)
    for text, vector in zip(texts, candidate_vectors)
]
results.sort(key=lambda pair: pair[0], reverse=True)

print(f"Запрос: {query}\n")
idx = 1
for score, text in results:
    print(f"{idx}. Сходство: {score:.3f} — {text}")
    idx += 1

print(f"\nПервый результат: {results[0][1]}")

# 1. Первым оказался текст про возврат товара в магазине ("Чтобы оформить возврат товара..."). Совпало с предположением.
# 2. Да, текст отвечает на вопрос: нужно принести покупку и чек на стойку обслуживания магазина.
# 3. Высокое сходство показывает общую тему или похожие слова (например, слово "возврат" в тексте о коде),
#    но не гарантирует, что внутри есть прямой ответ на вопрос.


# ==============================================================================
# ДОПОЛНИТЕЛЬНОЕ ЗАДАНИЕ 1. Переформулировка запроса
# ==============================================================================
print("\nДополнительное задание 1")

with open("task4_vectors.json", "r", encoding="utf-8") as file:
    task4_records = json.load(file)

texts_b1 = [item["text"] for item in task4_records[1:]]
candidate_vectors_b1 = [item["embedding"] for item in task4_records[1:]]

new_query = "Что нужно сделать, чтобы сдать купленную вещь обратно?"
new_query_vector = embed([new_query])[0]

with open("bonus1_vectors.json", "w", encoding="utf-8") as file:
    json.dump([{"text": new_query, "embedding": new_query_vector}], file, ensure_ascii=False, indent=2)

results_b1 = [
    (cos_dict(new_query_vector, vector), text)
    for text, vector in zip(texts_b1, candidate_vectors_b1)
]
results_b1.sort(key=lambda pair: pair[0], reverse=True)

print(f"Новый запрос: {new_query}\n")
idx = 1
for score, text in results_b1:
    print(f"{idx}. Сходство: {score:.3f} — {text}")
    idx += 1

# 1. Оценки сходства немного изменились, но порядок текстов остался тем же (текст про магазин снова первый).
# 2. Нет, по одному опыту нельзя судить об устойчивости поиска — нужна проверка на множестве разных формулировок.


# ==============================================================================
# ДОПОЛНИТЕЛЬНОЕ ЗАДАНИЕ 2. Добавление текста
# ==============================================================================
print("\nДополнительное задание 2")

with open("task2_vectors.json", "r", encoding="utf-8") as file:
    task2_records = json.load(file)

orig_phrase = task2_records[0]["text"]
orig_vector = task2_records[0]["embedding"]

extended_phrase = orig_phrase + ". Сегодня на улице идёт сильный дождь."
extended_vector = embed([extended_phrase])[0]

with open("bonus2_vectors.json", "w", encoding="utf-8") as file:
    json.dump([{"text": extended_phrase, "embedding": extended_vector}], file, ensure_ascii=False, indent=2)

sim_b2 = cos_dict(orig_vector, extended_vector)
print(f"Исходная фраза (размерность {len(orig_vector)}): {orig_phrase}")
print(f"Изменённая фраза (размерность {len(extended_vector)}): {extended_phrase}")
print(f"Косинусное сходство: {sim_b2:.3f}")

# ==============================================================================
# ДОПОЛНИТЕЛЬНОЕ ЗАДАНИЕ 3. Контекст слова
# ==============================================================================
print("\nДополнительное задание 3")

phrases_b3 = [
    "Я открыл входную дверь железным ключом",
    "Мы пили холодную воду из лесного ключа",
]
hints_b3 = [
    "дверной замок",
    "водный родник",
]

all_b3 = phrases_b3 + hints_b3
vectors_b3 = embed(all_b3)

records_b3 = []
for text, vector in zip(all_b3, vectors_b3):
    records_b3.append({"text": text, "embedding": vector})

with open("bonus3_vectors.json", "w", encoding="utf-8") as file:
    json.dump(records_b3, file, ensure_ascii=False, indent=2)

phrase_vecs = vectors_b3[:2]
hint_vecs = vectors_b3[2:]

for phrase, p_vec in zip(phrases_b3, phrase_vecs):
    scores = [
        (cos_dict(p_vec, h_vec), hint)
        for hint, h_vec in zip(hints_b3, hint_vecs)
    ]
    scores.sort(key=lambda pair: pair[0], reverse=True)
    print(f"Фраза: {phrase}")
    for score, hint in scores:
        print(f"  {score:.3f} — {hint}")
    print(f"Ближайшая подсказка: {scores[0][1]}\n")

# 1. Нет, размерность не изменилась (осталась 1024), так как модель сводит текст любой длины к фиксированному размеру.
# 2. Нет, близость векторов не означает идентичность текстов: общая первая часть сохранила высокое сходство,
#    но добавленное предложение о погоде сдвинуло вектор и изменило содержание текста.

