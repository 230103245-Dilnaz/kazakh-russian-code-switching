#!/usr/bin/env python3
"""
Эвристическая ПРЕД-разметка комментариев под схему:

    language_label        KAZ / RUS / MIXED / OTHER / UNCLEAR
    switch_direction       KAZ_TO_RUS / RUS_TO_KAZ / BOTH / NONE / UNCLEAR
    code_switch             YES / NO / UNCLEAR
    dominant_language      KAZ / RUS / MIXED / OTHER / UNCLEAR
    num_switches            целое число переходов между языками
    annotation_confidence  HIGH / MEDIUM / LOW

ВАЖНО: это МАШИННАЯ эвристика (пословная классификация по спецсимволам,
стоп-словам и суффиксам), а не финальная человеческая разметка. Она
предназначена для ускорения работы — HIGH confidence обычно можно
принимать как черновой вариант, но LOW/MEDIUM и любые спорные случаи
(особенно code_switch=YES) нужно проверять глазами по вашему guideline.

Использование:
    python heuristic_annotate.py --in comments_cleaned.jsonl \
        --text-field comment_text_clean --out annotation_table.csv

Работает и с CSV:
    python heuristic_annotate.py --in comments.csv --text-field comment_text_clean --out out.csv
"""

import argparse
import csv
import json
import re
import sys
from pathlib import Path

KZ_SPECIFIC_CHARS = set("әғқңөұүһі")

# Суффиксы, характерные для казахской морфологии (падежи, лицо, число и т.д.)
KZ_SUFFIXES = (
    "дар", "дер", "тар", "тер", "лар", "лер",
    "ның", "нің", "дың", "дің", "тың", "тің",
    "мен", "пен", "бен",
    "ға", "ге", "қа", "ке", "на", "не",
    "дан", "ден", "тан", "тен", "нан", "нен",
    "сың", "сің", "мыз", "міз", "ныз", "ніз",
    "ғой", "ша", "ше", "шы", "ші",
)

# Суффиксы, характерные для русской морфологии
RU_SUFFIXES = (
    "ать", "ять", "ить", "ение", "ость", "ный", "ная", "ное",
    "ются", "ится", "ция", "ство", "ами", "ями", "его", "ого",
    "ых", "их", "ешь", "ешься", "ует",
    "ал", "ял", "ил", "ыл", "ала", "яла", "ила", "ыла",
    "лся", "лась", "ешься", "ивать", "евать",
)

RU_STOPWORDS = set("""
и но что как это очень все просто только если потому конечно наверное
вообще короче например кстати разве кажется действительно спасибо
пожалуйста хорошо плохо молодец класс супер блин ладно давай привет
пока я ты он она мы вы они не да нет уже еще тоже тут там здесь сейчас
потом почему зачем который которая которые чтобы когда где куда откуда
после перед между через без для от до из над под при про со во на по за
себя свой моя твой наш ваш его её их можно нельзя надо нужно был была
было были буду будет будем меня тебя нас вас него неё их ну вот
видео лайк супер круто класс топ крутой красивый канал ролик блогер
отлично интересно полезно вообще-то классно норм отдых поставил
""".split())

KZ_STOPWORDS = set("""
өте тек сондықтан себебі дегенмен шынымен жалпы мысалы әрине тіпті
бірақ және немесе сияқты қандай неге қалай ия жоқ жақсы керемет рахмет
сәлем мен сен ол біз сіз олар емес иә әлі тағы осында сонда қазір
кейін неліктен қашан қайда қайдан алдында арасында арқылы үшін туралы
бойынша керек болады болды жасады айтты бар менің сенің оның біздің
сіздің олардың ғой осы сол бұл мына анау мынау кім не қанша қайран
""".split())

WORD_RE = re.compile(r"[^\W\d_]+", re.UNICODE)
LATIN_WORD_RE = re.compile(r"[A-Za-z]{3,}")


def classify_word(word: str):
    """Возвращает 'KZ', 'RUS' или None (неопределённое слово)."""
    w = word.lower()
    if any(ch in KZ_SPECIFIC_CHARS for ch in w):
        return "KZ"
    if w in RU_STOPWORDS:
        return "RUS"
    if w in KZ_STOPWORDS:
        return "KZ"
    if w.endswith(KZ_SUFFIXES):
        return "KZ"
    if w.endswith(RU_SUFFIXES):
        return "RUS"
    return None


def annotate(text: str) -> dict:
    if not isinstance(text, str) or not text.strip():
        return {
            "language_label": "UNCLEAR", "switch_direction": "UNCLEAR",
            "code_switch": "UNCLEAR", "dominant_language": "UNCLEAR",
            "num_switches": 0, "annotation_confidence": "LOW",
        }

    words = WORD_RE.findall(text)
    # только кириллические слова (для KZ/RUS классификации); латиница отдельно
    cyr_words = [w for w in words if re.search(r"[а-яА-ЯёЁәғқңөұүһіӘҒҚҢӨҰҮҺІ]", w)]

    sequence = []  # последовательность классифицированных слов в порядке появления
    for w in cyr_words:
        cls = classify_word(w)
        if cls:
            sequence.append(cls)

    kz_count = sequence.count("KZ")
    rus_count = sequence.count("RUS")
    has_latin = bool(LATIN_WORD_RE.search(text))

    # --- Случай: нет ни одного классифицированного кириллического слова ---
    if kz_count == 0 and rus_count == 0:
        if has_latin:
            n_latin_words = len(LATIN_WORD_RE.findall(text))
            conf = "MEDIUM" if n_latin_words >= 2 else "LOW"
            return {
                "language_label": "OTHER", "switch_direction": "NONE",
                "code_switch": "NO", "dominant_language": "OTHER",
                "num_switches": 0, "annotation_confidence": conf,
            }
        return {
            "language_label": "UNCLEAR", "switch_direction": "UNCLEAR",
            "code_switch": "UNCLEAR", "dominant_language": "UNCLEAR",
            "num_switches": 0, "annotation_confidence": "LOW",
        }

    # --- Только один язык присутствует ---
    if kz_count > 0 and rus_count == 0:
        conf = "HIGH" if kz_count >= 2 else "MEDIUM"
        return {
            "language_label": "KAZ", "switch_direction": "NONE",
            "code_switch": "NO", "dominant_language": "KAZ",
            "num_switches": 0, "annotation_confidence": conf,
        }
    if rus_count > 0 and kz_count == 0:
        conf = "HIGH" if rus_count >= 2 else "MEDIUM"
        return {
            "language_label": "RUS", "switch_direction": "NONE",
            "code_switch": "NO", "dominant_language": "RUS",
            "num_switches": 0, "annotation_confidence": conf,
        }

    # --- Оба языка присутствуют: считаем переходы в реальной последовательности ---
    num_switches = sum(
        1 for i in range(1, len(sequence)) if sequence[i] != sequence[i - 1]
    )

    total = kz_count + rus_count
    minority = min(kz_count, rus_count)
    majority_ratio = max(kz_count, rus_count) / total

    # Если "второй язык" встретился буквально 1 раз и это явное меньшинство —
    # трактуем как заимствование/имя собственное, а не code-switch (по guideline).
    if minority <= 1 and majority_ratio >= 0.85:
        dominant = "KAZ" if kz_count > rus_count else "RUS"
        return {
            "language_label": dominant, "switch_direction": "NONE",
            "code_switch": "NO", "dominant_language": dominant,
            "num_switches": 0, "annotation_confidence": "MEDIUM",
        }

    # Реальный code-switching
    first_lang = sequence[0]
    directions_seen = set()
    for i in range(1, len(sequence)):
        if sequence[i] != sequence[i - 1]:
            frm, to = sequence[i - 1], sequence[i]
            directions_seen.add((frm, to))

    if len(directions_seen) >= 2:
        switch_direction = "BOTH"
    elif directions_seen:
        (frm, to) = next(iter(directions_seen))
        switch_direction = "KAZ_TO_RUS" if frm == "KZ" else "RUS_TO_KAZ"
    else:
        switch_direction = "UNCLEAR"

    if 0.35 <= (kz_count / total) <= 0.65:
        dominant = "MIXED"
    else:
        dominant = "KAZ" if kz_count > rus_count else "RUS"

    conf = "HIGH" if total >= 4 and minority >= 2 else "MEDIUM" if total >= 3 else "LOW"

    return {
        "language_label": "MIXED", "switch_direction": switch_direction,
        "code_switch": "YES", "dominant_language": dominant,
        "num_switches": num_switches, "annotation_confidence": conf,
    }


def load_rows(path: Path, text_field: str):
    if path.suffix.lower() == ".csv":
        with path.open("r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                yield row
    else:
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    yield json.loads(line)


def main():
    parser = argparse.ArgumentParser(description="Эвристическая пред-разметка code-switching KZ-RU")
    parser.add_argument("--in", dest="in_path", required=True)
    parser.add_argument("--text-field", default="comment_text_clean")
    parser.add_argument("--out", default="annotation_table.csv")
    args = parser.parse_args()

    in_path = Path(args.in_path)
    rows = list(load_rows(in_path, args.text_field))

    out_rows = []
    for row in rows:
        text = row.get(args.text_field, "")
        result = annotate(text)
        out_row = dict(row)
        out_row.update(result)
        out_rows.append(out_row)

    if not out_rows:
        sys.exit("Нет строк для обработки.")

    fieldnames = list(out_rows[0].keys())
    with open(args.out, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(out_rows)

    conf_counts = {}
    for r in out_rows:
        conf_counts[r["annotation_confidence"]] = conf_counts.get(r["annotation_confidence"], 0) + 1
    cs_counts = {}
    for r in out_rows:
        cs_counts[r["code_switch"]] = cs_counts.get(r["code_switch"], 0) + 1

    print(f"[+] Обработано: {len(out_rows)} -> {args.out}", file=sys.stderr)
    print(f"[+] По confidence: {conf_counts}", file=sys.stderr)
    print(f"[+] По code_switch: {cs_counts}", file=sys.stderr)


if __name__ == "__main__":
    main()