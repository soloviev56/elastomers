"""Поиск по корпусу первоисточников (sources/, в репозиторий не входит).

    python scripts/sources.py find "энергия раздира" [--book mark] [-n 20]
        → фрагменты с совпадением: книга, страница, текст вокруг;
    python scripts/sources.py page mark 412
        → распознанный текст страницы (для книг, распознанных постранично);
    python scripts/sources.py books
        → ключи книг из data/books.yml и наличие их текста локально.

Поиск без учёта регистра; запрос — подстрока или регулярное выражение
(--regex). Страницы vlm/<книга>/pNNN.md — файловые страницы скана; печатный
номер страницы может отличаться, его надо смотреть в тексте страницы.
Нужен для сверки фактов, чисел и формулировок статей с книгами.
"""

import argparse
import pathlib
import re
import sys

import yaml

ROOT = pathlib.Path(__file__).resolve().parent.parent
SRC = ROOT / "sources"
BOOKS = yaml.safe_load((ROOT / "data" / "books.yml").read_text(encoding="utf-8"))["books"]


def book_files(book):
    """Пары (метка страницы, путь) для всех распознанных текстов книги."""
    for c in book["corpus"]:
        path = SRC / c
        if path.is_dir():
            for p in sorted(path.glob("*.md"), key=lambda x: (len(x.stem), x.stem)):
                yield p.stem, p
        elif path.is_file():
            yield "весь текст", path


def find(query, keys, limit, regex, width=220):
    pat = re.compile(query if regex else re.escape(query), re.IGNORECASE)
    n = 0
    for b in BOOKS:
        if keys and b["key"] not in keys:
            continue
        for label, path in book_files(b):
            text = path.read_text(encoding="utf-8", errors="replace")
            for m in pat.finditer(text):
                a, z = max(0, m.start() - width), min(len(text), m.end() + width)
                frag = " ".join(text[a:z].split())
                where = label
                if label == "весь текст":   # номер строки вместо страницы
                    where = f"строка {text.count(chr(10), 0, m.start()) + 1}"
                print(f"[{b['key']} · {where}] …{frag}…\n")
                n += 1
                if n >= limit:
                    return n
    return n


def page(key, num):
    b = next((b for b in BOOKS if b["key"] == key), None)
    if b is None:
        sys.exit(f"нет книги '{key}'")
    for c in b["corpus"]:
        for name in (f"p{int(num):03d}.md", f"p{int(num)}.md", f"p{int(num):04d}.md"):
            p = SRC / c / name
            if p.is_file():
                print(p.read_text(encoding="utf-8", errors="replace"))
                return
    sys.exit(f"страницы {num} книги '{key}' нет (возможно, книга распознана одним файлом — используйте find)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("find")
    f.add_argument("query")
    f.add_argument("--book", action="append", default=[], help="ключ книги (можно несколько раз)")
    f.add_argument("-n", type=int, default=20, help="наибольшее число фрагментов")
    f.add_argument("--regex", action="store_true")
    p = sub.add_parser("page")
    p.add_argument("book")
    p.add_argument("num")
    sub.add_parser("books")
    a = ap.parse_args()
    if not SRC.is_dir():
        sys.exit("нет каталога sources/ — распакуйте корпус (см. README)")
    if a.cmd == "find":
        if find(a.query, set(a.book), a.n, a.regex) == 0:
            print("ничего не найдено")
    elif a.cmd == "page":
        page(a.book, a.num)
    else:
        for b in BOOKS:
            have = any((SRC / c).exists() for c in b["corpus"])
            flag = " (выходные данные не сверены)" if b.get("verify") else ""
            print(f"{b['key']:16} {'есть' if have else 'НЕТ '}  {b['cite'][:90]}{flag}")


if __name__ == "__main__":
    main()
