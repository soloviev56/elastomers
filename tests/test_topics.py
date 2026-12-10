"""Проверки карты тем: настоящая карта корректна, а ошибки ловятся."""

import importlib.util
import pathlib

ROOT = pathlib.Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("topics", ROOT / "scripts" / "topics.py")
topics_mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(topics_mod)
build = topics_mod.build


def topic(id, level=1, requires=(), status="У"):
    return {"id": id, "title": id, "level": level, "status": status,
            "requires": list(requires), "about": "—"}


def section(*items, id="physics/test"):
    return {"id": id, "title": "Тест", "topics": list(items)}


def test_real_map_is_valid():
    _, errors = build(topics_mod.load_plan(), topics_mod.scan_articles())
    assert errors == []


def test_unknown_requirement():
    _, errors = build([section(topic("a", requires=["b"]))], [])
    assert any("неизвестная тема 'b'" in e for e in errors)


def test_requirement_from_later_course():
    _, errors = build([section(topic("a", level=1, requires=["b"]), topic("b", level=3))], [])
    assert any("требует 'b'" in e for e in errors)


def test_unknown_status():
    _, errors = build([section(topic("a", status="X"))], [])
    assert any("статус 'X'" in e for e in errors)


def test_level_out_of_range():
    _, errors = build([section(topic("a", level=4))], [])
    assert any("уровень 4" in e for e in errors)


def test_cycle():
    _, errors = build([section(topic("a", requires=["b"]), topic("b", requires=["a"]))], [])
    assert any("цикл" in e for e in errors)


def test_article_in_wrong_section():
    _, errors = build([section(topic("a"))], [("chemistry/x/a.qmd", {"topic": "a"})])
    assert any("относится к разделу physics/test" in e for e in errors)


def test_article_must_not_duplicate_plan_fields():
    _, errors = build([section(topic("a"))], [("physics/test/a.qmd", {"topic": "a", "status": "У"})])
    assert any("задаются в topics.yml" in e for e in errors)


def test_written_topic_gets_link_and_reverse_edges():
    t, errors = build(
        [section(topic("a"), topic("b", requires=["a"]))],
        [("physics/test/a.qmd", {"topic": "a"})],
    )
    assert errors == []
    assert t["a"]["href"] == "/physics/test/a.qmd"
    assert "href" not in t["b"]
    assert t["a"]["required_by"] == ["b"]


def test_draft_stage_is_recorded():
    topics, errors = build([section(topic("a"))], [("physics/test/a.qmd", {"topic": "a", "stage": "черновик"})])
    assert errors == [] and topics["a"]["draft"] is True


def test_unknown_stage():
    _, errors = build([section(topic("a"))], [("physics/test/a.qmd", {"topic": "a", "stage": "готово"})])
    assert any("неизвестная стадия" in e for e in errors)
