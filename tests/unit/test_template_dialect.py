"""Unit tests for versioned .jinja chat template registry and jinja2/minja dialect validation."""

from __future__ import annotations

from pathlib import Path

import pytest

from chassis.core.workspace import Workspace
from chassis.library.templates import ChatTemplateRegistry, validate_template_dialect

GOOD_TEMPLATE = """\
{% for message in messages %}
<|im_start|>{{ message['role'] }}
{% if message['role'] == 'assistant' and message.get('tool_calls') %}
{% for tc in message['tool_calls'] %}<tool_call>{{ tc['function']['name'] }}</tool_call>{% endfor %}
{% else %}{{ message['content'] }}{% endif %}<|im_end|>
{% endfor %}
{% if add_generation_prompt %}<|im_start|>assistant
{% if enable_thinking %}<think>{% endif %}{% endif %}
"""

MINJA_INCOMPATIBLE_TEMPLATE = """\
{% for idx, message in enumerate(messages) %}
{{ idx }}: {{ message['content'] }}
{% endfor %}
"""

BROKEN_SYNTAX_TEMPLATE = "{% for message in messages %}{{ message['content'] }"


def test_validate_template_dialect_good_thinking_and_tools() -> None:
    report = validate_template_dialect(GOOD_TEMPLATE)
    assert report.jinja2_ok is True
    assert report.minja_ok is True
    assert report.supports_thinking is True
    assert report.supports_tools is True
    assert report.errors == []
    assert report.warnings == []
    assert "<tool_call>get_weather</tool_call>" in report.rendered_preview
    assert "<think>" in report.rendered_preview


def test_validate_template_dialect_catches_minja_and_syntax_errors() -> None:
    minja_report = validate_template_dialect(MINJA_INCOMPATIBLE_TEMPLATE)
    assert minja_report.minja_ok is False
    assert any("enumerate" in w for w in minja_report.warnings)

    broken_report = validate_template_dialect(BROKEN_SYNTAX_TEMPLATE)
    assert broken_report.jinja2_ok is False
    assert broken_report.minja_ok is False
    assert broken_report.errors


def test_template_registry_import_pin_and_sha256(tmp_path: Path) -> None:
    ws = Workspace(tmp_path / "ws")
    ws.ensure_layout()
    reg = ChatTemplateRegistry(ws)

    src_file = tmp_path / "froggeric-qwen.jinja"
    src_file.write_text(GOOD_TEMPLATE, encoding="utf-8")

    rec = reg.import_local(src_file, template_id="froggeric-qwen-v22.5")
    assert rec.template_id == "froggeric-qwen-v22.5"
    assert len(rec.sha256) == 64
    assert rec.dialect.minja_ok is True
    assert Path(rec.path).is_file()

    listed = reg.list_templates()
    assert len(listed) == 1
    assert reg.get_template("froggeric-qwen-v22.5") == rec

    with pytest.raises(ValueError, match="failed pre-flight validation"):
        reg.register_source("broken", BROKEN_SYNTAX_TEMPLATE, strict=True)

    assert reg.delete_template("froggeric-qwen-v22.5") is True
    assert reg.list_templates() == []
