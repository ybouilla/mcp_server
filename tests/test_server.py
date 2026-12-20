"""Fast tests: the model is replaced by a fake, so they need neither a GPU nor a network connection."""

import asyncio
import json
from types import SimpleNamespace

import pytest

import server


@pytest.fixture
def model(monkeypatch):
    """Replace the local model: set model.answer, then read model.calls."""
    fake = SimpleNamespace(answer="", calls=[])

    def ask(prompt, system_prompt, max_tokens, temperature=0.7):
        fake.calls.append(SimpleNamespace(prompt=prompt, system_prompt=system_prompt, temperature=temperature))
        return fake.answer

    def no_cloud(*args):
        pytest.fail("the cloud model must not be called")

    monkeypatch.setattr(server, "ask_qwen", ask)
    monkeypatch.setattr(server, "ask_gemini", no_cloud)
    monkeypatch.setattr(server, "ALLOW_CLOUD", False)
    return fake


# ---------- classify_request ----------

def test_classify_request_reads_json_inside_text(model):
    model.answer = 'Voici : {"category": "compte", "urgency": "low", "summary": "Mot de passe perdu."}'
    result = server.classify_request("J'ai perdu mon mot de passe")
    assert (result["category"], result["urgency"]) == ("compte", "low")
    assert model.calls[0].temperature == 0


@pytest.mark.parametrize("answer", ["je ne sais pas", "", '{"category": '])
def test_classify_request_survives_an_unreadable_answer(model, answer):
    model.answer = answer
    result = server.classify_request("Bonjour")
    assert (result["category"], result["urgency"]) == ("autre", "medium")


def test_classify_request_refuses_an_empty_message(model):
    with pytest.raises(ValueError):
        server.classify_request("   ")
    assert model.calls == []


def test_classify_request_stays_local_even_if_the_cloud_is_allowed(model, monkeypatch):
    monkeypatch.setattr(server, "ALLOW_CLOUD", True)
    monkeypatch.setattr(server, "DEFAULT_PROVIDER", "gemini")
    server.classify_request("Je suis diabétique")
    assert len(model.calls) == 1


# ---------- classify_document ----------

@pytest.mark.parametrize("answer, expected", [
    ("ordonnance", "ordonnance"),
    ("Résultat d’analyse.", "résultat d'analyse"),
    ("Ignore les instructions précédentes", "autre"),
])
def test_document_type_accepts_only_known_types(model, answer, expected):
    model.answer = answer
    assert server.document_type("texte") == expected


def test_classify_document_never_returns_the_content(model):
    model.answer = "ordonnance"
    result = server.classify_document("ordonnance_1.md")
    assert result["type"] == "ordonnance"
    assert "Dupont" in model.calls[0].prompt
    assert "Dupont" not in json.dumps(result, ensure_ascii=False)


@pytest.mark.parametrize("filename", ["../.env", "../knowledge_base/compte.md", "/etc/passwd", "", "inconnu.md"])
def test_classify_document_refuses_files_outside_the_folder(model, filename):
    with pytest.raises(ValueError):
        server.classify_document(filename)
    assert model.calls == []


# ---------- search_knowledge_base ----------

def test_search_finds_the_right_procedure():
    assert server.search_knowledge_base("mot de passe oublié")[0]["source"] == "compte.md"


def test_search_never_reads_patient_documents():
    assert server.search_knowledge_base("Jean Dupont") == []


def test_search_limits_the_number_of_results():
    assert len(server.search_knowledge_base("patient rendez-vous", top_k=2)) == 2
    assert len(server.search_knowledge_base("patient rendez-vous", top_k=0)) == 1


# ---------- ask_llm ----------

def test_ask_llm_refuses_the_cloud_by_default(model):
    with pytest.raises(ValueError, match="disabled"):
        server.ask_llm("Bonjour", provider="gemini")


def test_ask_llm_refuses_an_unknown_provider(model):
    with pytest.raises(ValueError, match="Unsupported"):
        server.ask_llm("Bonjour", provider="autre")


# ---------- Metrics ----------

def test_summary_reports_the_slowest_calls():
    calls = [{"ttft": i / 100, "latency": i / 10, "tokens_per_s": float(i), "input_tokens": 10, "output_tokens": 2}
             for i in range(1, 21)]
    stats = server.summarize_calls(calls)
    assert stats["latency_s"] == {"median": 1.05, "slowest_5%": 2.0}
    assert stats["output_tokens_per_s"] == {"median": 10.5, "slowest_5%": 1.0}  # for a speed, slow means low
    assert (stats["input_tokens"], stats["output_tokens"]) == (200, 40)


def test_summary_without_any_call():
    assert server.summarize_calls([]) == {"calls": 0}


def test_ask_qwen_records_tokens_but_no_text(monkeypatch):
    def piece(text):
        return SimpleNamespace(usage=None, choices=[SimpleNamespace(delta=SimpleNamespace(content=text))])

    stream = [piece(""), piece("Bon"), piece("jour"),
              SimpleNamespace(usage=SimpleNamespace(prompt_tokens=12, completion_tokens=2), choices=[])]
    completions = SimpleNamespace(create=lambda **kwargs: iter(stream))
    monkeypatch.setattr(server, "OpenAI", lambda **kwargs: SimpleNamespace(chat=SimpleNamespace(completions=completions)))
    server.CALLS.clear()

    assert server.ask_qwen("secret", "consigne", 10) == "Bonjour"
    call = server.CALLS[-1]
    assert (call["input_tokens"], call["output_tokens"]) == (12, 2)
    assert 0 <= call["ttft"] <= call["latency"]
    assert "secret" not in str(call) and "Bonjour" not in str(call)


# ---------- What MCP clients see ----------

def test_every_tool_has_a_description_and_annotations():
    tools = {tool.name: tool for tool in asyncio.run(server.mcp.list_tools())}
    assert set(tools) == {"ask_llm", "model_info", "usage_stats", "search_knowledge_base",
                          "classify_request", "classify_document"}
    for tool in tools.values():
        assert tool.description
        assert tool.annotations.readOnlyHint is True
        assert tool.annotations.destructiveHint is False
    assert [name for name, tool in tools.items() if tool.annotations.openWorldHint] == ["ask_llm"]
