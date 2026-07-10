"""Testes do grafo LangGraph e da função decidir_loop."""

import pytest
from pydantic_ai.models.test import TestModel

from loopforge.agents.builder import build_agents
from loopforge.config import AppConfig
from loopforge.graph import build_graph, decidir_loop
from loopforge.state import Contexto, IteracaoRegistro, LoopState

CFG = AppConfig.model_validate({
    "agents": {
        "discovery": {"model": "google-gla:gemini-2.0-flash"},
        "plan": {"model": "anthropic:claude-opus-4-8"},
        "write": {"model": "anthropic:claude-opus-4-8"},
        "judge": {"model": "google-gla:gemini-2.0-flash"},
    },
    "skill": {"objetivo": "x"},
    "loop": {"max_iteracoes": 3, "score_minimo": 0.8, "no_progress_paciencia": 2},
    # websearch off: TestModel chamaria a tool de busca de verdade (rede) no run.
    "websearch": {"habilitado": False},
})


def _state(**kw):
    base = dict(objetivo="x", contexto=Contexto(), config=CFG)
    base.update(kw)
    return LoopState(**base)


def test_decidir_aprovado():
    assert decidir_loop(_state(score_final=0.85, iteracao=1)) == "aprovado"


def test_decidir_para_no_max_iter():
    assert decidir_loop(_state(score_final=0.5, iteracao=3)) == "para"


def test_decidir_para_por_estagnacao():
    # paciencia=2: melhor score (0.60) atingido há 2 iterações sem melhora → para
    hist = [
        IteracaoRegistro(iteracao=1, score_final=0.60, score_det=0, score_judge=0),
        IteracaoRegistro(iteracao=2, score_final=0.55, score_det=0, score_judge=0),
        IteracaoRegistro(iteracao=3, score_final=0.55, score_det=0, score_judge=0),
    ]
    assert decidir_loop(_state(score_final=0.55, iteracao=3, historico=hist)) == "para"


def test_decidir_reitera():
    # score melhorando, abaixo do mínimo, dentro do limite, sem estagnação → reitera
    hist = [
        IteracaoRegistro(iteracao=1, score_final=0.40, score_det=0, score_judge=0),
        IteracaoRegistro(iteracao=2, score_final=0.60, score_det=0, score_judge=0),
    ]
    assert decidir_loop(_state(score_final=0.60, iteracao=2, historico=hist)) == "reitera"


@pytest.mark.anyio
async def test_grafo_roda_ate_aprovar_com_testmodel():
    # Judge sempre devolve notas altas via TestModel(custom_output_args) → aprova na 1ª volta.
    bundle = build_agents(CFG)
    judge_out = {
        "alinhamento_objetivo": {"nota": 0.95, "rationale": "ok"},
        "discoverability": {"nota": 0.95, "rationale": "ok"},
        "concisao_clareza": {"nota": 0.95, "rationale": "ok"},
        "completude": {"nota": 0.95, "rationale": "ok"},
        "aderencia_best_practices": {"nota": 0.95, "rationale": "ok"},
        "feedback_acionavel": "nada",
    }
    write_out = {
        "skill_md": "---\nname: x\ndescription: Use quando testar.\n---\n# X\n",
        "arquivos": [],
    }
    with bundle.discovery.override(model=TestModel()), \
         bundle.plan.override(model=TestModel()), \
         bundle.write.override(model=TestModel(custom_output_args=write_out)), \
         bundle.judge.override(model=TestModel(custom_output_args=judge_out)):
        graph = build_graph(CFG, agents=bundle)
        final = await graph.ainvoke(LoopState(objetivo="x", contexto=Contexto(), config=CFG))
    assert final["status"] == "aprovado"
    assert final["score_final"] >= 0.8


@pytest.mark.anyio
async def test_judge_que_falha_nao_derruba_o_grafo(monkeypatch):
    """Judge que estoura UnexpectedModelBehavior usa fallback e o grafo finaliza.

    Garante o requisito: ao bater um critério de parada (aqui max_iter), a skill
    escrita até então é preservada e o loop encerra — sem crashar.
    """
    from pydantic_ai.exceptions import UnexpectedModelBehavior

    cfg = AppConfig.model_validate({
        "agents": {
            "discovery": {"model": "google-gla:gemini-2.0-flash"},
            "plan": {"model": "anthropic:claude-opus-4-8"},
            "write": {"model": "anthropic:claude-opus-4-8"},
            "judge": {"model": "google-gla:gemini-2.0-flash"},
        },
        "skill": {"objetivo": "x"},
        "loop": {"max_iteracoes": 1, "score_minimo": 0.8, "no_progress_paciencia": 2},
        "websearch": {"habilitado": False},
    })
    bundle = build_agents(cfg)
    write_out = {
        "skill_md": "---\nname: x\ndescription: Use quando testar.\n---\n# X\n",
        "arquivos": [],
    }

    async def _raise(*a, **k):
        raise UnexpectedModelBehavior("saída tipada inválida")

    with bundle.discovery.override(model=TestModel()), \
         bundle.plan.override(model=TestModel()), \
         bundle.write.override(model=TestModel(custom_output_args=write_out)):
        monkeypatch.setattr(bundle.judge, "run", _raise)
        graph = build_graph(cfg, agents=bundle)
        final = await graph.ainvoke(LoopState(objetivo="x", contexto=Contexto(), config=cfg))

    assert final["status"] == "max_iter"      # encerrou pelo critério, não crashou
    assert final["artifact"] is not None      # a skill escrita foi preservada
    assert final["score_judge"] == 0.0        # veredito de fallback


@pytest.mark.anyio
async def test_executar_agente_converte_choices_vazio_em_unexpected():
    """Resposta OpenAI-compatible sem 'choices' (IndexError cru) vira UnexpectedModelBehavior.

    Reproduz o crash real (write_node): o provider devolve HTTP 200 com choices=[]
    e o PydanticAI estoura IndexError em response.choices[0]. O chokepoint
    _executar_agente reembrulha para o tipo que os handlers já conhecem (fallback do
    Judge / saída limpa da CLI), então o loop não crasha mais com traceback.
    """
    from pydantic_ai.exceptions import UnexpectedModelBehavior

    from loopforge.graph import _executar_agente

    class _FakeAgent:
        async def run(self, prompt):
            raise IndexError("list index out of range")

    with pytest.raises(UnexpectedModelBehavior):
        await _executar_agente(_FakeAgent(), "write", "nvidia:x", "prompt", 0.0, 1)


def test_discovery_texto_inclui_achados_e_fontes():
    """A trilha de pesquisa do Discovery chega ao próximo agente (não evapora)."""
    from loopforge.graph import _discovery_texto
    from loopforge.state import Abordagem, DiscoveryReport

    r = DiscoveryReport(
        achados=["fato verificavel"],
        fontes=["https://fonte.x"],
        abordagens=[Abordagem(nome="A", resumo="r", adequacao=0.5, data_atualizacao="2026-06")],
        recomendada="A",
        justificativa="j",
    )
    txt = _discovery_texto(r)
    assert "fato verificavel" in txt and "https://fonte.x" in txt and "2026-06" in txt


def test_plan_texto_inclui_secoes_e_notas():
    """As decisões do Plan (seções + notas) chegam ao Write."""
    from loopforge.graph import _plan_texto
    from loopforge.state import SkillPlan

    p = SkillPlan(
        name="x",
        description="Use quando",
        estrutura="e",
        secoes=["Overview", "Quando usar"],
        notas_para_write="cite a fonte Y",
        justificativa="j",
    )
    txt = _plan_texto(p)
    assert "Overview" in txt and "cite a fonte Y" in txt


def test_arquivos_texto_expoe_conteudo_dos_refs_ao_judge():
    """O Judge passa a ver o conteúdo dos arquivos referenciados, não só o SKILL.md."""
    from loopforge.graph import _arquivos_texto
    from loopforge.state import SkillArtifact, SkillFile

    art = SkillArtifact(
        skill_md="x",
        arquivos=[SkillFile(caminho="reference/a.md", conteudo="corpo da referencia")],
    )
    txt = _arquivos_texto(art)
    assert "reference/a.md" in txt and "corpo da referencia" in txt
