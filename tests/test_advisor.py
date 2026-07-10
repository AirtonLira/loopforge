import json
from types import SimpleNamespace

from loopforge.advisor import avaliar_config, avaliar_resultado
from loopforge.config import AppConfig
from loopforge.state import DimensaoNota, IteracaoRegistro, JudgeVerdict

BASE = {
    "agents": {
        "discovery": {"model": "google-gla:gemini-2.0-flash"},
        "plan": {"model": "anthropic:claude-opus-4-8"},
        "write": {"model": "anthropic:claude-opus-4-8"},
        "judge": {"model": "google-gla:gemini-2.0-flash"},
    },
    "skill": {"objetivo": "x"},
}


def _cfg(**extra):
    return AppConfig.model_validate({**BASE, **extra})


OBJETIVO_OK = (
    "skill para revisar pull requests de Python cobrindo segurança, estilo e "
    "testes, disparando quando o usuário pedir revisão de código ou abrir um PR"
)


def _avaliar(cfg, objetivo=OBJETIVO_OK, tmp_path=None, env=None):
    # cwd/home vazios: o check de MCP não encontra servers (isolado do ambiente real).
    return avaliar_config(cfg, objetivo, cwd=tmp_path, home=tmp_path, env=env or {})


def _campos(avisos):
    return {a.campo for a in avisos}


# --- pré-run: scoring/loop ----------------------------------------------------

def test_config_default_so_gera_info(tmp_path):
    avisos = _avaliar(_cfg(), tmp_path=tmp_path)
    assert all(a.severidade == "info" for a in avisos)


def test_peso_deterministico_alto_e_alta(tmp_path):
    cfg = _cfg(scoring={"pesos": {"deterministico": 0.7, "judge": 0.7}})
    avisos = _avaliar(cfg, tmp_path=tmp_path)
    aviso = next(a for a in avisos if a.campo == "scoring.pesos")
    assert aviso.severidade == "alta"


def test_budget_linhas_alto_avisa(tmp_path):
    cfg = _cfg(scoring={"deterministico": {"budget_linhas": 2000}})
    assert "scoring.deterministico.budget_linhas" in _campos(_avaliar(cfg, tmp_path=tmp_path))


def test_score_minimo_baixo_avisa(tmp_path):
    cfg = _cfg(loop={"score_minimo": 0.7})
    assert "loop.score_minimo" in _campos(_avaliar(cfg, tmp_path=tmp_path))


def test_paciencia_maior_que_teto_avisa(tmp_path):
    cfg = _cfg(loop={"max_iteracoes": 5, "no_progress_paciencia": 5})
    assert "loop.no_progress_paciencia" in _campos(_avaliar(cfg, tmp_path=tmp_path))


def test_max_iteracoes_1_avisa(tmp_path):
    cfg = _cfg(loop={"max_iteracoes": 1})
    assert "loop.max_iteracoes" in _campos(_avaliar(cfg, tmp_path=tmp_path))


# --- pré-run: objetivo ---------------------------------------------------------

def test_objetivo_path_inexistente_e_alta(tmp_path):
    cfg = _cfg(skill={"objetivo": "./pasta/que/nao/existe"})
    # resolver_objetivo devolveria o path literal como texto — o advisor pega isso.
    avisos = _avaliar(cfg, objetivo="./pasta/que/nao/existe", tmp_path=tmp_path)
    aviso = next(a for a in avisos if a.campo == "skill.objetivo")
    assert aviso.severidade == "alta"


def test_objetivo_raso_avisa(tmp_path):
    cfg = _cfg(skill={"objetivo": "skill de commit"})
    avisos = _avaliar(cfg, objetivo="skill de commit", tmp_path=tmp_path)
    aviso = next(a for a in avisos if a.campo == "skill.objetivo")
    assert aviso.severidade == "media"


def test_objetivo_detalhado_nao_avisa(tmp_path):
    avisos = _avaliar(_cfg(), tmp_path=tmp_path)
    assert "skill.objetivo" not in _campos(avisos)


# --- pré-run: agentes/contexto/websearch --------------------------------------

def test_judge_igual_write_e_alta(tmp_path):
    cfg = _cfg(agents={**BASE["agents"], "judge": {"model": "anthropic:claude-opus-4-8"}})
    aviso = next(a for a in _avaliar(cfg, tmp_path=tmp_path) if a.campo == "agents.judge.model")
    assert aviso.severidade == "alta"


def test_judge_mesmo_provider_e_info(tmp_path):
    cfg = _cfg(agents={**BASE["agents"], "judge": {"model": "anthropic:claude-haiku-4-5"}})
    aviso = next(a for a in _avaliar(cfg, tmp_path=tmp_path) if a.campo == "agents.judge.model")
    assert aviso.severidade == "info"


def test_websearch_desligado_com_objetivo_de_atualidade(tmp_path):
    cfg = _cfg(websearch={"habilitado": False})
    avisos = _avaliar(cfg, objetivo="sempre com conceitos atualizados", tmp_path=tmp_path)
    assert "websearch.habilitado" in _campos(avisos)
    # objetivo sem pedido de atualidade: não avisa
    avisos2 = _avaliar(cfg, objetivo="skill de refatoração", tmp_path=tmp_path)
    assert "websearch.habilitado" not in _campos(avisos2)


def test_max_results_alto_e_info(tmp_path):
    cfg = _cfg(websearch={"max_results": 15})
    assert "websearch.max_results" in _campos(_avaliar(cfg, tmp_path=tmp_path))


def test_best_practices_inexistente_e_alta(tmp_path):
    cfg = _cfg(skill={"objetivo": "x", "best_practices": str(tmp_path / "nada.md")})
    aviso = next(a for a in _avaliar(cfg, tmp_path=tmp_path) if a.campo == "skill.best_practices")
    assert aviso.severidade == "alta"


def test_doc_inexistente_avisa(tmp_path):
    cfg = _cfg(contexto={"docs": [str(tmp_path / "nao_existe")]})
    assert "contexto.docs" in _campos(_avaliar(cfg, tmp_path=tmp_path))


def test_judge_em_mcp_agentes_e_info(tmp_path):
    cfg = _cfg(mcp={"agentes": ["discovery", "plan", "write", "judge"]})
    assert "mcp.agentes" in _campos(_avaliar(cfg, tmp_path=tmp_path))


# --- pré-run: link do contexto x server MCP sem env ---------------------------

def test_link_mcp_sem_variaveis_de_ambiente_e_alta(tmp_path):
    (tmp_path / ".mcp.json").write_text(json.dumps({
        "mcpServers": {
            "atlassian": {
                "command": "uvx",
                "args": ["mcp-atlassian"],
                "env": {"CONFLUENCE_URL": "${CONFLUENCE_URL}"},
            }
        }
    }), encoding="utf-8")
    cfg = _cfg(contexto={"links": ["https://acme.atlassian.net/wiki/x"]})
    avisos = _avaliar(cfg, tmp_path=tmp_path, env={})
    aviso = next(a for a in avisos if "atlassian" in a.campo)
    assert aviso.severidade == "alta"
    assert "CONFLUENCE_URL" in aviso.problema


def test_link_mcp_com_env_definida_nao_avisa(tmp_path):
    (tmp_path / ".mcp.json").write_text(json.dumps({
        "mcpServers": {
            "atlassian": {
                "command": "uvx",
                "args": ["mcp-atlassian"],
                "env": {"CONFLUENCE_URL": "${CONFLUENCE_URL}"},
            }
        }
    }), encoding="utf-8")
    cfg = _cfg(contexto={"links": ["https://acme.atlassian.net/wiki/x"]})
    avisos = _avaliar(cfg, tmp_path=tmp_path, env={"CONFLUENCE_URL": "https://acme.atlassian.net"})
    assert not any("atlassian" in a.campo for a in avisos)


# --- pós-run -------------------------------------------------------------------

def _verdict(**notas):
    dims = {
        d: DimensaoNota(nota=notas.get(d, 0.8), rationale=f"nota de {d}")
        for d in [
            "alinhamento_objetivo", "discoverability", "concisao_clareza",
            "completude", "aderencia_best_practices",
        ]
    }
    return JudgeVerdict(**dims, feedback_acionavel="feedback")


def _final(**kw):
    base = {
        "verdict": _verdict(),
        "status": "max_iter",
        "score_final": 0.6,
        "iteracao": 3,
        "historico": [],
        "contexto": SimpleNamespace(best_practices_conteudo=None),
    }
    return SimpleNamespace(**{**base, **kw})


def test_resultado_sem_verdict_retorna_vazio():
    assert avaliar_resultado(SimpleNamespace(status="aprovado"), _cfg()) == []


def test_aprovado_na_primeira_com_folga_sugere_subir_minimo():
    final = _final(status="aprovado", iteracao=1, score_final=0.97)
    avisos = avaliar_resultado(final, _cfg())
    assert "loop.score_minimo" in _campos(avisos)


def test_aprovado_apos_refino_nao_sugere_nada():
    final = _final(status="aprovado", iteracao=3, score_final=0.85)
    assert avaliar_resultado(final, _cfg()) == []


def test_reprovado_aponta_pior_dimensao():
    final = _final(verdict=_verdict(completude=0.2))
    avisos = avaliar_resultado(final, _cfg())
    assert any("completude" in a.problema for a in avisos)


def test_aderencia_ignorada_sem_best_practices():
    # aderencia é a pior nota, mas sem best_practices ela é dropada do diagnóstico.
    final = _final(verdict=_verdict(aderencia_best_practices=0.0, discoverability=0.3))
    avisos = avaliar_resultado(final, _cfg())
    assert any("discoverability" in a.problema for a in avisos)
    assert not any("aderencia" in a.problema for a in avisos)


def test_max_iter_ainda_melhorando_sugere_mais_iteracoes():
    hist = [
        IteracaoRegistro(iteracao=i, score_final=s, score_det=s, score_judge=s)
        for i, s in enumerate([0.5, 0.6, 0.7], start=1)
    ]
    avisos = avaliar_resultado(_final(status="max_iter", historico=hist), _cfg())
    assert "loop.max_iteracoes" in _campos(avisos)


def test_estagnado_sugere_trocar_write():
    avisos = avaliar_resultado(_final(status="estagnado"), _cfg())
    assert "agents.write.model" in _campos(avisos)


def test_judge_em_fallback_vira_aviso_unico_de_modelo():
    zero = DimensaoNota(nota=0.0, rationale="Judge falhou: UnexpectedModelBehavior")
    verdict = JudgeVerdict(
        alinhamento_objetivo=zero, discoverability=zero, concisao_clareza=zero,
        completude=zero, aderencia_best_practices=zero, feedback_acionavel="falhou",
    )
    avisos = avaliar_resultado(_final(verdict=verdict), _cfg())
    assert [a.campo for a in avisos] == ["agents.judge.model"]
    assert avisos[0].severidade == "alta"
