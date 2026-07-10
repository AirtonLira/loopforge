"""Advisor de calibração: heurísticas determinísticas sobre config e resultado.

Zero chamadas de LLM: tudo aqui é análise programática (barata, reprodutível e
testável) da config YAML contra o objetivo, e do estado final do loop contra o
histórico/veredito do Judge. A CLI mostra os avisos antes do run (o que ajustar
na config para uma skill mais aderente ao objetivo) e depois do run (o que
calibrar para a próxima rodada, com base no que o Judge apontou).

Nenhum aviso bloqueia a execução — são dicas de calibração, não validação
(a validação dura fica no schema em ``config.py``).
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from loopforge.config import AppConfig
from loopforge.logging import get_logger
from loopforge.mcp_discovery import (
    aplicar_filtros,
    descobrir_mcp_servers,
    mapear_links_mcp,
    vars_ausentes,
)

log = get_logger("advisor")

# Ordem de exibição: problemas que distorcem o loop primeiro.
_ORDEM_SEVERIDADE = {"alta": 0, "media": 1, "info": 2}

# Sinais no objetivo de que o usuário quer conteúdo recente — sem web search a
# skill sai do conhecimento congelado do modelo.
_PEDE_ATUALIDADE = re.compile(r"atualizad|recente|últim|ultim|latest|moderna", re.IGNORECASE)

# Proporção do peso determinístico acima da qual o score composto infla: os 5
# checks programáticos são fáceis de maximizar (formato, não qualidade), então
# peso alto neles aprova skill fraca. Default do projeto é 0.30/0.70.
_TETO_PROPORCAO_DET = 0.45

# Best practice de autoria de skill (mesma referência do default budget_linhas).
_BUDGET_LINHAS_RECOMENDADO = 500

# Abaixo disto o loop aprova cedo demais e quase não itera/refina.
_SCORE_MINIMO_RECOMENDADO = 0.75

# Sugestão dirigida por dimensão da rubrica quando ela é o gargalo do score.
_SUGESTAO_POR_DIMENSAO = {
    "alinhamento_objetivo": (
        "skill.objetivo",
        "detalhe o objetivo (goal.md) com critérios verificáveis do que a skill deve cobrir",
    ),
    "discoverability": (
        "skill.objetivo",
        "deixe explícito no objetivo QUANDO a skill deve disparar — vira a description 'Use quando…'",
    ),
    "concisao_clareza": (
        "scoring.deterministico.budget_linhas",
        f"reduza o budget_linhas (ex: {_BUDGET_LINHAS_RECOMENDADO}) para pressionar concisão no Write",
    ),
    "completude": (
        "contexto / loop.max_iteracoes",
        "dê mais contexto (contexto.docs/links) ou aumente loop.max_iteracoes para mais rodadas de refino",
    ),
    "aderencia_best_practices": (
        "skill.best_practices",
        "revise a skill de referência em skill.best_practices — o Write não está seguindo as regras dela",
    ),
}


@dataclass(frozen=True)
class Aviso:
    """Um aviso de calibração: o que está torto e como ajustar.

    Attributes:
        severidade: "alta" (distorce o loop), "media" (limita a qualidade) ou
            "info" (oportunidade de melhora).
        campo: caminho do campo no YAML (ex: ``scoring.pesos``).
        problema: o que foi detectado, em uma frase.
        sugestao: ajuste concreto recomendado.
    """

    severidade: str
    campo: str
    problema: str
    sugestao: str


def _ordenar(avisos: list[Aviso]) -> list[Aviso]:
    """Ordena por severidade (alta > media > info), estável dentro do grupo."""
    return sorted(avisos, key=lambda a: _ORDEM_SEVERIDADE.get(a.severidade, 9))


def _avisos_scoring(config: AppConfig) -> list[Aviso]:
    """Checks sobre pesos e budget: o que infla o score sem melhorar a skill."""
    avisos: list[Aviso] = []
    pesos = config.scoring.pesos
    proporcao_det = pesos.deterministico / (pesos.deterministico + pesos.judge)
    if proporcao_det > _TETO_PROPORCAO_DET:
        avisos.append(Aviso(
            "alta", "scoring.pesos",
            f"o peso determinístico vale {proporcao_det:.0%} do score — esses checks medem "
            "FORMATO (frontmatter, budget, refs) e são fáceis de maximizar, então o score "
            "infla e aprova skill fraca sem o crivo semântico do Judge",
            "dê a maior parte ao judge (referência: deterministico 0.3 / judge 0.7)",
        ))
    budget = config.scoring.deterministico.budget_linhas
    if budget > _BUDGET_LINHAS_RECOMENDADO:
        avisos.append(Aviso(
            "media", "scoring.deterministico.budget_linhas",
            f"budget de {budget} linhas não pressiona concisão (o check dentro_budget vira "
            "sempre-aprovado) e skills longas perdem em clareza e custo de contexto",
            f"use até {_BUDGET_LINHAS_RECOMENDADO} linhas e mova detalhes para arquivos "
            "referenciados (progressive disclosure)",
        ))
    return avisos


def _avisos_loop(config: AppConfig) -> list[Aviso]:
    """Checks sobre o controle do loop: aprovação barata e paradas que nunca disparam."""
    avisos: list[Aviso] = []
    loop = config.loop
    if loop.score_minimo < _SCORE_MINIMO_RECOMENDADO:
        avisos.append(Aviso(
            "media", "loop.score_minimo",
            f"score_minimo {loop.score_minimo} aprova cedo — o loop tende a parar na 1ª "
            "iteração sem passar pelas rodadas de refino que dão qualidade",
            f"suba para >= {_SCORE_MINIMO_RECOMENDADO} (default do projeto: 0.8)",
        ))
    if loop.max_iteracoes == 1:
        avisos.append(Aviso(
            "media", "loop.max_iteracoes",
            "com max_iteracoes=1 o loop não itera: o feedback do Judge nunca é aplicado",
            "use >= 3 para o ciclo reprovar→refinar existir",
        ))
    if loop.no_progress_paciencia >= loop.max_iteracoes:
        avisos.append(Aviso(
            "info", "loop.no_progress_paciencia",
            f"paciência ({loop.no_progress_paciencia}) >= max_iteracoes ({loop.max_iteracoes}): "
            "a parada por estagnação nunca dispara antes do teto",
            "use paciência menor que max_iteracoes (default do projeto: 2)",
        ))
    return avisos


def _avisos_agentes(config: AppConfig) -> list[Aviso]:
    """Checks de anti-viés entre Judge e Write."""
    write = config.agents.write.model
    judge = config.agents.judge.model
    if judge == write:
        return [Aviso(
            "alta", "agents.judge.model",
            "Judge e Write usam o MESMO modelo — o avaliador vira cúmplice de quem escreveu "
            "e o score perde valor (anti-viés é central ao design)",
            "use provider/modelo diferente no judge",
        )]
    if judge.split(":", 1)[0] == write.split(":", 1)[0]:
        return [Aviso(
            "info", "agents.judge.model",
            f"Judge e Write no mesmo provider ({judge.split(':', 1)[0]}): modelos irmãos "
            "compartilham vieses de estilo e tendem a se aprovar",
            "se possível, use um provider diferente no judge",
        )]
    return []


def _avisos_objetivo(config: AppConfig, objetivo: str) -> list[Aviso]:
    """Checks sobre o objetivo: path quebrado (vira texto literal) e objetivo raso."""
    avisos: list[Aviso] = []
    bruto = config.skill.objetivo
    parece_path = bruto.startswith(("./", "/", "../")) or bruto.endswith((".md", ".txt"))
    if parece_path and not Path(bruto).exists():
        avisos.append(Aviso(
            "alta", "skill.objetivo",
            f"'{bruto}' parece um path mas NÃO existe — o loop rodaria com esse texto "
            "literal como objetivo e a skill sai sem sentido",
            "corrija o caminho (ou escreva o objetivo como texto direto no YAML)",
        ))
    elif len(objetivo.split()) < 15:
        avisos.append(Aviso(
            "media", "skill.objetivo",
            f"objetivo com só {len(objetivo.split())} palavras — objetivo raso gera skill "
            "genérica e o Judge não tem critério concreto para cobrar alinhamento",
            "descreva o que a skill deve cobrir, quando disparar e critérios verificáveis",
        ))
    return avisos


def _avisos_contexto(config: AppConfig, objetivo: str) -> list[Aviso]:
    """Checks sobre contexto, best practices e web search vs o objetivo."""
    avisos: list[Aviso] = []
    ws = config.websearch
    if not ws.habilitado and _PEDE_ATUALIDADE.search(objetivo):
        avisos.append(Aviso(
            "media", "websearch.habilitado",
            "o objetivo pede conteúdo ATUALIZADO mas o web search está desligado — a skill "
            "sai só do conhecimento congelado dos modelos",
            "ligue websearch.habilitado (DuckDuckGo não precisa de API key)",
        ))
    if ws.habilitado and ws.max_results > 8:
        avisos.append(Aviso(
            "info", "websearch.max_results",
            f"max_results={ws.max_results} injeta muito resultado bruto por busca "
            "(ruído + custo de tokens em todos os agentes que buscam)",
            "5 costuma bastar; suba só se os achados vierem rasos",
        ))
    bp = config.skill.best_practices
    if bp is None:
        avisos.append(Aviso(
            "info", "skill.best_practices",
            "sem best_practices a dimensão aderencia_best_practices é dropada do Judge — "
            "a skill não é cobrada contra um padrão de referência",
            "aponte uma SKILL de referência com as regras da sua organização",
        ))
    elif not Path(bp).exists():
        avisos.append(Aviso(
            "alta", "skill.best_practices",
            f"best_practices aponta para '{bp}' que NÃO existe — o loop roda silenciosamente "
            "sem as regras e sem a dimensão de aderência",
            "corrija o caminho ou remova o campo",
        ))
    for doc in config.contexto.docs:
        if not Path(doc).exists():
            avisos.append(Aviso(
                "media", "contexto.docs",
                f"o doc '{doc}' não existe — será ignorado e os agentes perdem esse contexto",
                "corrija o caminho",
            ))
    if "judge" in config.mcp.agentes:
        avisos.append(Aviso(
            "info", "mcp.agentes",
            "o Judge está recebendo as tools MCP de geração — por design ele fica de fora "
            "para avaliar sem viés de ferramenta",
            "prefira mcp.judge_verificacao: true (dá as tools só para CONFERIR fatos)",
        ))
    return avisos


def _avisos_mcp_links(
    config: AppConfig,
    cwd: Path | None,
    home: Path | None,
    env: dict[str, str] | None,
) -> list[Aviso]:
    """Cruza os links do contexto com os servers MCP descobertos.

    Aponta ANTES do run o caso que mais silenciosamente degrada a skill: um link
    (ex: Confluence) casa com um server MCP, mas o server não vai subir porque
    faltam variáveis de ambiente — o agente ficaria só com o HTML do link, que em
    serviço autenticado é tela de login.
    """
    links = [str(u) for u in config.contexto.links]
    if not links or not config.mcp.auto or config.mcp.config_path:
        return []
    try:
        servers = aplicar_filtros(
            descobrir_mcp_servers(cwd or Path.cwd(), home or Path.home()),
            config.mcp.incluir,
            config.mcp.excluir,
        )
    except Exception:  # noqa: BLE001 - advisor nunca pode derrubar a CLI
        return []
    avisos: list[Aviso] = []
    for url, nomes in mapear_links_mcp(servers, links).items():
        for nome in nomes:
            faltam = vars_ausentes(servers[nome], env)
            if faltam:
                avisos.append(Aviso(
                    "alta", f"mcp (server '{nome}')",
                    f"o link {url} seria lido via MCP '{nome}', mas faltam no ambiente: "
                    f"{', '.join(faltam)} — sem elas o server é descartado e o agente fica "
                    "com o HTML bruto (em serviço autenticado, tela de login)",
                    "defina essas variáveis no .env (veja .env.example)",
                ))
    return avisos


def avaliar_config(
    config: AppConfig,
    objetivo: str,
    cwd: Path | None = None,
    home: Path | None = None,
    env: dict[str, str] | None = None,
) -> list[Aviso]:
    """Avalia a config contra o objetivo e devolve avisos de calibração (pré-run).

    Args:
        config: configuração validada.
        objetivo: texto do objetivo já resolvido (conteúdo do goal.md/texto literal).
        cwd: diretório do projeto (injetável em teste; default: atual).
        home: home do usuário (injetável em teste; default: real).
        env: ambiente para o check de variáveis MCP (default: ``os.environ``).

    Returns:
        Avisos ordenados por severidade (lista vazia = nada a calibrar).
    """
    env = os.environ if env is None else env  # type: ignore[assignment]
    avisos = [
        *_avisos_scoring(config),
        *_avisos_loop(config),
        *_avisos_agentes(config),
        *_avisos_objetivo(config, objetivo),
        *_avisos_contexto(config, objetivo),
        *_avisos_mcp_links(config, cwd, home, env),
    ]
    for a in avisos:
        log.info("calibracao_aviso", severidade=a.severidade, campo=a.campo, problema=a.problema)
    return _ordenar(avisos)


def _judge_caiu_em_fallback(verdict: Any) -> bool:
    """Detecta o veredito de fallback (Judge falhou; notas zeradas não são diagnóstico)."""
    return "Judge falhou" in getattr(verdict.alinhamento_objetivo, "rationale", "")


def avaliar_resultado(final: Any, config: AppConfig) -> list[Aviso]:
    """Avalia o estado final do loop e sugere calibração para a próxima rodada.

    Usa o veredito do Judge, o histórico de scores e o status de parada para
    apontar o gargalo real (dimensão pior, estagnação, teto atingido) com um
    ajuste concreto de config — em vez de deixar o usuário adivinhar.

    Args:
        final: estado final do loop (``LoopState``; acessado defensivamente).
        config: configuração usada no run.

    Returns:
        Avisos ordenados por severidade (vazio se não há o que sugerir).
    """
    verdict = getattr(final, "verdict", None)
    if verdict is None:
        return []
    avisos: list[Aviso] = []
    status = getattr(final, "status", "")
    score_final = getattr(final, "score_final", 0.0)
    historico = getattr(final, "historico", [])

    if status == "aprovado":
        if getattr(final, "iteracao", 0) == 1 and score_final >= config.loop.score_minimo + 0.15:
            avisos.append(Aviso(
                "info", "loop.score_minimo",
                f"aprovou na 1ª iteração com folga ({score_final:.2f} vs mínimo "
                f"{config.loop.score_minimo}) — o loop não chegou a refinar",
                "suba o score_minimo para forçar rodadas de refino e uma skill melhor",
            ))
        return _ordenar(avisos)

    if _judge_caiu_em_fallback(verdict):
        return [Aviso(
            "alta", "agents.judge.model",
            "o Judge falhou ao produzir o veredito tipado (notas zeradas por fallback, "
            "não por qualidade) — o score desta rodada não é diagnóstico",
            "troque o modelo do judge por um mais robusto em saída tipada, ou desligue "
            "o web search dele em websearch.agentes",
        )]

    # Dimensão pior da rubrica = gargalo semântico; sugere o ajuste dirigido.
    dims = {
        "alinhamento_objetivo": verdict.alinhamento_objetivo,
        "discoverability": verdict.discoverability,
        "concisao_clareza": verdict.concisao_clareza,
        "completude": verdict.completude,
        "aderencia_best_practices": verdict.aderencia_best_practices,
    }
    if getattr(getattr(final, "contexto", None), "best_practices_conteudo", None) is None:
        dims.pop("aderencia_best_practices")
    pior_nome, pior = min(dims.items(), key=lambda kv: kv[1].nota)
    campo, sugestao = _SUGESTAO_POR_DIMENSAO[pior_nome]
    avisos.append(Aviso(
        "media", campo,
        f"a dimensão '{pior_nome}' foi o gargalo (nota {pior.nota:.2f}): {pior.rationale}",
        sugestao,
    ))

    if status == "max_iter":
        scores = [r.score_final for r in historico]
        if scores and scores[-1] == max(scores):
            avisos.append(Aviso(
                "media", "loop.max_iteracoes",
                "o loop parou no teto de iterações AINDA MELHORANDO (o último score é o melhor)",
                "aumente max_iteracoes — provavelmente aprovaria com mais rodadas",
            ))
    elif status == "estagnado":
        avisos.append(Aviso(
            "media", "agents.write.model",
            "o score estagnou: o Write não está conseguindo endereçar o feedback do Judge",
            "troque o modelo do write/plan por um mais capaz ou enriqueça o contexto "
            "(contexto.docs/links)",
        ))

    for a in avisos:
        log.info("calibracao_pos_run", severidade=a.severidade, campo=a.campo, problema=a.problema)
    return _ordenar(avisos)
