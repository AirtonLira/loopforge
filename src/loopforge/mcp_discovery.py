"""Auto-descoberta e preparação resiliente dos servidores MCP da sessão.

O loopforge reaproveita os servers MCP **locais** que o Claude Code já tem
configurados, sem exigir nada no YAML. Fontes (mescladas nesta ordem, a última
vence em nome repetido):

1. ``~/.claude.json`` -> ``mcpServers`` (escopo global do usuário)
2. ``~/.claude.json`` -> ``projects[<cwd>].mcpServers`` (escopo do projeto)
3. ``<cwd>/.mcp.json`` -> ``mcpServers`` (arquivo do projeto)

Depois aplica os filtros ``mcp.incluir``/``mcp.excluir`` e faz um *probe*: cada
server é conectado isoladamente e os que falharem são DESCARTADOS (um server
quebrado nunca derruba o loop).

Limitação: connectors hospedados no claude.ai (OAuth da sessão) NÃO aparecem
nesses arquivos e não podem ser herdados por um processo separado.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import tempfile
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from pydantic_ai.mcp import load_mcp_toolsets

from loopforge.config import AppConfig
from loopforge.logging import get_logger

log = get_logger("mcp_discovery")

# Probe de um server: (nome, definição) -> saudável? (injetável em teste).
Prober = Callable[[str, dict[str, Any]], Awaitable[bool]]

_PROBE_TIMEOUT = 20.0


def _ler_json(caminho: Path) -> dict[str, Any]:
    """Lê um JSON; devolve {} se ausente ou inválido."""
    try:
        return json.loads(caminho.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def descobrir_mcp_servers(cwd: Path, home: Path) -> dict[str, Any]:
    """Mescla os ``mcpServers`` das fontes do Claude Code.

    Args:
        cwd: diretório do projeto.
        home: home do usuário (onde fica ``~/.claude.json``).

    Returns:
        Dicionário ``{nome: definição}`` mesclado (pode ser vazio).
    """
    servers: dict[str, Any] = {}

    claude_json = _ler_json(home / ".claude.json")
    if isinstance(claude_json.get("mcpServers"), dict):
        servers.update(claude_json["mcpServers"])
    projeto = (claude_json.get("projects") or {}).get(str(cwd)) or {}
    if isinstance(projeto.get("mcpServers"), dict):
        servers.update(projeto["mcpServers"])

    mcp_json = _ler_json(cwd / ".mcp.json")
    if isinstance(mcp_json.get("mcpServers"), dict):
        servers.update(mcp_json["mcpServers"])

    return servers


def aplicar_filtros(
    servers: dict[str, Any],
    incluir: list[str] | None,
    excluir: list[str],
) -> dict[str, Any]:
    """Filtra servers por allowlist (``incluir``) e denylist (``excluir``).

    Args:
        servers: mapa de servers descobertos.
        incluir: se não-None, mantém só esses nomes.
        excluir: remove esses nomes.

    Returns:
        Subconjunto filtrado de ``servers``.
    """
    excluir_set = set(excluir)
    return {
        nome: defn
        for nome, defn in servers.items()
        if (incluir is None or nome in incluir) and nome not in excluir_set
    }


# Placeholder de variável de ambiente no formato do Claude Code: ${VAR} exige a
# variável definida; ${VAR:-default} tem fallback e nunca conta como ausente.
_PLACEHOLDER_VAR = re.compile(r"\$\{(\w+)(:-[^}]*)?\}")


def vars_ausentes(defn: dict[str, Any], env: dict[str, str] | None = None) -> list[str]:
    """Variáveis ``${VAR}`` referenciadas pela definição e ausentes do ambiente.

    O ``load_mcp_toolsets`` do PydanticAI interpola ``${VAR}`` na carga e levanta
    erro se a variável não existir — o que derrubaria o server no probe com uma
    mensagem genérica. Checar antes dá o diagnóstico exato (QUAIS variáveis
    faltam) sem gastar o probe.

    Args:
        defn: definição do server (command/args/env/url/...).
        env: ambiente a consultar (default: ``os.environ``).

    Returns:
        Nomes das variáveis ausentes, ordenados (vazio se está tudo definido).
    """
    ambiente = os.environ if env is None else env
    texto = json.dumps(defn)
    return sorted({
        m.group(1)
        for m in _PLACEHOLDER_VAR.finditer(texto)
        if not m.group(2) and m.group(1) not in ambiente
    })


# Tokens genéricos de infra/org que não discriminam um server de outro: viram ruído
# se entrarem no matching (ex: "suaempresa" está em todo host interno). Mantidos curtos.
_STOP_TOKENS = frozenset({
    "http", "https", "www", "api", "app", "url", "token", "key", "mcp", "uvx",
    "npx", "npm", "node", "python", "docker", "run", "server", "stdio", "sse",
    "com", "net", "org", "suaempresa", "dev", "true", "false", "mode", "read", "only",
    "username", "user", "pass", "password", "host", "port", "path", "config",
})


def _tokenizar(texto: str) -> set[str]:
    """Quebra texto em tokens minúsculos (>=3 chars), sem os tokens genéricos."""
    return {
        t for t in re.split(r"[^a-z0-9]+", texto.lower())
        if len(t) >= 3 and t not in _STOP_TOKENS
    }


def _tokens_de_servidor(nome: str, defn: dict[str, Any]) -> set[str]:
    """Assinatura de um server: nome + command + args + host do endpoint + chaves de env.

    São os sinais disponíveis ANTES do probe. As chaves de env ajudam muito (ex:
    ``CONFLUENCE_URL`` -> token ``confluence``), ligando o server ao domínio.
    """
    toks = _tokenizar(nome)
    toks |= _tokenizar(str(defn.get("command", "")))
    for a in defn.get("args", []) or []:
        toks |= _tokenizar(str(a))
    url = defn.get("url") or defn.get("endpoint") or ""
    if url:
        toks |= _tokenizar(urlparse(url).hostname or url)
    for chave in (defn.get("env") or {}):
        toks |= _tokenizar(str(chave))
    return toks


def _tokens_de_contexto(contexto: Any, objetivo: str) -> set[str]:
    """Sinais do contexto: hosts dos links + nomes dos docs + palavras do objetivo."""
    toks: set[str] = set()
    for url in getattr(contexto, "links", []) or []:
        toks |= _tokenizar(urlparse(str(url)).hostname or str(url))
    for d in getattr(contexto, "docs", []) or []:
        toks |= _tokenizar(Path(str(d)).name)
    toks |= _tokenizar(objetivo or "")
    return toks


def selecionar_por_contexto(
    servers: dict[str, Any], contexto: Any, objetivo: str
) -> dict[str, Any]:
    """Seleciona os servers cuja assinatura cruza com os sinais do contexto.

    Determinístico: um server entra se algum token da sua assinatura (nome/command/
    endpoint/env) aparece nos tokens do contexto (hosts dos links + objetivo + docs).
    Loga por que cada server entrou ou ficou de fora. Sem match ⇒ dict vazio (o loop
    roda sem MCP).

    Args:
        servers: servers candidatos (já passaram por ``excluir``).
        contexto: objeto com ``links`` e ``docs``.
        objetivo: texto do objetivo já resolvido.

    Returns:
        Subconjunto relevante de ``servers``.
    """
    ctx_toks = _tokens_de_contexto(contexto, objetivo)
    selecionados: dict[str, Any] = {}
    for nome, defn in servers.items():
        casados = _tokens_de_servidor(nome, defn) & ctx_toks
        if casados:
            selecionados[nome] = defn
            log.info("mcp_selecionado", server=nome, por=sorted(casados))
        else:
            log.info("mcp_descartado_contexto", server=nome)
    return selecionados


def mapear_links_mcp(
    servers: dict[str, Any], links: list[str]
) -> dict[str, list[str]]:
    """Para cada link, quais servers MCP conseguem buscá-lo (match por HOST do link).

    Mesma tokenização determinística de ``selecionar_por_contexto``, mas por link e
    só sobre o HOST da URL (não o objetivo/docs): um link entra no mapa se o host
    cruza com a assinatura de algum server. Serve para avisar o agente que aquele
    link é acessível via MCP (ex: link do Confluence -> server ``atlassian``), pra
    ele buscar o conteúdo real via a tool em vez de confiar no HTTP.

    Args:
        servers: servers de fato disponíveis (os que o agente recebe as tools).
        links: URLs do contexto.

    Returns:
        ``{url: [nomes de server]}`` só para os links que casaram (ordenado, estável).
    """
    mapa: dict[str, list[str]] = {}
    for url in links:
        host = urlparse(str(url)).hostname or str(url)
        toks = _tokenizar(host)
        if not toks:
            continue
        casados = sorted(
            nome for nome, defn in servers.items()
            if _tokens_de_servidor(nome, defn) & toks
        )
        if casados:
            mapa[str(url)] = casados
    return mapa


async def _probe_real(nome: str, defn: dict[str, Any]) -> bool:
    """Tenta conectar a um server MCP isolado; True se subiu, False se falhou.

    Escreve um JSON temporário com só esse server, carrega a toolset, faz
    enter/exit com timeout E lista as tools (mesmo exercício do runtime).
    Qualquer erro (binário ausente, init falho, timeout, list_tools que erra)
    é tratado como server não-saudável.

    Args:
        nome: nome do server.
        defn: definição (command/args/env/...).

    Returns:
        True se o server conectou e inicializou; False caso contrário.
    """
    fd, tmp = tempfile.mkstemp(prefix="loopforge-mcp-probe-", suffix=".json")
    try:
        os.write(fd, json.dumps({"mcpServers": {nome: defn}}).encode("utf-8"))
    finally:
        os.close(fd)
    try:
        async with asyncio.timeout(_PROBE_TIMEOUT):
            for toolset in load_mcp_toolsets(tmp):
                async with toolset:
                    # list_tools é o que o runtime do agente chama; um server que
                    # conecta mas erra ao enumerar tools precisa ser descartado aqui.
                    # load_mcp_toolsets devolve wrappers (PrefixedToolset); o
                    # list_tools fica no MCPToolset interno (campo `wrapped`).
                    alvo = toolset
                    while not hasattr(alvo, "list_tools") and hasattr(alvo, "wrapped"):
                        alvo = alvo.wrapped
                    await alvo.list_tools()
        return True
    except Exception as exc:  # noqa: BLE001 - server ruim não pode derrubar o loop
        log.warning("mcp_server_ignorado", server=nome, erro=str(exc)[:200])
        return False
    finally:
        Path(tmp).unlink(missing_ok=True)


async def preparar_mcp_config(
    config: AppConfig,
    cwd: Path | None = None,
    home: Path | None = None,
    prober: Prober | None = None,
    contexto: Any | None = None,
    objetivo: str = "",
) -> tuple[str | None, bool]:
    """Resolve o JSON de MCP efetivo (com filtros + probe) para os agentes.

    Precedência:
    1. ``mcp.config_path`` explícito -> usa o arquivo como está (sem probe).
    2. ``mcp.auto`` False -> sem MCP.
    3. auto: descobre os servers, aplica ``incluir``/``excluir``, descarta os que
       falham no probe e grava um JSON temporário (0600) com os saudáveis.

    Args:
        config: configuração carregada.
        cwd: diretório do projeto (default: atual).
        home: home do usuário (default: real).
        prober: função de probe (injetável em teste; default conecta de verdade).

    Returns:
        ``(caminho_ou_None, eh_temporario)``. Se ``eh_temporario``, o chamador
        deve apagar o arquivo após construir as toolsets.
    """
    if config.mcp.config_path:
        return config.mcp.config_path, False
    if not config.mcp.auto:
        return None, False

    cwd = cwd or Path.cwd()
    home = home or Path.home()
    servers = aplicar_filtros(
        descobrir_mcp_servers(cwd, home), config.mcp.incluir, config.mcp.excluir
    )
    # `incluir` explícito é override manual; com `incluir is None` + `dinamico`, escolhe
    # os servers relevantes pelo contexto (links/objetivo/docs). `excluir` já foi aplicado.
    if config.mcp.incluir is None and config.mcp.dinamico:
        servers = selecionar_por_contexto(servers, contexto, objetivo)
    if not servers:
        return None, False

    # Fail-fast de ambiente: server com ${VAR} ausente falharia no probe com erro
    # genérico. Descartar antes dá a mensagem exata (quais variáveis faltam) e
    # poupa o probe, que sobe processo/conexão de verdade.
    sem_env = {n: f for n, f in ((n, vars_ausentes(d)) for n, d in servers.items()) if f}
    for nome, faltam in sem_env.items():
        log.warning(
            "mcp_server_sem_env",
            server=nome,
            variaveis=faltam,
            dica="defina essas variáveis no .env (ou no shell) para habilitar este server",
        )
    candidatos = {n: d for n, d in servers.items() if n not in sem_env}

    probe = prober or _probe_real
    nomes = list(candidatos)
    resultados = await asyncio.gather(*(probe(n, candidatos[n]) for n in nomes))
    saudaveis = {n: candidatos[n] for n, ok in zip(nomes, resultados) if ok}

    # Aviso acionável: link do contexto que casa com um server DESCARTADO. Sem esse
    # server o agente não lê o link via MCP — e o HTTP, num serviço autenticado,
    # devolve tela de login. Melhor o usuário saber antes de gastar o loop inteiro.
    motivos = {n: f"faltam variáveis de ambiente: {', '.join(v)}" for n, v in sem_env.items()}
    motivos |= {n: "falhou no probe (conexão/list_tools)" for n in candidatos if n not in saudaveis}
    if motivos:
        links = list(getattr(contexto, "links", []) or [])
        mapa = mapear_links_mcp({n: servers[n] for n in motivos}, links)
        for url, nomes_srv in mapa.items():
            for s in nomes_srv:
                log.warning("mcp_link_inacessivel", url=url, server=s, motivo=motivos[s])

    if not saudaveis:
        log.warning("mcp_nenhum_server_saudavel", descobertos=sorted(servers))
        return None, False

    fd, tmp = tempfile.mkstemp(prefix="loopforge-mcp-", suffix=".json")
    try:
        os.write(fd, json.dumps({"mcpServers": saudaveis}).encode("utf-8"))
    finally:
        os.close(fd)
    os.chmod(tmp, 0o600)
    log.info("mcp_pronto", servers=sorted(saudaveis), arquivo_temp=tmp)
    return tmp, True
