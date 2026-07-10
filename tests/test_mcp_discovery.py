import json
from pathlib import Path

import pytest

from loopforge.config import AppConfig
from loopforge.mcp_discovery import (
    aplicar_filtros,
    descobrir_mcp_servers,
    mapear_links_mcp,
    preparar_mcp_config,
    selecionar_por_contexto,
    vars_ausentes,
)

BASE = {
    "agents": {
        "discovery": {"model": "google-gla:gemini-2.0-flash"},
        "plan": {"model": "anthropic:claude-opus-4-8"},
        "write": {"model": "anthropic:claude-opus-4-8"},
        "judge": {"model": "google-gla:gemini-2.0-flash"},
    },
    "skill": {"objetivo": "x"},
}


def _claude_json(home: Path, dados: dict):
    home.mkdir(parents=True, exist_ok=True)
    (home / ".claude.json").write_text(json.dumps(dados), encoding="utf-8")


# --- descoberta ---------------------------------------------------------------

def test_merge_global_projeto_e_mcp_json(tmp_path):
    home = tmp_path / "home"
    cwd = tmp_path / "proj"
    cwd.mkdir(parents=True)
    _claude_json(home, {
        "mcpServers": {"glob": {"command": "g"}},
        "projects": {str(cwd): {"mcpServers": {"proj": {"command": "p"}}}},
    })
    (cwd / ".mcp.json").write_text(
        json.dumps({"mcpServers": {"local": {"command": "l"}}}), encoding="utf-8"
    )
    assert set(descobrir_mcp_servers(cwd, home)) == {"glob", "proj", "local"}


def test_mcp_json_sobrescreve_global(tmp_path):
    home = tmp_path / "home"
    cwd = tmp_path / "proj"
    cwd.mkdir(parents=True)
    _claude_json(home, {"mcpServers": {"x": {"command": "global"}}})
    (cwd / ".mcp.json").write_text(
        json.dumps({"mcpServers": {"x": {"command": "local"}}}), encoding="utf-8"
    )
    assert descobrir_mcp_servers(cwd, home)["x"]["command"] == "local"


def test_sem_fontes_retorna_vazio(tmp_path):
    assert descobrir_mcp_servers(tmp_path / "p", tmp_path / "h") == {}


def test_json_invalido_e_ignorado(tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    (home / ".claude.json").write_text("{nao eh json", encoding="utf-8")
    assert descobrir_mcp_servers(tmp_path / "p", home) == {}


# --- filtros ------------------------------------------------------------------

def test_filtro_incluir_mantem_so_allowlist():
    servers = {"a": {}, "b": {}, "c": {}}
    assert set(aplicar_filtros(servers, ["a", "c"], [])) == {"a", "c"}


def test_filtro_excluir_remove_denylist():
    servers = {"a": {}, "b": {}, "c": {}}
    assert set(aplicar_filtros(servers, None, ["b"])) == {"a", "c"}


def test_filtro_none_mantem_tudo():
    servers = {"a": {}, "b": {}}
    assert set(aplicar_filtros(servers, None, [])) == {"a", "b"}


# --- preparar (com probe injetado) -------------------------------------------

def _cfg(mcp: dict):
    return AppConfig.model_validate({**BASE, "mcp": mcp})


@pytest.mark.anyio
async def test_preparar_config_path_explicito_vence(tmp_path):
    f = tmp_path / "m.json"
    f.write_text('{"mcpServers": {}}', encoding="utf-8")
    path, eh_temp = await preparar_mcp_config(_cfg({"config_path": str(f)}))
    assert path == str(f)
    assert eh_temp is False


@pytest.mark.anyio
async def test_preparar_auto_off_retorna_none(tmp_path):
    path, eh_temp = await preparar_mcp_config(
        _cfg({"auto": False}), cwd=tmp_path, home=tmp_path
    )
    assert path is None
    assert eh_temp is False


@pytest.mark.anyio
async def test_preparar_descarta_servers_que_falham_no_probe(tmp_path):
    home = tmp_path / "home"
    cwd = tmp_path / "proj"
    cwd.mkdir(parents=True)
    _claude_json(home, {"mcpServers": {"bom": {"command": "ok"}, "ruim": {"command": "x"}}})

    async def prober(nome, defn):
        return nome == "bom"  # só "bom" é saudável

    path, eh_temp = await preparar_mcp_config(
        _cfg({"auto": True, "dinamico": False}), cwd=cwd, home=home, prober=prober
    )
    try:
        assert eh_temp is True
        conteudo = json.loads(Path(path).read_text(encoding="utf-8"))
        assert set(conteudo["mcpServers"]) == {"bom"}
    finally:
        Path(path).unlink(missing_ok=True)


@pytest.mark.anyio
async def test_preparar_todos_falham_retorna_none(tmp_path):
    home = tmp_path / "home"
    cwd = tmp_path / "proj"
    cwd.mkdir(parents=True)
    _claude_json(home, {"mcpServers": {"a": {"command": "x"}}})

    async def prober(nome, defn):
        return False

    path, eh_temp = await preparar_mcp_config(
        _cfg({"auto": True}), cwd=cwd, home=home, prober=prober
    )
    assert path is None
    assert eh_temp is False


@pytest.mark.anyio
async def test_preparar_respeita_excluir(tmp_path):
    home = tmp_path / "home"
    cwd = tmp_path / "proj"
    cwd.mkdir(parents=True)
    _claude_json(home, {"mcpServers": {"a": {"command": "x"}, "b": {"command": "y"}}})
    sondados = []

    async def prober(nome, defn):
        sondados.append(nome)
        return True

    path, eh_temp = await preparar_mcp_config(
        _cfg({"auto": True, "excluir": ["a"], "dinamico": False}),
        cwd=cwd, home=home, prober=prober,
    )
    try:
        assert sondados == ["b"]  # "a" filtrado antes do probe
        conteudo = json.loads(Path(path).read_text(encoding="utf-8"))
        assert set(conteudo["mcpServers"]) == {"b"}
    finally:
        Path(path).unlink(missing_ok=True)


def test_selecionar_casa_link_com_server():
    """Um link de domínio X seleciona o server cuja assinatura cita X; ignora o resto."""
    from loopforge.state import Contexto

    servers = {
        "atlassian": {"command": "uvx", "args": ["mcp-atlassian"], "env": {"CONFLUENCE_URL": "x"}},
        "serena": {"command": "uvx", "args": ["serena-mcp"]},
    }
    ctx = Contexto(links=["https://suaempresa.atlassian.net/wiki/x"])
    sel = selecionar_por_contexto(servers, ctx, objetivo="agente para Slack")
    assert set(sel) == {"atlassian"}


def test_selecionar_casa_objetivo_com_chave_de_env():
    """Palavra do objetivo casa com a chave de env do server (ex: Confluence)."""
    from loopforge.state import Contexto

    servers = {"atlassian": {"command": "uvx", "args": ["mcp-atlassian"], "env": {"CONFLUENCE_URL": "x"}}}
    sel = selecionar_por_contexto(servers, Contexto(links=[]), objetivo="ler paginas do Confluence")
    assert set(sel) == {"atlassian"}


def test_selecionar_sem_match_retorna_vazio():
    """Contexto sem relação com nenhum server => seleção vazia (loop roda sem MCP)."""
    from loopforge.state import Contexto

    servers = {
        "serena": {"command": "uvx", "args": ["serena-mcp"]},
        "openmetadata": {"url": "https://catalog.hubble.suaempresa.com/mcp"},
    }
    ctx = Contexto(links=["https://suaempresa.atlassian.net/wiki/x"])
    sel = selecionar_por_contexto(servers, ctx, objetivo="agente Slack via Confluence")
    assert sel == {}


def test_mapear_links_mcp_casa_host_com_server():
    # Link do Confluence casa com o server atlassian (token "atlassian"/"confluence");
    # link sem relação não entra no mapa.
    servers = {
        "atlassian": {
            "command": "uvx",
            "args": ["mcp-atlassian"],
            "env": {"CONFLUENCE_URL": "https://acme.atlassian.net/wiki"},
        }
    }
    links = [
        "https://acme.atlassian.net/wiki/spaces/AKB/pages/123/Guia",
        "https://exemplo.com/qualquer-artigo",
    ]
    mapa = mapear_links_mcp(servers, links)
    assert mapa == {"https://acme.atlassian.net/wiki/spaces/AKB/pages/123/Guia": ["atlassian"]}


def test_mapear_links_mcp_sem_servers_ou_sem_links():
    assert mapear_links_mcp({}, ["https://acme.atlassian.net/x"]) == {}
    assert mapear_links_mcp({"atlassian": {"args": ["mcp-atlassian"]}}, []) == {}


# --- variáveis de ambiente ${VAR} ----------------------------------------------

def test_vars_ausentes_detecta_placeholder_sem_default():
    defn = {
        "command": "uvx",
        "env": {
            "CONFLUENCE_URL": "${CONFLUENCE_URL}",
            "MODO": "${MODO:-read-only}",  # tem default: nunca conta como ausente
            "FIXO": "valor-literal",
        },
    }
    assert vars_ausentes(defn, env={}) == ["CONFLUENCE_URL"]
    assert vars_ausentes(defn, env={"CONFLUENCE_URL": "https://x"}) == []


@pytest.mark.anyio
async def test_preparar_descarta_server_sem_env_antes_do_probe(tmp_path, monkeypatch):
    monkeypatch.delenv("LOOPFORGE_VAR_TESTE_INEXISTENTE", raising=False)
    home = tmp_path / "home"
    cwd = tmp_path / "proj"
    cwd.mkdir(parents=True)
    _claude_json(home, {"mcpServers": {
        "quebrado": {"command": "x", "env": {"K": "${LOOPFORGE_VAR_TESTE_INEXISTENTE}"}},
        "bom": {"command": "ok"},
    }})
    sondados = []

    async def prober(nome, defn):
        sondados.append(nome)
        return True

    path, eh_temp = await preparar_mcp_config(
        _cfg({"auto": True, "dinamico": False}), cwd=cwd, home=home, prober=prober
    )
    try:
        assert sondados == ["bom"]  # o server sem env nem chega ao probe
        conteudo = json.loads(Path(path).read_text(encoding="utf-8"))
        assert set(conteudo["mcpServers"]) == {"bom"}
    finally:
        Path(path).unlink(missing_ok=True)
