"""CLI do loopforge (Typer)."""

from __future__ import annotations

import asyncio

import typer
from langgraph.errors import GraphRecursionError
from openai import APIStatusError
from pydantic_ai.exceptions import (
    ModelHTTPError,
    UnexpectedModelBehavior,
    UsageLimitExceeded,
)
from rich.console import Console
from rich.table import Table

from loopforge.advisor import Aviso, avaliar_config, avaliar_resultado
from loopforge.config import AppConfig, load_config
from loopforge.context import resolver_objetivo
from loopforge.env import carregar_env
from loopforge.logging import setup_logging
from loopforge.runner import run_loop

DEFAULT_CONFIG = "config.yaml"

app = typer.Typer(
    help="Loop Engineer: gera SKILLs do Claude via loop multi-agente.",
    no_args_is_help=False,
)
console = Console()

_ROTULO_SEVERIDADE = {
    "alta": "[red]ALTA[/red]",
    "media": "[yellow]MÉDIA[/yellow]",
    "info": "[cyan]INFO[/cyan]",
}


def _mostrar_avisos(avisos: list[Aviso], titulo: str) -> None:
    """Imprime os avisos de calibração como tabela Rich (nada se a lista for vazia).

    Args:
        avisos: avisos do advisor, já ordenados por severidade.
        titulo: título da tabela.
    """
    if not avisos:
        return
    tabela = Table(title=titulo, header_style="bold", title_justify="left")
    tabela.add_column("Nível", no_wrap=True)
    tabela.add_column("Campo", overflow="fold", max_width=28)
    tabela.add_column("Problema", overflow="fold")
    tabela.add_column("Sugestão", overflow="fold")
    for a in avisos:
        tabela.add_row(
            _ROTULO_SEVERIDADE.get(a.severidade, a.severidade),
            a.campo, a.problema, a.sugestao,
        )
    console.print(tabela)


def _calibrar_pre_run(config_path: str) -> AppConfig | None:
    """Roda o advisor de calibração antes do loop; erro aqui nunca bloqueia o run.

    Args:
        config_path: caminho do YAML.

    Returns:
        A config carregada (reaproveitada no pós-run), ou None se a config não
        carregou — nesse caso o ``run_loop`` reporta o erro canônico.
    """
    try:
        carregar_env()  # o check de MCP olha o ambiente; .env precisa estar carregado
        config = load_config(config_path)
        avisos = avaliar_config(config, resolver_objetivo(config.skill.objetivo))
        _mostrar_avisos(avisos, "Calibração da config — ajustes p/ uma skill mais aderente")
        return config
    except Exception:  # noqa: BLE001 - advisor é dica, não gate
        return None


def _executar(config: str, doc: list[str] | None, link: list[str] | None, verbose: bool) -> None:
    """Roda o loop e imprime o resultado.

    Args:
        config: caminho do YAML de configuração.
        doc: diretórios/arquivos de doc extra (estendem o YAML).
        link: URLs extra (estendem o YAML).
        verbose: ativa log DEBUG.
    """
    setup_logging(verbose=verbose)
    cfg = _calibrar_pre_run(config)
    try:
        final = asyncio.run(run_loop(config, extra_docs=doc, extra_links=link))
    except (ModelHTTPError, APIStatusError) as e:
        # Erro vindo do provider de LLM (ex: 429 do free tier do OpenRouter após
        # esgotar os retries). Encerra limpo, sem despejar o traceback inteiro.
        status = getattr(e, "status_code", None)
        if status == 429:
            console.print(
                "[red]Provider de LLM limitou as requisições (HTTP 429).[/red] Mesmo "
                "com os retries, o limite persistiu — provável cota diária do free tier. "
                "Opções: aumentar [bold]ratelimit.max_retries[/bold], baixar "
                "[bold]ratelimit.requisicoes_por_segundo[/bold] e [bold]loop.max_iteracoes[/bold], "
                "trocar de modelo/provider, ou adicionar créditos no OpenRouter."
            )
        else:
            console.print(f"[red]Erro do provider de LLM (HTTP {status}):[/red] {e}")
        raise typer.Exit(code=1)
    except UnexpectedModelBehavior as e:
        # Algum agente (ex: write/plan) não conseguiu produzir a saída tipada nem
        # após os retries. O Judge tem fallback próprio; aqui pegamos os demais.
        console.print(
            f"[red]Um agente não produziu uma saída válida:[/red] {e}\n"
            "Dica: use um modelo mais robusto nesse agente (saída tipada/tool-calling), "
            "ou desligue o web search dele em [bold]websearch.agentes[/bold]."
        )
        raise typer.Exit(code=1)
    except UsageLimitExceeded as e:
        console.print(f"[red]Limite de uso do agente atingido:[/red] {e}")
        raise typer.Exit(code=1)
    except GraphRecursionError as e:
        console.print(
            f"[red]O grafo excedeu o limite de passos:[/red] {e}\n"
            "Baixe [bold]loop.max_iteracoes[/bold] ou verifique a lógica do loop."
        )
        raise typer.Exit(code=1)
    cor = "green" if final.status == "aprovado" else "yellow"
    console.print(
        f"[{cor}]Loop encerrado[/{cor}] — status={final.status} "
        f"score_final={final.score_final:.4f} iterações={final.iteracao}"
    )
    if cfg is not None:
        try:
            _mostrar_avisos(
                avaliar_resultado(final, cfg),
                "Calibração pós-run — o que ajustar p/ a próxima rodada",
            )
        except Exception:  # noqa: BLE001 - dica pós-run nunca derruba um run que terminou
            pass


@app.callback(invoke_without_command=True)
def main(ctx: typer.Context) -> None:
    """Sem subcomando, roda o loop lendo `config.yaml` do diretório atual."""
    if ctx.invoked_subcommand is None:
        _executar(DEFAULT_CONFIG, None, None, False)


@app.command()
def validate(
    config: str = typer.Option(DEFAULT_CONFIG, "--config", "-c", help="Caminho do YAML."),
) -> None:
    """Valida o YAML sem executar o loop (e mostra os avisos de calibração)."""
    cfg = load_config(config)  # levanta ValidationError/FileNotFoundError se inválido
    console.print(f"[green]Configuração válida:[/green] {config}")
    try:
        carregar_env()
        avisos = avaliar_config(cfg, resolver_objetivo(cfg.skill.objetivo))
        _mostrar_avisos(avisos, "Calibração da config — ajustes p/ uma skill mais aderente")
        if not avisos:
            console.print("[green]Nenhum ajuste de calibração sugerido.[/green]")
    except Exception:  # noqa: BLE001 - advisor é dica, não gate
        pass


@app.command()
def run(
    config: str = typer.Option(DEFAULT_CONFIG, "--config", "-c", help="Caminho do YAML."),
    doc: list[str] = typer.Option(None, "--doc", help="Diretório/arquivo de doc extra (repetível)."),
    link: list[str] = typer.Option(None, "--link", help="URL extra (repetível)."),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """Executa o loop e grava a SKILL resultante."""
    _executar(config, doc, link, verbose)
