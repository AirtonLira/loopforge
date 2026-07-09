"""Combinação final do score híbrido."""

from __future__ import annotations

from loopforge.config import PesosCfg


def score_composto(score_det: float, score_judge: float, pesos: PesosCfg) -> float:
    """Combina o score determinístico e o do Judge.

    Normaliza pela soma dos pesos, então eles NÃO precisam somar 1.0 no YAML — o que
    conta é a proporção relativa (ex: ``3``/``7`` equivale a ``0.3``/``0.7``). Com isso
    o score_final continua em 0..1 mesmo com pesos em qualquer escala.

    Args:
        score_det: score 0..1 da camada determinística.
        score_judge: score 0..1 da camada LLM-judge.
        pesos: pesos `deterministico` e `judge` (soma > 0; não precisa ser 1.0).

    Returns:
        score_final 0..1.
    """
    soma = pesos.deterministico + pesos.judge
    return (pesos.deterministico * score_det + pesos.judge * score_judge) / soma
