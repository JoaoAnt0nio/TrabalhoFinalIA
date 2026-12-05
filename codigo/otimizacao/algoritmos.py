"""Implementações próprias de AG, PSO binário e CLONALG para a mochila."""

from dataclasses import dataclass
from operator import attrgetter

import numpy as np

from .mochila import Avaliacao, Instancia


_POPULACAO = 40
_PROBABILIDADE_INICIAL_BIT = 0.5
PARAMETROS = {
    "AG": {
        "populacao": _POPULACAO,
        "probabilidade_inicial_bit": _PROBABILIDADE_INICIAL_BIT,
        "tamanho_torneio": 3,
        "probabilidade_cruzamento": 0.9,
        "probabilidade_mutacao": "1/n",
        "elitismo": 1,
    },
    "PSO": {
        "populacao": _POPULACAO,
        "probabilidade_inicial_bit": _PROBABILIDADE_INICIAL_BIT,
        "inercia": 0.7,
        "coeficiente_individual": 1.5,
        "coeficiente_social": 1.5,
        "velocidade_inicial": (-1.0, 1.0),
        "limites_velocidade": (-4.0, 4.0),
    },
    "CLONALG": {
        "populacao": _POPULACAO,
        "probabilidade_inicial_bit": _PROBABILIDADE_INICIAL_BIT,
        "selecionados": 10,
        "fator_clonagem": 8,
        "hipermutacao_minima": "1/n",
        "hipermutacao_base": 0.20,
        "imigrantes": 4,
    },
}


@dataclass(frozen=True)
class Resultado:
    solucao: np.ndarray
    avaliacao: Avaliacao
    historico: np.ndarray
    candidatos_inviaveis: int

    @property
    def avaliacoes(self) -> int:
        return len(self.historico)


@dataclass(frozen=True)
class _Candidato:
    solucao: np.ndarray
    avaliacao: Avaliacao


_valor = attrgetter("avaliacao.valor")


class _Execucao:
    """Centraliza reparo, orçamento e registro do melhor valor por avaliação."""

    def __init__(self, instancia: Instancia, orcamento: int, semente: int):
        if orcamento < 1:
            raise ValueError("O orçamento deve ter pelo menos uma avaliação.")
        self.instancia = instancia
        self.rng = np.random.default_rng(semente)
        self.historico = np.empty(orcamento, dtype=np.int64)
        self.avaliacoes = 0
        self.candidatos_inviaveis = 0
        self.melhor = None

    @property
    def restantes(self) -> int:
        return len(self.historico) - self.avaliacoes

    def aleatoria(self) -> np.ndarray:
        return self.rng.random(self.instancia.n_itens) < _PROBABILIDADE_INICIAL_BIT

    def avaliar(self, candidato: np.ndarray) -> _Candidato:
        if self.restantes < 1:
            raise RuntimeError("Orçamento de avaliações esgotado.")
        solucao, viavel_antes = self.instancia.reparar_com_status(candidato)
        if not viavel_antes:
            self.candidatos_inviaveis += 1
        avaliacao = self.instancia.avaliar(solucao)
        if not avaliacao.viavel:
            raise RuntimeError("O reparo produziu uma solução inviável.")
        individuo = _Candidato(solucao, avaliacao)
        if self.melhor is None or avaliacao.valor > self.melhor.avaliacao.valor:
            self.melhor = individuo
        self.historico[self.avaliacoes] = self.melhor.avaliacao.valor
        self.avaliacoes += 1
        return individuo

    def inicializar(self) -> list[_Candidato]:
        return [
            self.avaliar(self.aleatoria())
            for _ in range(min(_POPULACAO, self.restantes))
        ]

    def resultado(self) -> Resultado:
        if self.restantes != 0 or self.melhor is None:
            raise RuntimeError("Execução encerrada antes de consumir o orçamento.")
        return Resultado(
            self.melhor.solucao.copy(),
            self.melhor.avaliacao,
            self.historico,
            self.candidatos_inviaveis,
        )


def _torneio(
    populacao: list[_Candidato], rng: np.random.Generator, tamanho: int
) -> np.ndarray:
    competidores = rng.integers(len(populacao), size=tamanho)
    vencedor = max((populacao[i] for i in competidores), key=_valor)
    return vencedor.solucao


def genetico(instancia: Instancia, orcamento: int, semente: int) -> Resultado:
    """Usa torneio, cruzamento uniforme, inversão de bits e elitismo."""
    execucao = _Execucao(instancia, orcamento, semente)
    rng = execucao.rng
    parametros = PARAMETROS["AG"]
    tamanho_torneio = parametros["tamanho_torneio"]
    probabilidade_mutacao = 1.0 / instancia.n_itens
    populacao = execucao.inicializar()

    while execucao.restantes:
        ordenados = sorted(populacao, key=_valor, reverse=True)
        nova_populacao = ordenados[:parametros["elitismo"]]
        n_filhos = min(len(populacao) - len(nova_populacao), execucao.restantes)
        for _ in range(n_filhos):
            pai = _torneio(populacao, rng, tamanho_torneio)
            filho = pai
            if rng.random() < parametros["probabilidade_cruzamento"]:
                mae = _torneio(populacao, rng, tamanho_torneio)
                mascara = rng.random(instancia.n_itens) < 0.5
                filho = np.where(mascara, pai, mae)
            mutacoes = rng.random(instancia.n_itens) < probabilidade_mutacao
            nova_populacao.append(execucao.avaliar(np.logical_xor(filho, mutacoes)))
        populacao = nova_populacao
    return execucao.resultado()


def pso_binario(instancia: Instancia, orcamento: int, semente: int) -> Resultado:
    """Move o enxame em passos síncronos, com sigmoide e amostragem binária."""
    execucao = _Execucao(instancia, orcamento, semente)
    rng = execucao.rng
    parametros = PARAMETROS["PSO"]
    iniciais = execucao.inicializar()
    posicoes = np.array([candidato.solucao for candidato in iniciais], dtype=np.int8)
    velocidades = rng.uniform(*parametros["velocidade_inicial"], size=posicoes.shape)
    melhores_pessoais = posicoes.copy()
    valores_pessoais = np.array([candidato.avaliacao.valor for candidato in iniciais])

    while execucao.restantes:
        n_particulas = min(len(posicoes), execucao.restantes)
        atuais = posicoes[:n_particulas]
        pessoais = melhores_pessoais[:n_particulas]
        global_anterior = execucao.melhor.solucao
        cognitivo = rng.random(atuais.shape) * (pessoais - atuais)
        social = rng.random(atuais.shape) * (global_anterior - atuais)
        novas_velocidades = (
            parametros["inercia"] * velocidades[:n_particulas]
            + parametros["coeficiente_individual"] * cognitivo
            + parametros["coeficiente_social"] * social
        )
        velocidades[:n_particulas] = np.clip(
            novas_velocidades, *parametros["limites_velocidade"]
        )
        probabilidades = 1.0 / (1.0 + np.exp(-velocidades[:n_particulas]))
        propostas = rng.random(atuais.shape) < probabilidades

        for indice, proposta in enumerate(propostas):
            particula = execucao.avaliar(proposta)
            valor = particula.avaliacao.valor
            posicoes[indice] = particula.solucao
            if valor > valores_pessoais[indice]:
                melhores_pessoais[indice] = particula.solucao
                valores_pessoais[indice] = valor
    return execucao.resultado()


def clonalg(instancia: Instancia, orcamento: int, semente: int) -> Resultado:
    """Clona por posição no ranking e hipermuta em função da afinidade."""
    execucao = _Execucao(instancia, orcamento, semente)
    rng = execucao.rng
    parametros = PARAMETROS["CLONALG"]
    populacao = execucao.inicializar()
    n_itens = instancia.n_itens
    taxa_minima = 1.0 / n_itens
    taxa_maxima = max(parametros["hipermutacao_base"], taxa_minima)

    while execucao.restantes:
        ordenados = sorted(populacao, key=_valor, reverse=True)
        selecionados = ordenados[:parametros["selecionados"]]
        melhor_afinidade = max(1, selecionados[0].avaliacao.valor)
        clones = []
        for ranking, anticorpo in enumerate(selecionados, start=1):
            quantidade = max(1, round(parametros["fator_clonagem"] / ranking))
            afinidade_relativa = anticorpo.avaliacao.valor / melhor_afinidade
            taxa = taxa_minima + (taxa_maxima - taxa_minima) * (1 - afinidade_relativa)
            for _ in range(min(quantidade, execucao.restantes)):
                mutacoes = rng.random(n_itens) < taxa
                if not mutacoes.any():
                    mutacoes[rng.integers(n_itens)] = True
                clone = np.logical_xor(anticorpo.solucao, mutacoes)
                clones.append(execucao.avaliar(clone))

        imigrantes = [
            execucao.avaliar(execucao.aleatoria())
            for _ in range(min(parametros["imigrantes"], execucao.restantes))
        ]
        n_sobreviventes = len(populacao) - len(imigrantes)
        candidatos = sorted(populacao + clones, key=_valor, reverse=True)
        populacao = candidatos[:n_sobreviventes] + imigrantes
    return execucao.resultado()


METODOS = {"AG": genetico, "PSO": pso_binario, "CLONALG": clonalg}
