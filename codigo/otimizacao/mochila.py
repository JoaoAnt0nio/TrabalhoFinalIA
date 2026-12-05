"""Modelo comum da mochila 0/1 com limites de peso e volume."""

from dataclasses import dataclass, field
from numbers import Integral

import numpy as np
from numpy.typing import ArrayLike, NDArray


VERSAO_INSTANCIAS = "1"
VetorBinario = NDArray[np.bool_]


@dataclass(frozen=True)
class Item:
    nome: str
    peso: int
    volume: int
    valor: int
    tipo: str = ""

    def __post_init__(self) -> None:
        for medida in (self.peso, self.volume, self.valor):
            if not isinstance(medida, Integral) or isinstance(medida, bool) or medida <= 0:
                raise ValueError("Peso, volume e valor devem ser inteiros positivos.")


@dataclass(frozen=True)
class Avaliacao:
    valor: int
    peso: int
    volume: int
    excesso_peso: int
    excesso_volume: int

    @property
    def viavel(self) -> bool:
        return self.excesso_peso == 0 and self.excesso_volume == 0


@dataclass(frozen=True)
class Instancia:
    nome: str
    itens: tuple[Item, ...]
    capacidade_peso: int
    capacidade_volume: int
    semente: int | None = None
    _pesos: NDArray[np.int64] = field(init=False, repr=False, compare=False)
    _volumes: NDArray[np.int64] = field(init=False, repr=False, compare=False)
    _valores: NDArray[np.int64] = field(init=False, repr=False, compare=False)
    _ordem_remocao: NDArray[np.intp] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "itens", tuple(self.itens))
        if not self.itens:
            raise ValueError("A instância precisa ter pelo menos um item.")
        if len({item.nome for item in self.itens}) != len(self.itens):
            raise ValueError("Os nomes dos itens precisam ser únicos na instância.")
        for capacidade in (self.capacidade_peso, self.capacidade_volume):
            if not isinstance(capacidade, Integral) or isinstance(capacidade, bool) or capacidade <= 0:
                raise ValueError("As capacidades precisam ser inteiros positivos.")

        pesos = np.array([item.peso for item in self.itens], dtype=np.int64)
        volumes = np.array([item.volume for item in self.itens], dtype=np.int64)
        valores = np.array([item.valor for item in self.itens], dtype=np.int64)
        custo_normalizado = pesos / self.capacidade_peso + volumes / self.capacidade_volume
        ordem_remocao = np.argsort(valores / custo_normalizado, kind="stable")
        for nome, vetor in (
            ("_pesos", pesos), ("_volumes", volumes), ("_valores", valores),
            ("_ordem_remocao", ordem_remocao),
        ):
            vetor.setflags(write=False)
            object.__setattr__(self, nome, vetor)

    @property
    def n_itens(self) -> int:
        return len(self.itens)

    def decodificar(self, candidato: ArrayLike) -> VetorBinario:
        """Converte uma seleção 0/1 em vetor booleano na ordem dos itens."""
        bits = np.asarray(candidato)
        if bits.shape != (self.n_itens,):
            raise ValueError(f"A seleção deve ser um vetor com {self.n_itens} posições.")
        if bits.dtype.kind == "b":
            return bits
        if bits.dtype.kind not in "iuf" or not np.all((bits == 0) | (bits == 1)):
            raise ValueError("Cada posição da seleção deve ser 0 ou 1.")
        return bits.astype(np.bool_)

    def avaliar(self, solucao: ArrayLike) -> Avaliacao:
        """Retorna o valor bruto e o excesso em cada recurso, sem penalização."""
        bits = self.decodificar(solucao)
        peso = int(self._pesos @ bits)
        volume = int(self._volumes @ bits)
        return Avaliacao(
            valor=int(self._valores @ bits),
            peso=peso,
            volume=volume,
            excesso_peso=max(0, peso - self.capacidade_peso),
            excesso_volume=max(0, volume - self.capacidade_volume),
        )

    def reparar(self, candidato: ArrayLike) -> VetorBinario:
        """Devolve uma cópia viável da seleção, removendo itens se necessário."""
        return self.reparar_com_status(candidato)[0]

    def reparar_com_status(self, candidato: ArrayLike) -> tuple[VetorBinario, bool]:
        """Repara a seleção e indica sua viabilidade antes do reparo."""
        bits = self.decodificar(candidato).copy()
        excesso_peso = int(self._pesos @ bits) - self.capacidade_peso
        excesso_volume = int(self._volumes @ bits) - self.capacidade_volume
        if excesso_peso <= 0 and excesso_volume <= 0:
            return bits, True

        selecionados = self._ordem_remocao[bits[self._ordem_remocao]]
        # Corta o menor prefixo da ordem de remoção que libera os dois excessos.
        cortes = [
            np.searchsorted(np.cumsum(medidas[selecionados]), excesso) + 1
            for medidas, excesso in ((self._pesos, excesso_peso), (self._volumes, excesso_volume))
            if excesso > 0
        ]
        bits[selecionados[:max(cortes)]] = False
        return bits, False


def referencia_exata(instancia: Instancia) -> VetorBinario:
    """Resolve a referência por programação dinâmica nas duas capacidades inteiras."""
    melhores = np.zeros(
        (instancia.capacidade_peso + 1, instancia.capacidade_volume + 1), dtype=np.int64,
    )
    decisoes_por_item = []
    for item in instancia.itens:
        com_item = melhores[:-item.peso, :-item.volume] + item.valor
        sem_item = melhores[item.peso:, item.volume:]
        tomar_item = com_item > sem_item
        np.copyto(sem_item, com_item, where=tomar_item)
        decisoes_por_item.append(tomar_item)

    solucao = np.zeros(instancia.n_itens, dtype=np.bool_)
    peso_restante = instancia.capacidade_peso
    volume_restante = instancia.capacidade_volume
    for indice in reversed(range(instancia.n_itens)):
        item = instancia.itens[indice]
        peso_anterior = peso_restante - item.peso
        volume_anterior = volume_restante - item.volume
        if (
            peso_anterior >= 0
            and volume_anterior >= 0
            and decisoes_por_item[indice][peso_anterior, volume_anterior]
        ):
            solucao[indice] = True
            peso_restante = peso_anterior
            volume_restante = volume_anterior
    return solucao


# Faixas inteiras inclusivas de peso (100 g), volume (100 mL) e utilidade (pontos).
_PERFIS_EXPEDICAO = (
    ("primeiros socorros", (2, 8), (3, 9), (10, 35)),
    ("reservatório de água", (9, 20), (7, 13), (12, 33)),
    ("ferramenta", (9, 32), (3, 11), (12, 50)),
    ("ração", (4, 16), (8, 17), (10, 38)),
    ("abrigo", (5, 18), (20, 45), (18, 58)),
    ("iluminação", (2, 12), (4, 16), (9, 32)),
)


def _expedicao(n_itens: int, semente: int) -> Instancia:
    rng = np.random.Generator(np.random.PCG64(semente))
    itens = []
    for indice in range(n_itens):
        tipo, *faixas = _PERFIS_EXPEDICAO[indice % len(_PERFIS_EXPEDICAO)]
        peso, volume, valor = (int(rng.integers(minimo, maximo + 1)) for minimo, maximo in faixas)
        itens.append(Item(f"{tipo}-{indice + 1:02}", peso, volume, valor, tipo))

    return Instancia(
        nome=f"expedicao_{n_itens}",
        itens=tuple(itens),
        capacidade_peso=3 * sum(item.peso for item in itens) // 10,
        capacidade_volume=3 * sum(item.volume for item in itens) // 10,
        semente=semente,
    )


def instancias() -> tuple[Instancia, ...]:
    """Retorna a instância de verificação e os dois cenários sintéticos fixos."""
    controlada = Instancia(
        nome="controlada",
        itens=(
            Item("A", 4, 2, 6, "ferramenta"),
            Item("B", 2, 4, 6, "ração"),
            Item("C", 4, 4, 9, "primeiros socorros"),
            Item("D", 3, 1, 5, "iluminação"),
            Item("E", 1, 3, 5, "abrigo"),
        ),
        capacidade_peso=6,
        capacidade_volume=6,
    )
    return controlada, _expedicao(30, 20260230), _expedicao(70, 20260270)
