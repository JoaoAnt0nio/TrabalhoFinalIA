"""Executa o protocolo comparativo e exporta soluções, métricas e convergência."""

import argparse
import csv
import gzip
import io
import json
import platform
from pathlib import Path
from time import perf_counter

import matplotlib
import numpy as np

from .algoritmos import METODOS, PARAMETROS
from .mochila import VERSAO_INSTANCIAS, instancias, referencia_exata


ORCAMENTO = 3_000
SEMENTES = tuple(range(3100, 3110))
RAIZ = Path(__file__).resolve().parents[2]


def escrever_csv(caminho, linhas):
    with caminho.open("w", encoding="utf-8", newline="") as arquivo:
        escritor = csv.DictWriter(arquivo, fieldnames=list(linhas[0]))
        escritor.writeheader()
        escritor.writerows(linhas)


def codificar(solucao):
    return "".join(str(int(bit)) for bit in solucao)


def nome_cpu():
    info = Path("/proc/cpuinfo")
    if info.exists():
        for linha in info.read_text(encoding="utf-8").splitlines():
            if linha.split(":", 1)[0].strip() == "model name":
                return linha.split(":", 1)[1].strip()
    return platform.processor() or platform.machine()


def gerar_grafico(grupos, referencias, caminho):
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FixedLocator, ScalarFormatter

    estilos = {
        "AG": ("#155D9A", "-"),
        "PSO": ("#B65216", "--"),
        "CLONALG": ("#087D69", "-."),
    }
    figura, eixos = plt.subplots(3, 1, figsize=(8.2, 7.6), sharex=True)
    figura.subplots_adjust(left=0.12, right=0.97, top=0.84, bottom=0.09, hspace=0.5)
    figura.suptitle("Convergência na mochila 0/1", y=0.975, fontsize=16, weight="bold")
    figura.supxlabel("Avaliações acumuladas da função objetivo (escala logarítmica)", fontsize=10)
    figura.supylabel("Melhor valor acumulado (% do ótimo)", fontsize=10)
    avaliacoes = np.arange(1, ORCAMENTO + 1)
    legenda = [Line2D([0], [0], color=cor, linestyle=estilo, label=nome)
               for nome, (cor, estilo) in estilos.items()]
    legenda.append(Line2D([0], [0], color="#69737B", linestyle=":", label="Ótimo exato"))
    figura.legend(handles=legenda, loc="upper center", bbox_to_anchor=(0.5, 0.925),
                  ncol=4, frameon=False, fontsize=10)

    for eixo, (nome, otimo) in zip(eixos, referencias.items(), strict=True):
        minimo = 100
        for metodo, (cor, estilo) in estilos.items():
            valores = np.stack(grupos[nome, metodo]) * (100 / otimo)
            inferior, mediana, superior = np.percentile(valores, (25, 50, 75), axis=0)
            minimo = min(minimo, inferior.min())
            eixo.fill_between(avaliacoes, inferior, superior, color=cor, alpha=0.13, linewidth=0)
            eixo.plot(avaliacoes, mediana, color=cor, linestyle=estilo, linewidth=1.65)
        eixo.axhline(100, color="#69737B", linestyle=":", linewidth=1, zorder=0)
        titulo = nome.replace("expedicao_", "expedição de ").capitalize()
        eixo.set_title(titulo, loc="left", fontsize=11, weight="bold")
        eixo.set_xscale("log")
        eixo.set_xlim(1, ORCAMENTO)
        eixo.set_ylim(max(0, np.floor(minimo / 10) * 10 - 2), 102)
        eixo.grid(axis="both", which="major", color="#DFE5E8", linewidth=0.6)
        eixo.spines[["top", "right"]].set_visible(False)
    eixos[-1].xaxis.set_major_locator(FixedLocator((1, 10, 40, 100, 300, 1000, ORCAMENTO)))
    eixos[-1].xaxis.set_major_formatter(ScalarFormatter())
    figura.savefig(caminho, dpi=210)
    plt.close(figura)


def executar(saida):
    tabelas = saida / "tabelas"
    figuras = saida / "figuras"
    tabelas.mkdir(parents=True, exist_ok=True)
    figuras.mkdir(parents=True, exist_ok=True)
    problemas = instancias()
    protocolo = {
        "orcamento": ORCAMENTO,
        "sementes_execucao": SEMENTES,
        "versao_instancias": VERSAO_INSTANCIAS,
        "parametros": PARAMETROS,
        "instancias": [
            {
                "nome": problema.nome,
                "n_itens": problema.n_itens,
                "capacidade_peso": problema.capacidade_peso,
                "capacidade_volume": problema.capacidade_volume,
                "semente_instancia": problema.semente,
            }
            for problema in problemas
        ],
        "ambiente": {
            "cpu": nome_cpu(),
            "sistema": platform.platform(),
            "python": platform.python_version(),
            "numpy": np.__version__,
            "matplotlib": matplotlib.__version__,
        },
    }
    (tabelas / "mochila_protocolo.json").write_text(
        json.dumps(protocolo, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    catalogo = []
    referencias = {}
    linhas_referencia = []
    for problema in problemas:
        for indice, item in enumerate(problema.itens, start=1):
            catalogo.append({"instancia": problema.nome, "indice": indice,
                             "item": item.nome, "tipo": item.tipo, "peso": item.peso,
                             "volume": item.volume, "valor": item.valor})
        solucao = referencia_exata(problema)
        avaliacao = problema.avaliar(solucao)
        if not avaliacao.viavel or avaliacao.valor <= 0:
            raise RuntimeError(f"Referência inválida para {problema.nome}")
        referencias[problema.nome] = avaliacao.valor
        linhas_referencia.append({"instancia": problema.nome, "valor_otimo": avaliacao.valor,
                                  "peso": avaliacao.peso, "volume": avaliacao.volume,
                                  "solucao_bits": codificar(solucao)})

    execucoes = []
    resumo = []
    historicos = {}
    for problema in problemas:
        otimo = referencias[problema.nome]
        por_metodo = {metodo: [] for metodo in METODOS}
        # A rotação alterna a ordem de execução sem alterar as sementes de busca.
        metodos = list(METODOS)
        for rodada, semente in enumerate(SEMENTES):
            inicio = rodada % len(metodos)
            for metodo in metodos[inicio:] + metodos[:inicio]:
                comeco = perf_counter()
                resultado = METODOS[metodo](problema, ORCAMENTO, semente)
                segundos = perf_counter() - comeco
                avaliacao = resultado.avaliacao
                if resultado.avaliacoes != ORCAMENTO or avaliacao.valor > otimo:
                    raise RuntimeError(f"Resultado inconsistente de {metodo} em {problema.nome}")
                pontos_otimos = np.flatnonzero(resultado.historico == otimo)
                execucao = {
                    "instancia": problema.nome,
                    "metodo": metodo,
                    "semente": semente,
                    "valor": avaliacao.valor,
                    "peso": avaliacao.peso,
                    "volume": avaliacao.volume,
                    "viavel": int(avaliacao.viavel),
                    "candidatos_brutos_inviaveis": resultado.candidatos_inviaveis,
                    "avaliacoes": resultado.avaliacoes,
                    "tempo_s": round(segundos, 6),
                    "gap_otimo_pct": round(100 * (otimo - avaliacao.valor) / otimo, 6),
                    "primeira_avaliacao_no_otimo": int(pontos_otimos[0] + 1) if pontos_otimos.size else "",
                    "solucao_bits": codificar(resultado.solucao),
                }
                execucoes.append(execucao)
                por_metodo[metodo].append(execucao)
                historicos.setdefault((problema.nome, metodo), []).append(resultado.historico)

        for metodo, linhas in por_metodo.items():
            valores = [linha["valor"] for linha in linhas]
            n_otimos = sum(linha["viavel"] and linha["valor"] == otimo for linha in linhas)
            resumo.append({
                "instancia": problema.nome,
                "metodo": metodo,
                "execucoes": len(linhas),
                "valor_otimo": otimo,
                "melhor_valor": max(valores),
                "valor_medio": round(float(np.mean(valores)), 6),
                "desvio_padrao_amostral": round(float(np.std(valores, ddof=1)), 6),
                "viabilidade_final_pct": 100 * sum(linha["viavel"] for linha in linhas) / len(linhas),
                "candidatos_brutos_inviaveis_pct": round(
                    100 * sum(linha["candidatos_brutos_inviaveis"] for linha in linhas)
                    / (ORCAMENTO * len(linhas)), 6
                ),
                "otimos_encontrados": n_otimos,
                "gap_medio_pct": round(float(np.mean([linha["gap_otimo_pct"] for linha in linhas])), 6),
                "tempo_medio_s": round(float(np.mean([linha["tempo_s"] for linha in linhas])), 6),
                "avaliacoes_por_execucao": ORCAMENTO,
            })
        print(f"{problema.nome}: ótimo {otimo}, {len(SEMENTES) * len(METODOS)} execuções concluídas.", flush=True)

    escrever_csv(tabelas / "mochila_itens.csv", catalogo)
    escrever_csv(tabelas / "mochila_referencia_exata.csv", linhas_referencia)
    escrever_csv(tabelas / "mochila_execucoes.csv", execucoes)
    escrever_csv(tabelas / "mochila_resumo.csv", resumo)
    with (tabelas / "mochila_convergencia.csv.gz").open("wb") as bruto:
        with gzip.GzipFile(filename="", fileobj=bruto, mode="wb", mtime=0) as compactado:
            with io.TextIOWrapper(compactado, encoding="utf-8", newline="") as arquivo:
                escritor = csv.writer(arquivo)
                escritor.writerow(("instancia", "metodo", "semente", "avaliacao", "melhor_valor"))
                for (nome, metodo), curvas in historicos.items():
                    for semente, curva in zip(SEMENTES, curvas, strict=True):
                        escritor.writerows((nome, metodo, semente, indice, valor)
                                           for indice, valor in enumerate(curva, start=1))
    gerar_grafico(historicos, referencias, figuras / "mochila_convergencia.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--saida", type=Path, default=RAIZ / "resultados",
                        help="diretório de saída das tabelas e figuras")
    executar(parser.parse_args().saida)


if __name__ == "__main__":
    main()
