"""Monta o relatório técnico usando as tabelas e figuras do repositório."""

import csv
import json
from pathlib import Path

import reportlab
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle,
)


PASTA = Path(__file__).resolve().parent
RESULTADOS = PASTA.parent / "resultados"
AZUL = colors.HexColor("#173349")
VERDE = colors.HexColor("#17685D")
TEXTO = colors.HexColor("#26343F")
CINZA = colors.HexColor("#52626D")
LINHA = colors.HexColor("#DCE5E9")
CLARO = colors.HexColor("#F1F6F7")
LARGURA = A4[0] - 112


def ler_tabela(nome):
    with (RESULTADOS / "tabelas" / nome).open(encoding="utf-8", newline="") as arquivo:
        return list(csv.DictReader(arquivo))


def numero(valor, casas=4):
    return f"{float(valor):.{casas}f}".replace(".", ",")


class Relatorio:
    def __init__(self):
        fontes = Path(reportlab.__file__).parent / "fonts"
        for nome, arquivo in (("Vera", "Vera.ttf"), ("VeraBold", "VeraBd.ttf"),
                              ("VeraItalic", "VeraIt.ttf"), ("VeraBoldItalic", "VeraBI.ttf")):
            pdfmetrics.registerFont(TTFont(nome, str(fontes / arquivo)))
        pdfmetrics.registerFontFamily("Vera", normal="Vera", bold="VeraBold",
                                      italic="VeraItalic", boldItalic="VeraBoldItalic")
        self.elementos = []
        corpo = ParagraphStyle("Corpo", fontName="Vera", fontSize=10.35, leading=14.35,
                               textColor=TEXTO, spaceAfter=7)
        self.estilos = {
            "corpo": corpo,
            "categoria": ParagraphStyle("Categoria", parent=corpo, fontName="VeraBold",
                                        fontSize=9, leading=14, textColor=VERDE, spaceAfter=7),
            "titulo": ParagraphStyle("Título", parent=corpo, fontName="VeraBold",
                                     fontSize=24, leading=28, textColor=AZUL, spaceAfter=12),
            "capa": ParagraphStyle("Capa", parent=corpo, fontName="VeraBold",
                                   fontSize=29, leading=32, textColor=AZUL, spaceAfter=11),
            "subtitulo": ParagraphStyle("Subtítulo", parent=corpo, fontSize=13,
                                        leading=19, textColor=CINZA, spaceAfter=15),
            "secao": ParagraphStyle("Seção", parent=corpo, fontName="VeraBold",
                                    fontSize=13, leading=18, textColor=AZUL,
                                    spaceBefore=9, spaceAfter=5),
            "nota": ParagraphStyle("Nota", parent=corpo, fontSize=8.5, leading=12,
                                   textColor=CINZA, spaceBefore=6, spaceAfter=8),
            "celula": ParagraphStyle("Célula", parent=corpo, fontSize=8.45, leading=11,
                                     spaceAfter=0),
            "centrada": ParagraphStyle("Célula centrada", parent=corpo, fontSize=8.45,
                                       leading=11, spaceAfter=0, alignment=TA_CENTER),
            "cabecalho": ParagraphStyle("Cabeçalho", parent=corpo, fontName="VeraBold",
                                        textColor=colors.white, fontSize=8.25, leading=11,
                                        spaceAfter=0, alignment=TA_CENTER),
            "formula": ParagraphStyle("Fórmula", parent=corpo, fontSize=11.2, leading=19,
                                      backColor=CLARO, borderPadding=9, leftIndent=9,
                                      rightIndent=9, spaceBefore=5, spaceAfter=12),
        }

    def texto(self, texto, estilo="corpo"):
        self.elementos.append(Paragraph(texto, self.estilos[estilo]))

    def secao(self, texto):
        self.texto(texto, "secao")

    def pagina(self, categoria, titulo):
        self.elementos.append(PageBreak())
        self.texto(categoria, "categoria")
        self.texto(titulo, "titulo")

    def tabela(self, cabecalhos, linhas, larguras, legenda):
        dados = [[Paragraph(str(c), self.estilos["cabecalho"]) for c in cabecalhos]]
        dados.extend([
            [Paragraph(str(c), self.estilos["celula" if i == 0 else "centrada"])
             for i, c in enumerate(linha)] for linha in linhas
        ])
        tabela = Table(dados, colWidths=larguras, hAlign="LEFT", repeatRows=1)
        tabela.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), AZUL),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [CLARO, colors.white]),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("TOPPADDING", (0, 0), (-1, -1), 4),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ("LINEBELOW", (0, -1), (-1, -1), 0.6, LINHA),
        ]))
        self.elementos.append(tabela)
        self.texto(legenda, "nota")

    def figura(self, nome, largura, legenda):
        figura = Image(str(RESULTADOS / "figuras" / nome),
                       width=largura, height=largura, kind="proportional")
        figura.hAlign = "CENTER"
        self.elementos.append(Spacer(1, 4))
        self.elementos.append(figura)
        self.texto(legenda, "nota")

    def salvar(self):
        def rodape(pagina, documento):
            pagina.setStrokeColor(LINHA)
            pagina.line(56, 54, A4[0] - 56, 54)
            pagina.setFillColor(CINZA)
            pagina.setFont("Vera", 8)
            pagina.drawString(56, 38, "Inteligência Artificial  /  CEFET-MG, Campus Divinópolis")
            pagina.drawRightString(A4[0] - 56, 38, str(documento.page))

        documento = SimpleDocTemplate(
            str(PASTA / "relatorio.pdf"), pagesize=A4, leftMargin=50, rightMargin=50,
            topMargin=46, bottomMargin=67, title="Trabalho 2 de Inteligência Artificial",
            author="Humberto e João Antônio",
        )
        documento.build(self.elementos, onFirstPage=rodape, onLaterPages=rodape)


def introducao(relatorio):
    r = relatorio
    r.texto("ENGENHARIA DE COMPUTAÇÃO  /  2026.2", "categoria")
    r.texto("Trabalho 2 de<br/>Inteligência Artificial", "capa")
    r.texto("Aprendizado supervisionado e otimização da mochila 0/1", "subtitulo")
    r.texto("<b>Integrantes</b> Humberto e João Antônio<br/>"
            "<b>Disciplina</b> G05IART0.02 · Prof. Tiago Alves de Oliveira")
    r.secao("1. Introdução")
    r.texto("Este trabalho reúne dois experimentos. O primeiro compara cinco classificadores "
            "em uma base desbalanceada de registros de AVC. O segundo compara Algoritmo "
            "Genético, PSO binário e CLONALG na seleção de itens de expedição, com limites "
            "simultâneos de peso e volume. A Parte 1 usa partições fixas para todos os "
            "modelos. A Parte 2 iguala o orçamento de avaliações e mede a distância ao ótimo.")
    r.secao("2. Base de AVC e análise exploratória")
    r.texto("O <i>Stroke Prediction Dataset</i>, disponibilizado por Federico Soriano no Kaggle "
            "[2], contém 5.110 registros, 10 preditores, um identificador e o alvo binário "
            "<i>stroke</i>. Há 249 registros positivos (4,87%) e 4.861 negativos (95,13%). "
            "O curador informa que a fonte da coleta é privada e indica uso educacional [3]. "
            "O desbalanceamento, a mistura de tipos de atributos e os dados ausentes "
            "motivaram seu uso no exercício.")
    r.figura("eda_target_distribution.png", 280,
             "Figura 1. Distribuição das classes na base original. O eixo vertical conta registros e "
             "o eixo horizontal indica a classe observada.")
    r.texto("A base reúne variáveis numéricas, binárias e categóricas. Há 201 IMCs ausentes "
            "(3,93%) e 1.544 registros de tabagismo <i>Unknown</i> (30,22%). Nos grupos sem e "
            "com AVC, as medianas são 43 e 71 anos de idade, 28,0 e 29,7 de IMC e 91,47 e "
            "105,22 de glicose, respectivamente. A proporção de AVC na amostra é de "
            "13,25% entre registros com hipertensão e de 3,97% nos demais.")


def classificacao(relatorio, cv):
    r = relatorio
    r.pagina("PARTE 1  /  MÉTODO", "Pré-processamento e validação")
    r.secao("2.1 Particionamento")
    r.texto("O particionamento estratificado com semente 42 produziu 4.088 amostras de treino "
            "(199 positivas) e 1.022 de teste (50 positivas). O treino passou por "
            "<i>StratifiedKFold</i> com cinco folds embaralhados, também com semente 42. "
            "As 25 configurações de modelos usaram as mesmas partições. A seleção por família "
            "usou F1 macro em validação cruzada, com a média de ROC-AUC multiplicada por "
            "0,0001 como contribuição de desempate aproximado. Cada configuração vencedora "
            "foi treinada no conjunto de treino completo e avaliada no teste reservado.")
    r.secao("2.2 Transformações")
    r.texto("A EDA verificou zero registros duplicados, inclusive após desconsiderar <i>id</i>. "
            "Foram mantidos todos os registros e valores extremos, como o IMC máximo de 97,6. "
            "O identificador foi removido. O IMC ausente foi imputado pela mediana dentro "
            "da mesma etapa numérica aplicada à idade e à glicose, seguida de padronização. "
            "Hipertensão e cardiopatia mantiveram o código binário original. Estado civil, "
            "residência, sexo, ocupação e tabagismo passaram por codificação <i>one-hot</i>, "
            "preservando <i>Unknown</i> como categoria e lidando com categorias inéditas.")
    r.texto("O <i>ColumnTransformer</i> pertence ao <i>Pipeline</i> de cada classificador. Em cada "
            "fold, mediana, parâmetros da escala e categorias foram ajustados no treino do "
            "fold. As matrizes processadas foram exportadas para inspeção e a avaliação "
            "dos classificadores partiu dos dados brutos.")
    r.secao("2.3 Métodos e hiperparâmetros")
    grade = [
        ("Árvore de Decisão", "Profundidades 3, 5, 8 e 10; Gini e entropia."),
        ("KNN", "k de 3, 5, 7 e 11; pesos uniformes ou por distância."),
        ("SVM", "Núcleos linear, RBF e polinomial de grau 2; C de 0,5 a 5."),
        ("Random Forest", "50, 100 ou 200 árvores; profundidades 5, 8 ou 12."),
        ("AdaBoost", "50, 100 ou 200 estimadores; taxas 0,1, 0,5 ou 1; árvores de profundidade 1 ou 2."),
    ]
    linhas = [[nome, exploracao, linha["melhor_configuracao"]]
              for (nome, exploracao), linha in zip(grade, cv)]
    r.tabela(["Modelo", "Faixas investigadas", "Escolha em validação cruzada"], linhas,
             [101, 183, LARGURA - 284], "Tabela 1. Grade com cinco configurações por família. "
             "“balanced” indica ponderação de classes.")
    r.texto("A floresta agrega probabilidades de árvores treinadas em amostras <i>bootstrap</i> "
            "e usa subconjuntos aleatórios de atributos nas divisões. O AdaBoost ajusta árvores "
            "rasas em sequência, dá maior peso aos erros para o próximo ajuste e agrega "
            "os estimadores por votação ponderada.")


def resultados_classificacao(relatorio, cv):
    r = relatorio
    r.pagina("PARTE 1  /  RESULTADOS", "Desempenho dos classificadores")
    metricas = ["acuracia", "precisao_macro", "revocacao_macro", "f1_macro", "roc_auc"]
    rotulos = ["Modelo", "Acurácia", "Precisão<br/>macro", "Revocação<br/>macro",
               "F1 macro", "ROC-AUC"]
    larguras = [103] + [(LARGURA - 103) / 5] * 5
    r.tabela(rotulos, [[linha["modelo"]] + [linha[f"cv_{m}"].replace(".", ",") for m in metricas]
                       for linha in cv], larguras,
             "Tabela 2. Validação cruzada no treino. Média ± desvio-padrão entre cinco folds.")
    r.tabela(rotulos, [[linha["modelo"]] + [numero(linha[f"teste_{m}"]) for m in metricas]
                       for linha in cv], larguras,
             "Tabela 3. Desempenho no teste reservado. ROC-AUC da SVM usa o escore de decisão.")
    campos = ("verdadeiros_negativos", "falsos_positivos", "falsos_negativos", "verdadeiros_positivos")
    r.tabela(["Modelo", "VN", "FP", "FN", "VP"],
             [[linha["modelo"]] + [linha[campo] for campo in campos] for linha in cv],
             [143] + [(LARGURA - 143) / 4] * 4,
             "Tabela 4. Matrizes de confusão do teste em contagens. Cada linha do quadro resume "
             "uma matriz [[VN, FP], [FN, VP]].")
    r.texto("A Random Forest liderou o F1 macro (0,5663) e a revocação macro (0,7348) no teste, "
            "com 33 dos 50 AVCs identificados e 185 falsos positivos. Superou a árvore nas cinco "
            "métricas reportadas. O AdaBoost atingiu a maior ROC-AUC (0,8282), acima da árvore "
            "(0,6501), e acertou apenas um positivo. Sua acurácia de 95,01% ficou abaixo dos "
            "95,11% obtidos ao prever sempre a classe sem AVC. Na árvore, o primeiro corte ocorre "
            "na idade padronizada de 0,18, cerca de 47 anos.")
    r.texto("Após escalonamento, na SVM RBF (C=5) o F1 macro em validação subiu de 0,5123 "
            "para 0,5365 e a ROC-AUC caiu de 0,8369 para 0,7637. No KNN com pesos uniformes, "
            "o F1 macro caiu de 0,5247 para 0,5052 (k=3) e de 0,5070 para 0,4916 (k=5).")


def formulacao(relatorio, protocolo, referencias):
    r = relatorio
    r.pagina("PARTE 2  /  FORMULAÇÃO", "Mochila 0/1 com peso e volume")
    r.texto("<b>Tema 2 do Apêndice A.</b> Problema da Mochila (0/1 ou fracionária) com múltiplos "
            "tipos de itens e limite de peso/volume [1]. A variante adotada é 0/1. Um catálogo "
            "de n itens contém uma unidade de cada item, e o vetor candidato x registra se "
            "essa unidade foi selecionada.")
    r.secao("3.1 Variáveis e objetivo comum")
    r.texto("Maximizar &nbsp; f(x) = ∑<sub>i=1</sub><sup>n</sup> a<sub>i</sub>x<sub>i</sub><br/>"
            "Sujeito a &nbsp; ∑<sub>i=1</sub><sup>n</sup> p<sub>i</sub>x<sub>i</sub> ≤ P "
            "&nbsp;e&nbsp; ∑<sub>i=1</sub><sup>n</sup> v<sub>i</sub>x<sub>i</sub> ≤ V<br/>"
            "x<sub>i</sub> vale 0 ou 1, para i de 1 a n.", "formula")
    r.texto("Cada item tem valor a<sub>i</sub> em pontos de utilidade, peso p<sub>i</sub> "
            "em unidades de 100 g e volume v<sub>i</sub> em unidades de 100 mL. P e V são "
            "os limites nas respectivas unidades. O avaliador retorna o valor bruto, os totais "
            "dos dois recursos e cada excesso em relação ao limite. A solução é viável quando "
            "os dois excessos são zero.")
    r.secao("3.2 Instâncias")
    instancias = protocolo["instancias"]
    r.tabela(["Instância", "Itens", "Limite P", "Limite V", "Semente", "Ótimo"],
             [[i["nome"].replace("_", " "), i["n_itens"], i["capacidade_peso"],
               i["capacidade_volume"], i["semente_instancia"] or "Manual", ref["valor_otimo"]]
              for i, ref in zip(instancias, referencias)],
             [118, 58, 62, 62, 104, LARGURA - 404],
             "Tabela 5. Catálogos versão 1. Peso em 100 g, volume em 100 mL e ótimo em pontos.")
    r.texto("As expedições usam catálogos sintéticos de primeiros socorros, reservatórios "
            "de água, ferramentas, rações, abrigos e iluminação. Cada tipo tem faixas próprias "
            "de peso, volume e utilidade. Cada capacidade vale 30% do total bruto do catálogo, "
            "arredondado para baixo. Retirar qualquer uma das restrições aumenta o ótimo "
            "das três instâncias.")
    r.secao("3.3 Reparo e verificação")
    r.texto("Quando um vetor excede pelo menos um limite, o reparo remove itens selecionados "
            "em ordem crescente de a<sub>i</sub> / (p<sub>i</sub>/P + v<sub>i</sub>/V). Empates "
            "seguem a ordem do catálogo. A remoção para quando ambos os limites são atendidos. "
            "O valor é calculado sobre o vetor reparado.")
    r.texto("Na instância de cinco itens, A+B vale 12 e usa 6/6 dos recursos. A+C vale 15, "
            "usa peso 8 e volume 6 e viola o limite de peso. O reparo remove A, deixando C, "
            "que vale 9 e usa peso 4 e volume 4. A enumeração dos 32 vetores confirma o ótimo 12.")


def metodos(relatorio):
    r = relatorio
    r.pagina("PARTE 2  /  IMPLEMENTAÇÃO", "AG, PSO binário e CLONALG")
    r.texto("As três implementações começam com 40 vetores cujos bits são amostrados "
            "independentemente de Bernoulli(0,5). O tamanho inicial comum provê a mesma "
            "quantidade de propostas antes dos operadores próprios de cada método. O "
            "melhor valor acumulado é atualizado a cada nova avaliação.")
    r.secao("4.1 Algoritmo Genético")
    r.texto("O AG usa torneio de três indivíduos sorteados com reposição [4]. Em cada filho há "
            "90% de probabilidade de combinar dois pais, com máscara uniforme para herdar "
            "cada bit. Nos demais casos, o filho parte de um único pai. Cada bit é invertido "
            "com probabilidade 1/n, o que representa uma inversão esperada por filho. A "
            "substituição é geracional com um indivíduo de elite preservado e até 39 novos "
            "indivíduos por geração. O torneio favorece soluções melhores e a elite mantém "
            "a melhor seleção entre gerações.")
    r.secao("4.2 Otimização por Enxame de Partículas")
    r.texto("No PSO binário [5], a posição é um vetor reparado de bits. Cada coordenada tem "
            "velocidade contínua u, inicializada uniformemente em [−1, 1]. A cada passo "
            "síncrono, são usados o melhor pessoal p e o melhor global g conhecidos no "
            "início do passo. Os sorteios r<sub>1</sub> e r<sub>2</sub> são uniformes "
            "independentes em [0, 1).")
    r.texto("u' = 0,7u + 1,5 r<sub>1</sub>(p − x) + 1,5 r<sub>2</sub>(g − x)<br/>"
            "Probabilidade de bit 1 = 1 / (1 + exp(−u'))", "formula")
    r.texto("O limite [−4, 4] reduz a saturação das probabilidades. A sigmoide permite uma "
            "decisão probabilística para cada item. O vetor amostrado é reparado e avaliado "
            "antes de atualizar a posição e as memórias. Os pesos cognitivo e social são "
            "iguais, e a inércia 0,7 atenua a influência de velocidades antigas.")
    r.secao("4.3 Seleção clonal")
    r.texto("Cada anticorpo é um vetor binário e sua afinidade é o valor da seleção viável "
            "[6]. Os dez mais bem classificados geram max(1, arredondar(8/r)), com r "
            "variando de 1 a 10. Assim, a clonagem concentra propostas nos melhores "
            "anticorpos. A taxa de inversão varia de 1/n até max(0,20, 1/n) e diminui "
            "linearmente com a afinidade relativa ao melhor indivíduo da população.")
    r.texto("Quando a hipermutação não sorteia inversões, força-se uma inversão aleatória. "
            "Após reparo e avaliação, pais e clones competem por afinidade. Quatro "
            "imigrantes aleatórios completam a população a cada ciclo completo, "
            "introduzindo novas regiões de busca.")
    r.texto("Os três métodos interrompem a produção de candidatos assim que atingem o "
            "orçamento. Candidatos novos entram na contagem mesmo quando o reparo "
            "reproduz um vetor já avaliado.")


def experimentos(relatorio, protocolo, resumo):
    r = relatorio
    r.pagina("PARTE 2  /  EXPERIMENTOS", "Comparação por avaliações")
    ambiente = protocolo["ambiente"]
    r.texto(f"Foram feitas <b>{len(resumo) * int(resumo[0]['execucoes'])} execuções</b> sequenciais "
            f"em Linux x86-64, Intel Core i5-11400H (2,70 GHz), Python "
            f"{ambiente['python']} e NumPy {ambiente['numpy']}. As dez sementes de "
            "busca foram 3100 a 3109, reutilizadas como blocos em cada método e instância. "
            "Cada execução usa seu próprio gerador. A ordem dos métodos alterna entre "
            "rodadas para reduzir efeitos da ordem de execução.")
    r.texto("O limite de 3.000 avaliações inclui a população inicial e todas as propostas novas, "
            "entre filhos, posições, clones e imigrantes. O tempo de parede inclui geração, "
            "reparo e avaliação. A taxa de viabilidade final usa as dez melhores soluções de "
            "cada grupo. A fração de propostas brutas inviáveis mede o uso do reparo.")
    r.secao("5.1 Referência e medidas")
    r.texto("A referência exata usa programação dinâmica. Para cada item e cada par de "
            "capacidades remanescentes, o algoritmo compara ignorar o item com somar seu "
            "valor ao melhor subconjunto anterior nas capacidades reduzidas. O retrocesso "
            "reconstrói uma seleção 0/1. O custo em tempo é O(nPV). Ela é calculada fora "
            "do orçamento de busca. O gap é 100 × (ótimo − valor) / ótimo.")
    r.tabela(["Instância", "Método", "Melhor<br/>(pts)", "Média ± DP<br/>(pts)",
              "Ótimos<br/>(de 10)", "Viáveis<br/>(%)", "Tempo<br/>médio (s)", "Avaliações"],
             [[linha["instancia"].replace("_", " "), linha["metodo"], linha["melhor_valor"],
               f"{numero(linha['valor_medio'], 1)} ± {numero(linha['desvio_padrao_amostral'], 2)}",
               linha["otimos_encontrados"], numero(linha["viabilidade_final_pct"], 0),
               numero(linha["tempo_medio_s"], 3), "3.000"] for linha in resumo],
             [76, 56, 45, 80, 52, 52, 58, LARGURA - 419],
             "Tabela 6. Qualidade, variabilidade, taxa de viabilidade, tempo e esforço por método. "
             "DP é o desvio-padrão amostral.")
    r.secao("5.2 Qualidade final")
    r.texto("Na instância controlada, todos os métodos atingiram 12 pontos em todas as "
            "execuções. Na expedição de 30 itens, os três atingiram o ótimo de 377 pelo "
            "menos uma vez. O PSO obteve a melhor média (376,8), o menor desvio-padrão "
            "(0,63) e nove acertos do ótimo. O AG e o CLONALG acertaram seis e quatro vezes.")
    r.texto("Na expedição de 70 itens, nenhuma das 30 buscas atingiu o ótimo de 867. O AG "
            "obteve 866 pontos no melhor caso, média de 862,5 e menor dispersão (DP 3,31). "
            "Seu gap médio foi 0,52%, ante 2,05% do CLONALG e 2,62% do PSO.")


def convergencia(relatorio, resumo):
    r = relatorio
    r.pagina("PARTE 2  /  DISCUSSÃO", "Convergência e viabilidade")
    r.figura("mochila_convergencia.png", 420,
             "Figura 2. Linhas indicam a mediana do melhor valor acumulado por avaliação. "
             "As faixas representam do 1º ao 3º quartil entre dez sementes. O valor é "
             "normalizado pelo ótimo exato de cada cenário.")
    r.texto("Na instância controlada, a mediana do primeiro acerto do ótimo foi de 26,5 "
            "avaliações para cada método, dentro da população inicial. Na expedição de "
            "30 itens, o PSO convergiu para uma mediana final de 100% do ótimo. Na expedição "
            "de 70 itens, a separação ao final do orçamento favoreceu o AG.")
    grande = {linha["metodo"]: linha for linha in resumo if linha["instancia"] == "expedicao_70"}
    ag = numero(grande["AG"]["candidatos_brutos_inviaveis_pct"], 1)
    pso = numero(grande["PSO"]["candidatos_brutos_inviaveis_pct"], 2)
    clonal = numero(grande["CLONALG"]["candidatos_brutos_inviaveis_pct"], 1)
    r.texto(f"Todas as soluções finais foram viáveis. Na maior instância, o reparo foi "
            f"necessário em {ag}% das propostas do AG, {pso}% do PSO e {clonal}% do CLONALG. "
            "O PSO amostra cada coordenada pela sigmoide sem levar em conta o consumo "
            "combinado de recursos. O alto uso do reparo indica que o operador de remoção "
            "influenciou grande parte das propostas avaliadas.")
    r.texto("O AG teve o maior tempo médio de busca nas três instâncias. O orçamento comum "
            "iguala avaliações, enquanto seleção, geração, reparo e processamento vetorial "
            "têm custos distintos. Os tempos são da implementação e do ambiente medidos.")


def conclusao(relatorio):
    r = relatorio
    r.pagina("SÍNTESE", "Conclusões e referências")
    r.secao("6. Conclusões")
    r.texto("A Random Forest apresentou o maior F1 macro entre os cinco classificadores "
            "no teste. A comparação com o AdaBoost mostrou que uma boa ordenação de "
            "escores e a acurácia global podem coexistir com baixa detecção da classe de "
            "interesse. A falta de informações sobre a coleta, o desbalanceamento e a "
            "ausência de validação externa limitam a interpretação. Uma extensão seria "
            "ajustar limiares apenas no treino e avaliar em uma base com coleta documentada.")
    r.texto("Na mochila, o PSO teve a melhor média e a maior frequência de ótimo no cenário "
            "de 30 itens. O AG produziu a melhor qualidade no cenário de 70 itens, com maior "
            "tempo médio. O reparo uniforme garantiu viabilidade e favoreceu itens de boa "
            "densidade por construção. Dez sementes medem variabilidade entre execuções, "
            "enquanto três instâncias e uma configuração por método limitam a generalização. "
            "Uma extensão seria variar as capacidades e comparar reparos, adotando o mesmo "
            "critério por cenário para os três métodos.")
    r.secao("Reprodução")
    r.texto("O README contém a instalação, a obtenção da base do Kaggle, os comandos separados "
            "para cada parte e a geração deste PDF. As tabelas da mochila registram "
            "parâmetros, sementes, vetores finais, tempos e o melhor valor acumulado em "
            "cada uma das 270.000 avaliações. Os testes cobrem solução conhecida, violação, "
            "reparo, orçamento e repetição com semente.")
    r.secao("Referências")
    fontes = [
        ("ALVES DE OLIVEIRA, T. Trabalho 2 - Aprendizado de Máquina e Computação Natural. "
         "CEFET-MG, Campus Divinópolis, 2026. Enunciado da disciplina.", ""),
        ("SORIANO, F. <i>Stroke Prediction Dataset</i>. Kaggle. "
         "Catálogo e arquivo de dados.", "https://www.kaggle.com/datasets/fedesoriano/stroke-prediction-dataset"),
        ("GIBSON, A. D. et al. Evidence of unreliable data and poor data provenance "
         "in clinical prediction model research and clinical practice. "
         "<i>BMC Medicine</i>, 24, 386, 2026.", "https://doi.org/10.1186/s12916-026-04981-y"),
        ("HOLLAND, J. H. <i>Adaptation in Natural and Artificial Systems</i>. MIT Press, 1992.",
         "https://doi.org/10.7551/mitpress/1090.001.0001"),
        ("KENNEDY, J.; EBERHART, R. C. A Discrete Binary Version of the Particle Swarm "
         "Algorithm. <i>IEEE SMC</i>, 1997.", "https://doi.org/10.1109/ICSMC.1997.637339"),
        ("DE CASTRO, L. N.; VON ZUBEN, F. J. Learning and Optimization Using the Clonal "
         "Selection Principle. <i>IEEE Transactions on Evolutionary Computation</i>, 6(3), "
         "239–251, 2002.", "https://doi.org/10.1109/TEVC.2002.1011539"),
    ]
    for indice, (referencia, url) in enumerate(fontes, start=1):
        link = f' <link href="{url}" color="#17685D">{url}</link>' if url else ""
        r.texto(f"[{indice}] {referencia}{link}", "nota")


def main():
    cv = ler_tabela("comparacao_melhores_modelos_cv_e_teste.csv")
    resumo = ler_tabela("mochila_resumo.csv")
    referencias = ler_tabela("mochila_referencia_exata.csv")
    protocolo = json.loads((RESULTADOS / "tabelas" / "mochila_protocolo.json").read_text(encoding="utf-8"))
    relatorio = Relatorio()
    introducao(relatorio)
    classificacao(relatorio, cv)
    resultados_classificacao(relatorio, cv)
    formulacao(relatorio, protocolo, referencias)
    metodos(relatorio)
    experimentos(relatorio, protocolo, resumo)
    convergencia(relatorio, resumo)
    conclusao(relatorio)
    relatorio.salvar()


if __name__ == "__main__":
    main()
