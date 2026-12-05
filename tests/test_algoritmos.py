"""Verificações do protocolo comum das três meta-heurísticas."""

from unittest import TestCase
from unittest.mock import patch

import numpy as np

from codigo.otimizacao.algoritmos import METODOS
from codigo.otimizacao.mochila import Instancia, instancias


class TestAlgoritmos(TestCase):
    def test_orcamento_viabilidade_e_convergencia_por_avaliacao(self):
        instancia = instancias()[0]
        for metodo, executar in METODOS.items():
            for orcamento in (1, 17, 40, 103):
                with self.subTest(metodo=metodo, orcamento=orcamento):
                    avaliacoes = []
                    estados_antes_do_reparo = []
                    avaliar_original = Instancia.avaliar
                    reparar_original = Instancia.reparar_com_status

                    def avaliar(objeto, solucao):
                        avaliacao = avaliar_original(objeto, solucao)
                        avaliacoes.append(avaliacao)
                        return avaliacao

                    def reparar(objeto, candidato):
                        solucao, viavel_antes = reparar_original(objeto, candidato)
                        estados_antes_do_reparo.append(viavel_antes)
                        return solucao, viavel_antes

                    with (
                        patch.object(Instancia, "avaliar", autospec=True, side_effect=avaliar),
                        patch.object(
                            Instancia, "reparar_com_status", autospec=True, side_effect=reparar
                        ),
                    ):
                        resultado = executar(instancia, orcamento, 3100)

                    self.assertEqual(len(avaliacoes), orcamento)
                    self.assertEqual(len(estados_antes_do_reparo), orcamento)
                    self.assertEqual(resultado.avaliacoes, orcamento)
                    self.assertTrue(all(avaliacao.viavel for avaliacao in avaliacoes))
                    self.assertEqual(
                        resultado.candidatos_inviaveis,
                        estados_antes_do_reparo.count(False),
                    )
                    np.testing.assert_array_equal(
                        resultado.historico,
                        np.maximum.accumulate([avaliacao.valor for avaliacao in avaliacoes]),
                    )
                    self.assertEqual(resultado.avaliacao.valor, resultado.historico[-1])
                    self.assertEqual(resultado.avaliacao, instancia.avaliar(resultado.solucao))
                    self.assertEqual(resultado.solucao.dtype, np.dtype(bool))

    def test_semente_reproduz_historico_e_solucao(self):
        instancia = instancias()[1]
        for metodo, executar in METODOS.items():
            with self.subTest(metodo=metodo):
                primeira = executar(instancia, 105, 3101)
                segunda = executar(instancia, 105, 3101)
                np.testing.assert_array_equal(primeira.solucao, segunda.solucao)
                np.testing.assert_array_equal(primeira.historico, segunda.historico)
                self.assertEqual(primeira.candidatos_inviaveis, segunda.candidatos_inviaveis)
