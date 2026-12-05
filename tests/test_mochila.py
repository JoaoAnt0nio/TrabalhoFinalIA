import itertools
import unittest

import numpy as np

from codigo.otimizacao.mochila import Instancia, Item, instancias, referencia_exata


class TestMochila(unittest.TestCase):
    def setUp(self):
        self.controlada = instancias()[0]

    def test_avaliacao_viavel_com_os_dois_limites_justos(self):
        resultado = self.controlada.avaliar([1, 1, 0, 0, 0])
        self.assertEqual((resultado.valor, resultado.peso, resultado.volume), (12, 6, 6))
        self.assertEqual((resultado.excesso_peso, resultado.excesso_volume), (0, 0))
        self.assertTrue(resultado.viavel)

    def test_avaliacao_registra_cada_violacao_e_valor_original(self):
        excesso_peso = self.controlada.avaliar([1, 0, 1, 0, 0])
        excesso_volume = self.controlada.avaliar([0, 1, 1, 0, 0])
        self.assertEqual((excesso_peso.excesso_peso, excesso_peso.excesso_volume), (2, 0))
        self.assertEqual((excesso_volume.excesso_peso, excesso_volume.excesso_volume), (0, 2))
        for resultado in (excesso_peso, excesso_volume):
            self.assertEqual(resultado.valor, 15)
            self.assertFalse(resultado.viavel)

    def test_decodificacao_valida_o_dominio_e_a_forma(self):
        np.testing.assert_array_equal(
            self.controlada.decodificar([1, 0, 0, 1, 0]), [True, False, False, True, False],
        )
        for candidato in ([0, 1], [1, 0, 0.5, 0, 1], [1, 0, 2, 1, 1], [[1, 1, 0, 1, 1]]):
            with self.subTest(candidato=candidato), self.assertRaises(ValueError):
                self.controlada.decodificar(candidato)

    def test_reparo_respeita_as_duas_capacidades_sem_mutar_candidato(self):
        candidato = np.ones(self.controlada.n_itens, dtype=np.bool_)
        reparado, viavel_antes = self.controlada.reparar_com_status(candidato)
        self.assertFalse(viavel_antes)
        np.testing.assert_array_equal(candidato, np.ones_like(candidato))
        np.testing.assert_array_equal(reparado, [False, False, False, True, True])
        resultado = self.controlada.avaliar(reparado)
        self.assertTrue(resultado.viavel)
        self.assertEqual((resultado.valor, resultado.peso, resultado.volume), (10, 4, 4))
        copia, viavel_antes = self.controlada.reparar_com_status(reparado)
        self.assertTrue(viavel_antes)
        self.assertFalse(np.shares_memory(copia, reparado))
        np.testing.assert_array_equal(copia, reparado)

    def test_referencia_exata_confere_com_enumeracao_completa(self):
        itens = self.controlada.itens + (Item("F", 1, 8, 100), Item("G", 8, 1, 100))
        instancia = Instancia("enumeracao", itens, 6, 6)
        valores_viaveis = []
        for bits in itertools.product((False, True), repeat=instancia.n_itens):
            selecao = [item for item, escolhido in zip(itens, bits, strict=True) if escolhido]
            if sum(item.peso for item in selecao) <= 6 and sum(item.volume for item in selecao) <= 6:
                valores_viaveis.append(sum(item.valor for item in selecao))

        solucao = referencia_exata(instancia)
        np.testing.assert_array_equal(solucao, [True, True, False, False, False, False, False])
        self.assertEqual(instancia.avaliar(solucao).valor, max(valores_viaveis))

    def test_gerador_reproduz_instancias_e_ambas_as_restricoes_sao_relevantes(self):
        cenarios = instancias()
        self.assertEqual(cenarios, instancias())
        self.assertEqual([cenario.n_itens for cenario in cenarios], [5, 30, 70])
        self.assertEqual([cenario.semente for cenario in cenarios], [None, 20260230, 20260270])

        for cenario in cenarios:
            with self.subTest(cenario=cenario.nome):
                otimo = cenario.avaliar(referencia_exata(cenario))
                self.assertTrue(otimo.viavel)
                totais = cenario.avaliar(np.ones(cenario.n_itens, dtype=np.bool_))
                sem_limite_peso = Instancia(cenario.nome, cenario.itens, totais.peso, cenario.capacidade_volume)
                sem_limite_volume = Instancia(cenario.nome, cenario.itens, cenario.capacidade_peso, totais.volume)
                for relaxada in (sem_limite_peso, sem_limite_volume):
                    self.assertGreater(relaxada.avaliar(referencia_exata(relaxada)).valor, otimo.valor)


if __name__ == "__main__":
    unittest.main()
