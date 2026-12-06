import math
import numpy as np
from PressaoDeVapor import EDEC

def funcao_objetivo(parametros, T_pseudoexp, P_pseudoexp, Tc, Pc, omega):

    # O 'minimize' passa os parâmetros como uma lista/array no primeiro argumento
    c1, c2, c3 = parametros
    objeto_ede = EDEC(Tc, Pc, omega)
    
    erros_quadraticos = []

    # Varre todos os pontos calculando o erro para a combinação atual de c1, c2, c3
    for T_i, P_i in zip(T_pseudoexp, P_pseudoexp):
        try:
            P_calc = objeto_ede.mathiascopeman(T_i, c1, c2, c3)
            
            if math.isnan(P_calc) or P_calc <= 0:
                return print("Erro na pressão de vapor calculada!")

            #o desvio relativo quadrático foi a melhor maneira de minimizar a função objetiva para obter os melhores resultados
            #somente o desvio quadrático não proveu bons resultados: (P_i-P_calc)**2
            erro = (P_i - P_calc)/P_i
            erros_quadraticos.append(erro**2)

        except:
            return print("Erro na pressão de vapor calculada!")
            
    return np.sum(erros_quadraticos)
