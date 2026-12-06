import pandas as pd
import numpy as np
from scipy.optimize import minimize
from fobj import funcao_objetivo
from wagner import wagner_eq
from PressaoDeVapor import EDEC

Esteres = 'Banco_De_Esteres.CSV'
parametros_wagner = 'parametros.CSV'
dados_experimentais = 'DadosExperimentais.csv'


#Extração dos dados .csv pelo pandas
bancoEsteres = pd.read_csv(Esteres)
bancoParametros = pd.read_csv(parametros_wagner)
bancoDadosExp = pd.read_csv(dados_experimentais)

lista_c1 = []
lista_c2 = []
lista_c3 = []
lista_PR = []
lista_erros = []
lista_dmra_pseudoexp = []
lista_dmra_exp = []
lista_erros_PR = []
lista_dmra_pseudoexp_PR = []
lista_dmra_exp_PR = []
lista_dmra_exp_WAG = []
registros = []



# Laço para percorrer cada linha do banco de dados de ésteres graxos
for i, linha_ester in bancoEsteres.iterrows():
    id_comp = linha_ester['ID_Comp']
    Tc = linha_ester['Tc']
    Pc = linha_ester['Pc']
    omega = linha_ester['Fator_Acentrico']

    #Pega todas as linhas onde o ID_Comp do banco de parâmetros seja idêntico ao ID_Comp do banco de ésteres
    ester = bancoParametros[bancoParametros['ID_Comp'] == id_comp]
    dadosExp_do_ester = bancoDadosExp[bancoDadosExp['ID_Comp'] == id_comp]

    if ester.empty:
        print(f"   -> [Aviso] Nenhum parâmetro encontrado para o ID {id_comp}. Pulando...")
        lista_c1.append(np.nan)
        lista_c2.append(np.nan)
        lista_c3.append(np.nan)
        lista_erros.append(np.nan)
        lista_dmra_pseudoexp.append(np.nan)
        lista_dmra_exp.append(np.nan)
        lista_dmra_pseudoexp_PR.append(np.nan)
        lista_dmra_exp_PR.append(np.nan)
        lista_dmra_exp_WAG.append(np.nan)

        continue

    A = ester['A'].iloc[0]
    B = ester['B'].iloc[0]
    C = ester['C'].iloc[0]
    D = ester['D'].iloc[0]

    passo = (Tc - 0.5*Tc)/100
    T_pseudoexp = [0.5*Tc + k * passo for k in range(100)]
    P_pseudoexp = []

    for T in T_pseudoexp:
        P_vap = wagner_eq(T, Tc, Pc, A, B, C, D )
        P_pseudoexp.append(P_vap)

    #O chute inicial reduz a equação alfa de MC para a de PR
    c1_inicial = 0.37464 + 1.54226 * omega - 0.2699 * omega**2
    chute_inicial = [c1_inicial, 0, 0]

    # Aplicação da função minimize para minimizar a função objetivo, que retorna a soma do quadrado do erro relativo

    passos = np.array([0.05, 0.2, 0.2])          # c1, c2, c3
    simplex = np.vstack([chute_inicial] + [chute_inicial + np.eye(3)[i]*passos[i] for i in range(3)])
    resultado = minimize(
        funcao_objetivo,
        chute_inicial,
        args=(T_pseudoexp, P_pseudoexp, Tc, Pc, omega),
        method='Nelder-Mead',
        options={'initial_simplex': simplex,
        'xatol': 1e-8, 'fatol': 1e-12,
        'maxiter': 10000, 'maxfev': 20000}
    )

    # Se convergiu, adicionar os valores de C1, C2 E C3 da regressão numa lista
    if resultado.success:
        c1_otimo, c2_otimo, c3_otimo = resultado.x
        lista_c1.append(c1_otimo)
        lista_c2.append(c2_otimo)
        lista_c3.append(c3_otimo)
        lista_erros.append(resultado.fun)

        objeto_ede = EDEC(Tc, Pc, omega)
        soma_desvio_relativo = 0

        for T_i, P_i in zip (T_pseudoexp, P_pseudoexp):
            P_calc =  objeto_ede.mathiascopeman(T_i, c1_otimo, c2_otimo, c3_otimo).item()
        
            soma_desvio_relativo += abs((P_i-P_calc)/P_i)*100 #valor em porcentagem

        dmra = soma_desvio_relativo / len(T_pseudoexp)
        lista_dmra_pseudoexp.append(dmra)

        soma_desv_relativo_exp = 0
        T_exp = dadosExp_do_ester['T [K]'].to_numpy()
        P_exp = dadosExp_do_ester['Pvap_Exp [bar]'].to_numpy()

        for T_j, P_j in zip(T_exp, P_exp):
            P_calculada = objeto_ede.mathiascopeman(T_j, c1_otimo, c2_otimo, c3_otimo).item()

            soma_desv_relativo_exp += abs((P_j-P_calculada)/P_j)*100 #valor em porcentagem

        dmra_exp = soma_desv_relativo_exp / len(T_exp)
        lista_dmra_exp.append(dmra_exp)
        
        # CALCULOS DE DMRA PARA EQUAÇÃO DE PR

        soma_desvio_relativo_PR = 0

        for T_i, P_i in zip (T_pseudoexp, P_pseudoexp):
            P_calc_pr = objeto_ede.pengrobinson(T_i).item()

            soma_desvio_relativo_PR += abs((P_i-P_calc_pr)/P_i)*100

        dmra_pr = soma_desvio_relativo_PR / len(T_pseudoexp)
        lista_dmra_pseudoexp_PR.append(dmra_pr)
       
        soma_desv_relativo_exp_PR = 0

        for T_i, P_i in zip(T_exp, P_exp):
            P_calculada_pr = objeto_ede.pengrobinson(T_i).item()

            soma_desv_relativo_exp_PR += abs((P_i-P_calculada_pr)/P_i)*100

        dmra_exp_pr = soma_desv_relativo_exp_PR / len(T_exp)
        lista_dmra_exp_PR.append(dmra_exp_pr)

        # DMRA PARA CORRELAÇÃO DE WAGNER EM RELAÇÃO AOS DADOS EXP
        soma_desv_relativo_exp_WAG = 0

        for T_i, P_i in zip(T_exp, P_exp):
            P_calculada_WAG = wagner_eq(T_i, Tc, Pc, A, B, C, D).item()

            soma_desv_relativo_exp_WAG += abs((P_i-P_calculada_WAG)/P_i)*100

        dmra_exp_wag = soma_desv_relativo_exp_WAG / len(T_exp)
        lista_dmra_exp_WAG.append(dmra_exp_wag)


        registros.append({
            "Composto": linha_ester['Acronimo'],
            "c1": resultado.x[0],
            "c2": resultado.x[1],
            "c3": resultado.x[2],
            "FO final": resultado.fun,
            "Iterações": resultado.nit,
            "Avaliação da FO": resultado.nfev,
            "Convergiu": resultado.success,
        })

        print(f"   -> Sucesso! Erro residual: {resultado.fun:.4e} | DMRA PSEUDOEXP: {dmra:.2f}% | DMRA EXP: {dmra_exp:.2f}% | DMRA PSEUDOEXP PR: {dmra_pr:.2f}% | DMRA EXP PR: {dmra_exp_pr:.2f}%")

    else:
        lista_c1.append(np.nan)
        lista_c2.append(np.nan)
        lista_c3.append(np.nan)
        lista_erros.append(np.nan)
        lista_dmra_pseudoexp.append(np.nan)
        lista_dmra_exp(np.nan)
        lista_dmra_pseudoexp_PR.append(np.nan)
        lista_dmra_exp_PR.append(np.nan)
        lista_dmra_exp_WAG.append(np.nan)

        print(f"   -> [Erro] Otimização falhou para ID {id_comp}: {resultado.message}")
      

#Criação de uma nova coluna para o DataFrame com os valores dos parâmetros da função alfa de Mathias-Copeman
bancoEsteres['c1'] = lista_c1
bancoEsteres['c2'] = lista_c2
bancoEsteres['c3'] = lista_c3
bancoEsteres['Erro_FOB'] = lista_erros
bancoEsteres['DMRA_PSEUDOEXP_MC%'] = lista_dmra_pseudoexp
bancoEsteres['DMRA_EXP_MC%'] = lista_dmra_exp
bancoEsteres['DMRA_PSEUDOEXP_PR%'] = lista_dmra_pseudoexp_PR
bancoEsteres['DMRA_EXP_PR%'] = lista_dmra_exp_PR
bancoEsteres['DMRA_EXP_WAGNER%'] = lista_dmra_exp_WAG

bancoEsteres.to_csv('Resultado.csv', index=False)

df_conv = pd.DataFrame(registros)
df_conv.to_csv("convergencia.csv", index=False)


print("\n=======================================================")
print("PROCESSO CONCLUÍDO! Arquivo 'Resultado.csv' gerado.")
print("PROCESSO CONCLUÍDO! Arquivo 'convergencia.csv' gerado.")
print("=======================================================")