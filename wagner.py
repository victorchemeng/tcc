import numpy as np

def wagner_eq(T,Tc,Pc,A,B,C,D):

    #passo = (Tc - 0.5*Tc)/100
    #temperaturas = [0.5*Tc + i * passo for i in range(100)]
    tau = 1 - T/Tc
    P_vap = Pc*np.exp(((A*tau+B*tau**(1.5)+C*tau**(3)+D*tau**(6))/(T/Tc)))

    return P_vap

