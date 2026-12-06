import math
import numpy as np
from scipy.optimize import fsolve

class EDEC:
    def __init__(self,Tc, Pc, omega):
        self.Tc = Tc
        self.Pc = Pc
        self.omega = omega
    
    def mathiascopeman(self, T, c1, c2, c3):
         
         Tr = T/self.Tc
         tau = 1 - Tr


         #CHUTE INICIAL DE PVAP PELA EQ DE AMBROSE-WALTON
         f_0 = (-5.97616 * tau + 1.29874 * (tau) ** (1.5) - 0.60394 * (tau) ** (2.5) - 1.06841 * (tau) ** (5)) / Tr
         f_1 = (-5.03365 * tau + 1.11505 * (tau) ** (1.5) - 5.41217 * (tau) ** (2.5) - 7.46628 * (tau) ** (5)) / Tr
         f_2 = (-0.64771 * tau + 2.41539 * (tau) ** (1.5) - 4.26979 * (tau) ** (2.5) + 3.25259 * (tau) ** (5)) / Tr

         ln_Pvpr = f_0 + f_1 * (self.omega) + f_2 * (self.omega) ** (2)
         P = math.exp(ln_Pvpr) * self.Pc
         
         R = 83.14
  
         #PARÂMETRO ALFA DE MATHIAS-COPEMAN (1983)
         alfa = (1+c1*(1-math.sqrt(Tr))+c2*(1-math.sqrt(Tr))**2+c3*(1-math.sqrt(Tr))**3)**2

         a = 0.45724*(R*self.Tc)**2/self.Pc
         b = 0.0778*R*self.Tc/(self.Pc)
         eta = b
         epsilon = -0.006053*(R*self.Tc)**2/self.Pc**2
         theta = a*alfa
         delta = 0.15559*R*self.Tc/(self.Pc)
         
         iteracao = 0
         erro = 1
         
         
         while abs(erro) > 0.0001 and iteracao < 10000:
         
             bLinha = b*P/(R*T)
             deltaLinha = delta*P/(R*T)
             thetaLinha = theta*P/(R*T)**2
             epsilonLinha = epsilon*(P/(R*T))**2
             etaLinha = eta*P/(R*T)
             
             def f(Z):
                 return Z**3 + (deltaLinha - bLinha - 1)*Z**2 + (thetaLinha + epsilonLinha - deltaLinha*(bLinha+1))*Z - (epsilonLinha*(bLinha+1)+thetaLinha*etaLinha)
             
             Zvap = fsolve(f,1)
             Zliq = fsolve(f,0)

             Vliq = Zliq*R*T/P
             Vvap = Zvap*R*T/P

             self.vL = Vliq
             self.vV = Vvap
         
             if delta**2-4*epsilon == 0:
                 lnf_P_liq = theta/(R*T)*(-1/(Vliq+0.5*delta))-np.log(Zliq*(1-b/Vliq))-(1-Zliq)
                 lnf_P_vap = theta/(R*T)*(-1/(Vvap+0.5*delta))-np.log(Zvap*(1-b/Vvap))-(1-Zvap)
             else:
                 lnf_P_liq = theta/(R*T)*(1/(math.sqrt(delta**2-4*epsilon)))*np.log((2*Vliq+delta-(math.sqrt(delta**2-4*epsilon)))/(2*Vliq+delta+(math.sqrt(delta**2-4*epsilon))))-np.log(Zliq*(1-b/Vliq))-(1-Zliq)
                 lnf_P_vap = theta/(R*T)*(1/(math.sqrt(delta**2-4*epsilon)))*np.log((2*Vvap+delta-(math.sqrt(delta**2-4*epsilon)))/(2*Vvap+delta+(math.sqrt(delta**2-4*epsilon))))-np.log(Zvap*(1-b/Vvap))-(1-Zvap)       
         
             fugacidade_L = np.exp(lnf_P_liq)*P
             fugacidade_V = np.exp(lnf_P_vap)*P
     
             erro = (fugacidade_L/fugacidade_V) - 1
             P = P * (fugacidade_L/fugacidade_V)     
             iteracao += 1   
         
         return P

    def pengrobinson(self, T):
         Tr = T/self.Tc
         tau = 1 - Tr


         #CHUTE INICIAL DE PVAP PELA EQ DE AMBROSE-WALTON
         f_0 = (-5.97616 * tau + 1.29874 * (tau) ** (1.5) - 0.60394 * (tau) ** (2.5) - 1.06841 * (tau) ** (5)) / Tr
         f_1 = (-5.03365 * tau + 1.11505 * (tau) ** (1.5) - 5.41217 * (tau) ** (2.5) - 7.46628 * (tau) ** (5)) / Tr
         f_2 = (-0.64771 * tau + 2.41539 * (tau) ** (1.5) - 4.26979 * (tau) ** (2.5) + 3.25259 * (tau) ** (5)) / Tr

         ln_Pvpr = f_0 + f_1 * (self.omega) + f_2 * (self.omega) ** (2)
         P = math.exp(ln_Pvpr) * self.Pc
         
         R = 83.14
  
         alfa = (1+(0.37464+1.54226*self.omega-0.2699*self.omega**2)*(1-math.sqrt(Tr)))**2


         
         a = 0.45724*(R*self.Tc)**2/self.Pc
         b = 0.0778*R*self.Tc/(self.Pc)
         eta = b
         epsilon = -0.006053*(R*self.Tc)**2/self.Pc**2
         theta = a*alfa
         delta = 0.15559*R*self.Tc/(self.Pc)
         
         iteracao = 0
         erro = 1
         
         
         while abs(erro) > 0.0001 and iteracao < 10000:
         
             bLinha = b*P/(R*T)
             deltaLinha = delta*P/(R*T)
             thetaLinha = theta*P/(R*T)**2
             epsilonLinha = epsilon*(P/(R*T))**2
             etaLinha = eta*P/(R*T)
             
             def f(Z):
                 return Z**3 + (deltaLinha - bLinha - 1)*Z**2 + (thetaLinha + epsilonLinha - deltaLinha*(bLinha+1))*Z - (epsilonLinha*(bLinha+1)+thetaLinha*etaLinha)
             
             Zvap = fsolve(f,1)
             Zliq = fsolve(f,0)
         
             Vliq = Zliq*R*T/P
             Vvap = Zvap*R*T/P
         
             if delta**2-4*epsilon == 0:
                 lnf_P_liq = theta/(R*T)*(-1/(Vliq+0.5*delta))-np.log(Zliq*(1-b/Vliq))-(1-Zliq)
                 lnf_P_vap = theta/(R*T)*(-1/(Vvap+0.5*delta))-np.log(Zvap*(1-b/Vvap))-(1-Zvap)
             else:
                 lnf_P_liq = theta/(R*T)*(1/(math.sqrt(delta**2-4*epsilon)))*np.log((2*Vliq+delta-(math.sqrt(delta**2-4*epsilon)))/(2*Vliq+delta+(math.sqrt(delta**2-4*epsilon))))-np.log(Zliq*(1-b/Vliq))-(1-Zliq)
                 lnf_P_vap = theta/(R*T)*(1/(math.sqrt(delta**2-4*epsilon)))*np.log((2*Vvap+delta-(math.sqrt(delta**2-4*epsilon)))/(2*Vvap+delta+(math.sqrt(delta**2-4*epsilon))))-np.log(Zvap*(1-b/Vvap))-(1-Zvap)       
         
             fugacidade_L = np.exp(lnf_P_liq)*P
             fugacidade_V = np.exp(lnf_P_vap)*P
     
             erro = (fugacidade_L/fugacidade_V) - 1
             P = P * (fugacidade_L/fugacidade_V)     
             iteracao += 1   
         
         return P
    
