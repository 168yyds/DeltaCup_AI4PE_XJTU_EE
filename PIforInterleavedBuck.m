function [KP_current, KI_current, KP_voltage, KI_voltage] = PIforInterleavedBuck(L, C)
% PIforInterleavedBuck
% Input：
% L(H)
% C(F)
% For Example
% C = 1.0851*1e-6;
% L = 2.88*1e-6;
% Output：
% KP_current
% KI_current
% KP_voltage
% KI_voltage
% Author: Guangchen Wu
% Affiliation: Xi'an Jiaotong University, Xi'an, China
% Date: 2025-7
%% Requirements:
%  - Symbolic Math Toolbox
%%
% Current Loop
% Basic Parameters
Vin = 48;                 
R   = 0.072;              
fni = 10e3;               
fci = 50e3;               
wci = 2*pi*fci;           

syms KP KI real

eqn1 = KI/(2*pi*KP) == fni;

Gpi_wci = KP + KI/(1i*wci);
Gid_wci= (Vin*C*(1i*wci) + (Vin/R))/(L*C*(1i*wci)^2+L*(1i*wci)/R+2);

%|Gpi*Gid| == 1
eqn2 = abs(Gpi_wci * Gid_wci) == 1;

sol = vpasolve([eqn1, eqn2],[KP,KI],[1, 1]);  

KP_current = double(sol.KP);
KI_current = double(sol.KI);

%%
% Voltage Loop
% Basic Parameters
Vin = 48;                 
R   = 0.072;              
fnv = 1e3;                
fcv = 5e3;                
wcv = 2*pi*fcv;           
% Current Loop
KP_PI = KP_current;
KI_PI = KI_current;
fni = 10e3;               
fci = 50e3;               
wci = 2*pi*fci;           

syms KP KI real

eqn1 = KI/(2*pi*KP) == fnv;

Gpi_wci = KP_PI + KI_PI/(1i*wcv);
Gid_wci= (Vin*C*(1i*wcv) + (Vin/R))/(L*C*(1i*wcv)^2+L*(1i*wcv)/R+2);

Gpi_wcv = KP + KI/(1i*wcv);
Gvi_wcv= 2*Vin/(Vin*C*(1i*wcv)+Vin/R);

%|Gpi*Gid| == 1
eqn2 = abs(Gpi_wci*Gid_wci*Gpi_wcv*Gvi_wcv) == 1;

sol = vpasolve([eqn1, eqn2],[KP,KI],[1, 1]);  

KP_voltage = double(sol.KP);
KI_voltage = double(sol.KI);

end