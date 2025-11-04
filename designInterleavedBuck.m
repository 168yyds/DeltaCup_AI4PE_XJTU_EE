function [Lequal, C] = designInterleavedBuck(Ipercent, Vpercent)
%designInterleavedBuck
%
% Input:
%   Vin       - Input Voltage(V),48V
%   Vout      - Output Voltage(V),12V
%   P         - Output Power(W),2kw
%   fs        - PWM Frequency(Hz),500kHz
%   Ipercent  - Current Ripple(0.05,5%)
%   Vpercent  - Voltage Ripple(0.01,1%)
%
% Output:
%   Lequal      - Inductance(H)
%   C         - Capacitance(F)
%
% Author: Guangchen Wu
% Affiliation: Xi'an Jiaotong University, Xi'an, China
% Date: 2025-7

arguments
        Ipercent (1,1) double {mustBePositive}
        Vpercent (1,1) double {mustBePositive}
    end
%%
%Such As
%Ipercent=0.05;
%Vpercent=0.01;
%%
%Basic Paramter
Vin=48;
Vout=12;
D=Vout/Vin;
Ddot=1-D;
fs=500*1000;
%T=1/fs;
P=2*1000;
%%
%Inductance
I=P/(2*12);
deltaI=I*Ipercent;
L=(Vin-Vout)*D/(fs*deltaI);
Lequal=L*(Ddot-D)/(Ddot);

%%
%Capacitance
deltaV=12*Vpercent;
C=Vout*D*(1-D)/(16*L*(fs^2)*deltaV);

%%
%R=Vout^2/P;
end