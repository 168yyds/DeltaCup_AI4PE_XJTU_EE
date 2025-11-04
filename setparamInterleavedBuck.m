function setparamInterleavedBuck(L, C, KP_current, KI_current, KP_voltage, KI_voltage)
% Input
% L(H)
% C(F)
% KP_current
% KI_current
% KP_voltage
% KI_voltage
% For Example
% L = 2.88*1e-6
% C = 1.0851*1e-6
% KP_current = 0.0186
% KI_current = 1.1715e+03
% KP_voltage = 0.5781
% KI_voltage = 3.6321e+03
%%
% Set PI model
load_system('Two_phase_interleaved_buck_converter_continuous.slx');
set_param('Two_phase_interleaved_buck_converter_continuous/Inductance1','Inductance',num2str(L));
set_param('Two_phase_interleaved_buck_converter_continuous/Inductance2','Inductance',num2str(L));
set_param('Two_phase_interleaved_buck_converter_continuous/Capacitor','Capacitance',num2str(C));

set_param('Two_phase_interleaved_buck_converter_continuous/KP_voltage','value',num2str(KP_voltage));
set_param('Two_phase_interleaved_buck_converter_continuous/KI_voltage','value',num2str(KI_voltage));
set_param('Two_phase_interleaved_buck_converter_continuous/KP_current','value',num2str(KP_current));
set_param('Two_phase_interleaved_buck_converter_continuous/KI_current','value',num2str(KI_current));
%set_param('Two_phase_interleaved_buck_converter_continuous/PIDControllerVoltage','P',num2str(KP_voltage),'I',num2str(KI_voltage));
%set_param('Two_phase_interleaved_buck_converter_continuous/PIDControllerCurrent','P',num2str(KP_current),'I',num2str(KI_current));
%sim('Two_phase_interleaved_buck_converter_continuous.slx',[0,0.025]);
save_system('Two_phase_interleaved_buck_converter_continuous');
%%
% Set Double DQN model
load_system('interleavedbuckDQN.slx');
set_param('interleavedbuckDQN/MG environment/Series RLC Branch3','Inductance',num2str(L));
set_param('interleavedbuckDQN/MG environment/Series RLC Branch','Inductance',num2str(L));
set_param('interleavedbuckDQN/MG environment/Series RLC Branch1','Capacitance',num2str(C));
%sim('interleavedbuckDQN.slx',[0,0.025]);
save_system('interleavedbuckDQN');
%%
% Set PPO model
load_system('interleavedbuckPPO.slx');
set_param('interleavedbuckPPO/MG environment/Series RLC Branch3','Inductance',num2str(L));
set_param('interleavedbuckPPO/MG environment/Series RLC Branch','Inductance',num2str(L));
set_param('interleavedbuckPPO/MG environment/Series RLC Branch1','Capacitance',num2str(C));
%sim('interleavedbuckDQN.slx',[0,0.025]);
save_system('interleavedbuckPPO');

end