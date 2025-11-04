function [env,trainOpts,agent]=set_PPO_param()
%SET_PPO_PARAM
% [env, trainOpts] = set_PPO_param()
% [env,trainOpts, agent] = set_PPO_param();
% Requirements:
%  - Reinforcement Learning Toolbox
% Author: Guangchen Wu
% Affiliation: Xi'an Jiaotong University, Xi'an, China
% Date: 2025-7
%%
% parallel.gpu.enableCUDAForwardCompatibility(true);% Set forward compatibility for GPU devices
%% Open Simulink file and create environment
% open_system('interleavedbuckPPO')
obsInfo = rlNumericSpec([4 1],...
    'LowerLimit',[-inf -inf -inf -inf]',...
    'UpperLimit',[inf inf inf inf]');
obsInfo.Name = 'observations';
obsInfo.Description = 'integrated error, error, and measured Vo';

actInfo = rlNumericSpec([1, 1], ...
    'LowerLimit', 0, ...
    'UpperLimit', 1);
actInfo.Name = "action";
actInfo.Description = "d";

env = rlSimulinkEnv('interleavedbuckPPO','interleavedbuckPPO/RL Agent',...
    obsInfo,actInfo);
env.ResetFcn = @(in)localResetFcn(in);
% env.ResetFcn = @(in)setVariable(in, 'init_action', 0.55);
Ts = 2*1e-6;
Tf = 0.025;
set_param('interleavedbuckPPO','StopTime', num2str(Tf));
rng(0)

%% Critic
criticLayerSizes= [64 64];
numObs=obsInfo.Dimension(1);

criticNetwork = [imageInputLayer([obsInfo.Dimension(1) 1 1],'Normalization','none','Name','state')
    fullyConnectedLayer(criticLayerSizes(1),'Name','CriticFC1',...
    'Weights',sqrt(2/numObs)*(rand(criticLayerSizes(1),numObs)-0.5), ...
    'Bias',1e-3*ones(criticLayerSizes(1),1))
    reluLayer('Name','CriticRelu1')
    fullyConnectedLayer(criticLayerSizes(2),'Name','CriticFC2',...
    'Weights',sqrt(2/criticLayerSizes(1))*(rand(criticLayerSizes(2),criticLayerSizes(1))-0.5), ...
    'Bias',1e-3*ones(criticLayerSizes(2),1))
    reluLayer('Name','CriticRelu2')
    fullyConnectedLayer(1,'Name','CriticOutput',...
    'Weights',sqrt(2/criticLayerSizes(2))*(rand(1,criticLayerSizes(2))-0.5), ...
    'Bias',1e-3)];

%criticOpts = rlRepresentationOptions('LearnRate',1e-3,'GradientThreshold',1,'UseDevice', 'gpu');
criticOpts = rlRepresentationOptions('LearnRate',1e-3,'GradientThreshold',1);
critic = rlValueRepresentation(criticNetwork,obsInfo,'Observation',{'state'},criticOpts);

%% Actor
actorLayerSizes= [64 64];
numObs = obsInfo.Dimension(1);

actorLG = layerGraph();
sharedLayers = [imageInputLayer([obsInfo.Dimension(1) 1 1],'Normalization','none','Name','obs_in')
    fullyConnectedLayer(actorLayerSizes(1),'Name','shared_fc1',...
    'Weights',sqrt(2/numObs)*(rand(actorLayerSizes(1),numObs)-0.5), ...
            'Bias',1e-3*ones(actorLayerSizes(1),1))
    reluLayer('Name','shared_relu1')
    fullyConnectedLayer(actorLayerSizes(2),'Name','shared_fc2',...
    'Weights',sqrt(2/actorLayerSizes(1))*(rand(actorLayerSizes(2),actorLayerSizes(1))-0.5), ...
    'Bias',1e-3*ones(actorLayerSizes(2),1))
    reluLayer('Name','shared_relu2')
    ];
actorLG = addLayers(actorLG, sharedLayers);

% μ(s)
rawActionLayer = fullyConnectedLayer(1, 'Name','action_raw', ...
    'Weights',sqrt(2/actorLayerSizes(2))*(rand(1,actorLayerSizes(2))-0.5), ...
    'Bias', zeros(1,1) );
tanhLayer      = functionLayer(@tanh, 'Name','action_tanh'); 
scaleLayer   = functionLayer(@(x) x*0.2+0.5, 'Name','action_mean');%0.3-0.7，scale
actorLG = addLayers(actorLG, rawActionLayer);
actorLG = addLayers(actorLG, tanhLayer);
actorLG = addLayers(actorLG, scaleLayer);
actorLG = connectLayers(actorLG, 'shared_relu2', 'action_raw');
actorLG = connectLayers(actorLG, 'action_raw',   'action_tanh');
actorLG = connectLayers(actorLG, 'action_tanh',  'action_mean');

% log σ(s)
rawStdLayer = fullyConnectedLayer(1, 'Name','std_raw', ...
    'Weights',randn(1,actorLayerSizes(2))*0.01, 'Bias', zeros(1,1));
sigmoidLayer = functionLayer(@(x) 1./(1+exp(-x)), 'Name','std_sigmoid');
scaleLayer   = functionLayer(@(x) x*0.1+1e-2, 'Name','std_scaled');%0.01-0.11，scale
actorLG = addLayers(actorLG, rawStdLayer);
actorLG = addLayers(actorLG, sigmoidLayer);
actorLG = addLayers(actorLG, scaleLayer);
actorLG = connectLayers(actorLG, 'shared_relu2','std_raw');
actorLG = connectLayers(actorLG, 'std_raw','std_sigmoid');
actorLG = connectLayers(actorLG, 'std_sigmoid',  'std_scaled');

% Gaussian Actor
% actorOpts = rlRepresentationOptions('LearnRate',1e-4,'GradientThreshold',1,'UseDevice', 'gpu');
actor = rlContinuousGaussianActor( ...
    actorLG, ...
    obsInfo, ...
    actInfo, ...
    'ActionMeanOutputNames','action_mean', ...
    'ActionStandardDeviationOutputNames','std_scaled', ...
    'ObservationInputNames','obs_in', ...
    'UseDevice', 'cpu');

%% Create the PPO Agent
agentOpts = rlPPOAgentOptions('ExperienceHorizon',256,...
                        'ClipFactor',0.2,...
                        'EntropyLossWeight',0.02,...
                        'MiniBatchSize',256,...
                        'NumEpoch',5,...
                        'AdvantageEstimateMethod','finite-horizon',...
                        'GAEFactor',0.98,...                        
                        'SampleTime',Ts,...
                        'DiscountFactor',0.9);
  
agent = rlPPOAgent(actor,critic,agentOpts);
agent.AgentOptions.CriticOptimizerOptions.LearnRate = 1e-3;
agent.AgentOptions.CriticOptimizerOptions.GradientThreshold = 1;
agent.AgentOptions.ActorOptimizerOptions.LearnRate = 1e-4;
agent.AgentOptions.ActorOptimizerOptions.GradientThreshold = 1;

trainOpts = rlTrainingOptions(...
    'MaxEpisodes',200,...
    'MaxStepsPerEpisode',ceil(Tf/Ts),...
    'ScoreAveragingWindowLength',20,...
    'Verbose',false,...
    'Plots','training-progress',...
    'StopTrainingCriteria','EpisodeReward',...
    'StopTrainingValue',3700000,...
    'SaveAgentCriteria','Custom',...
    'SaveAgentValue',@mySaveFcn);

end
%% My save function
function flag = mySaveFcn(trainingStats)
%MYSAVEFCN
 persistent bestReward
    if isempty(bestReward)
        bestReward = -inf;
    end

    currentReward = trainingStats.EpisodeReward(end);

    if currentReward > bestReward
        bestReward = currentReward;
        flag = true;
    else
        flag = false;
    end
end
%% Reset function, reset Vref
function in = localResetFcn(in)
blk = sprintf('interleavedbuckPPO/voltageref');
V = 12;
while V <= 7.2 || V >= 36
   V =  12;
end
in = setBlockParameter(in,blk,'Value',num2str(V));
end