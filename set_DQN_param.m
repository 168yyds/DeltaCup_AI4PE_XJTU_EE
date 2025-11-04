function [env,trainOpts,agent] = set_DQN_param()
%SET_DQN_PARAM
% [env,trainOpts] = set_DQN_param();
% [env,trainOpts, agent] = set_DQN_param();
% Requirements:
%  - Reinforcement Learning Toolbox
% Author: Guangchen Wu, Yu Fu
% Affiliation: Xi'an Jiaotong University, Xi'an, China
% Date: 2025-7
%% Open Simulink file and create environment
obsInfo = rlNumericSpec([4 1],...
    'LowerLimit',[-inf -inf -inf -inf]',...
    'UpperLimit',[ inf  inf  inf  inf]');
obsInfo.Name = 'observations';
obsInfo.Description = 'integrated error, error, and measured Vo and Io';
numObservations = obsInfo.Dimension(1);
actInfo = rlFiniteSetSpec(linspace(0.15,0.75,12));
actInfo.Name = 'action';
numActions = 12;
env = rlSimulinkEnv('interleavedbuckDQN','interleavedbuckDQN/RL Agent',...
    obsInfo,actInfo);
env.ResetFcn = @(in)localResetFcn(in);
Ts = 2*1e-6;
Tf = 0.025;
rng(0);
%% Q-Network
dnn = [
    imageInputLayer([obsInfo.Dimension(1) 1 1],...
    'Normalization', 'none', 'Name', 'State')
    fullyConnectedLayer(64, 'Name', 'CriticStateFC1')
    reluLayer('Name', 'CriticRelu1')
    fullyConnectedLayer(64, 'Name', 'CriticStateFC2')
    reluLayer('Name','CriticCommonRelu')
    fullyConnectedLayer(numActions, 'Name', 'output')];
criticOptions = rlRepresentationOptions('LearnRate',1e-3,'GradientThreshold',1);
critic = rlQValueRepresentation(dnn,obsInfo,actInfo, ...
    'Observation',{'State'},'Action',{'output'},criticOptions);

%% Create the DQN Agent
agentOptions = rlDQNAgentOptions(...
    'SampleTime',Ts,...
    'UseDoubleDQN',true,...
    'TargetSmoothFactor',1e-3,...'TargetUpdateFrequency',500,...
    'ResetExperienceBufferBeforeTraining',false,...
    'DiscountFactor',0.9,...
    'ExperienceBufferLength',2e5,...
    'MiniBatchSize',256);
agentOptions.EpsilonGreedyExploration.Epsilon = 1;
agentOptions.EpsilonGreedyExploration.EpsilonDecay = 0.001;
agentOptions.EpsilonGreedyExploration.EpsilonMin = 0.1;
agent = rlDQNAgent(critic,agentOptions);

maxepisodes = 200;
maxsteps = ceil(Tf/Ts);
trainOpts = rlTrainingOptions(...
    'MaxEpisodes',maxepisodes, ...
    'MaxStepsPerEpisode',maxsteps, ...
    'ScoreAveragingWindowLength',20, ...
    'Verbose', false, ...
    'Plots','training-progress',...
    'StopTrainingCriteria','EpisodeReward',...
    'StopTrainingValue',37000*60,...
    'SaveAgentCriteria','Custom',...
    'SaveAgentValue',@mySaveFcn);
end
%% My save function
function flag = mySaveFcn(trainingStats)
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
blk = sprintf('interleavedbuckDQN/voltageref');
V = 12;
while V <= 7.2 || V >= 36
   V =  12;
end
in = setBlockParameter(in,blk,'Value',num2str(V));
end
