%%
% Developer version: used to debug training parameters and test pre-trained agents.
% Requirements:
%  - Reinforcement Learning Toolbox
% Author: Guangchen Wu, Yu Fu
% Affiliation: Xi'an Jiaotong University, Xi'an, China
% Date: 2025-7
clear;
%% 1. Open Simulink file and create environment
open_system('interleavedbuckDQN')
obsInfo = rlNumericSpec([4 1],...
    'LowerLimit',[-inf -inf -inf -inf]',...
    'UpperLimit',[ inf  inf  inf  inf]');
obsInfo.Name = 'observations';
obsInfo.Description = 'integrated error, error, and measured Vo';
numObservations = obsInfo.Dimension(1);
actInfo = rlFiniteSetSpec(linspace(0.15,0.75,12));
actInfo.Name = 'action';
numActions = 12;
env = rlSimulinkEnv('interleavedbuckDQN','interleavedbuckDQN/RL Agent',...
    obsInfo,actInfo);
env.ResetFcn = @(in)localResetFcn(in);
Ts = 2*1e-6;
Tf = 0.025;
rng(0)

%% 2. Build neural network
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

%% 3. Set training parameters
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

%% 4. Train & load model
% doTraining = true;
doTraining = false;
% resumeTraining = true;
resumeTraining = false;
% parallelTraining = true;
parallelTraining = false;
if doTraining
    % Train the agent.
    if parallelTraining
        trainOpts.UseParallel = true;
        % trainOpts.ParallelizationOptions.Mode = "async";
        trainOpts.ParallelizationOptions.WorkerRandomSeeds = [0 1 2 3];
    end
    if resumeTraining
        agent = load('dqnagent/Agent_c5.mat').saved_agent;
        % exp = load('dqnagent/Agent_c4.mat').savedAgentResult;
        agent.AgentOptions.ResetExperienceBufferBeforeTraining = false;
        % trainingStats = train(agent,env,exp);
        trainingStats = train(agent,env,trainOpts);
    else
        trainingStats = train(agent,env,trainOpts);
    end
    save('test.mat','agent');
end
if doTraining==false
    % Load pretrained agent for the example.
    agent = load('dqnagent/Agent_c6.mat').saved_agent;
end
   
simOpts = rlSimulationOptions('MaxSteps',maxsteps,'StopOnError','on');
experiences = sim(env,agent,simOpts);
% set_param('interleavedbuckDQN/RL Agent', 'Agent', agent);
% sim('interleavedbuckDQN');
sum(experiences.Reward)
%% 5. Reset function, reset Vref
function in = localResetFcn(in)
blk = sprintf('interleavedbuckDQN/voltageref');
V = 12;
while V <= 7.2 || V >= 36
   V =  12;
end
in = setBlockParameter(in,blk,'Value',num2str(V));
end
%% 6. My save function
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