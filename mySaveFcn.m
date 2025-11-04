function flag = mySaveFcn(trainingStats)
%MYSAVEFCN
%
 persistent bestReward
    if isempty(bestReward)
        bestReward = -inf;
    end

    % Reward of Current Episode
    currentReward = trainingStats.EpisodeReward(end);

    % Save Agent when flag = true
    if currentReward > bestReward
        bestReward = currentReward;
        flag = true;
    else
        flag = false;
    end
end

