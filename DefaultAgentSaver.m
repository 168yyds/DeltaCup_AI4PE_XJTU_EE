classdef DefaultAgentSaver < rl.internal.trainmgr.logging.AgentSaver
    % DEFAULTAGENTSAVER
    % Author: Yu Fu
    % Affiliation: Xi'an Jiaotong University, Xi'an, China
    % Date: 2025-7
    % Copyright 2023 The MathWorks, Inc.

    properties (Access = private)
        SaveDir_
        Version_
    end

    methods
        function this = DefaultAgentSaver(topts)
            this.SaveDir_ = topts.SaveAgentDirectory;
            this.Version_ = topts.SaveFileVersion;
        end
    end

    methods (Access = protected)
        function saved = saveAgents_(this,iterIdx,saved_agent,savedAgentResult)
            % create the save dir if it does not exist
            if ~exist(this.SaveDir_,"dir")
                mkdir(this.SaveDir_);
            end

            if isscalar(saved_agent)
                prefix = "Agent";
            else
                prefix = "Agents";
            end
            % savedAgentFileName = fullfile(this.SaveDir_, prefix + iterIdx + ".mat");
            savedAgentFileName = fullfile(this.SaveDir_, prefix + ".mat");
            numAgents = numel(saved_agent);
            
            % make sure the saved agent is in sim mode
            wasMode = [saved_agent.UseExplorationPolicy];
            for ct = 1:numAgents
                saved_agent(ct).UseExplorationPolicy = false;
            end

            try
                % save(savedAgentFileName, "saved_agent", "savedAgentResult", this.Version_);
                save(savedAgentFileName, "saved_agent", this.Version_);
                saved = true;
            catch
                % g1928023: We do not want to interrupt the training
                % due to saving errors. Therefore a warning is thrown.
                warning(message("rl:general:TrainingManagerUnableToSaveAgent",this.SaveDir_))
                saved = false;
            end

            % change the mode back
            for ct = 1:numAgents
                saved_agent(ct).UseExplorationPolicy = wasMode(ct);
            end
        end
    end
end