
%% EXPERIMENT 01: BASELINE MLSSVR TRAINING
%
% Two-layer materials
% Group-aware Train/Test split
% Group-aware 4-fold Cross-Validation
% Hyperparameter optimization
%
% Outputs: Kxx and Kyy
% Kxy is excluded because it is always zero.

clear;
clc;

%% 1. Project configuration

scriptPath = mfilename('fullpath');

experimentFolder = fileparts(scriptPath);

projectRoot = fileparts(fileparts(experimentFolder));

cd(projectRoot);

addpath(projectRoot);
rehash;

fprintf('Project root: %s\n', projectRoot);

%% 2. Load dataset

D = load(fullfile(experimentFolder, 'dataset.mat'));

X = D.X;
Y = D.Y;
groups = D.groups;

% Only Kxx and Kyy are used in this experiment.

Y = Y(:, 1:2);

%% 3. Configuration

splitSeed = 42;

numberOfFolds = 4;

% Original Gamma search range

gammaGrid = 2.^(-5:2:15);

% Original Lambda search range

lambdaGrid = 2.^(-10:2:10);

% Focused P range based on previous RBF diagnostics

pGrid = 2.^(-15:1:-5);

%% 4. Group-aware Train/Test split

rng(splitSeed);

profileIDs = unique(groups);

profileIDs = profileIDs(randperm(length(profileIDs)));

numberOfProfiles = length(profileIDs);

numberOfTrainProfiles = floor(0.75 * numberOfProfiles);

trainProfileIDs = ...
    profileIDs(1:numberOfTrainProfiles);

testProfileIDs = ...
    profileIDs(numberOfTrainProfiles+1:end);

trainIdx = ismember(groups, trainProfileIDs);

testIdx = ismember(groups, testProfileIDs);

Xtrain = X(trainIdx, :);
Ytrain = Y(trainIdx, :);
groupsTrain = groups(trainIdx);

Xtest = X(testIdx, :);
Ytest = Y(testIdx, :);

%% 5. Verify split

assert(isempty(intersect( ...
    trainProfileIDs, testProfileIDs)));

assert(~any(trainIdx & testIdx));

assert(all(trainIdx | testIdx));

fprintf('\n========== DATA SPLIT ==========\n');

fprintf('Total profiles: %d\n', numberOfProfiles);

fprintf('Training profiles: %d\n', ...
    length(trainProfileIDs));

fprintf('Testing profiles: %d\n', ...
    length(testProfileIDs));

fprintf('Training samples: %d\n', size(Xtrain, 1));

fprintf('Testing samples: %d\n', size(Xtest, 1));

%% 6. Create Group-aware CV folds

rng(splitSeed + 1);

cvProfileIDs = trainProfileIDs( ...
    randperm(length(trainProfileIDs)));

foldGroups = cell(numberOfFolds, 1);

for i = 1:length(cvProfileIDs)

    foldIndex = mod(i - 1, numberOfFolds) + 1;

    foldGroups{foldIndex} = ...
        [foldGroups{foldIndex}, cvProfileIDs(i)];

end

fprintf('\n========== CROSS-VALIDATION ==========\n');

for f = 1:numberOfFolds

    fprintf('Fold %d: %d profiles\n', ...
        f, length(foldGroups{f}));

end

%% 7. Hyperparameter grid search

totalCombinations = ...
    length(gammaGrid) * ...
    length(lambdaGrid) * ...
    length(pGrid);

cvResults = zeros(totalCombinations, 4);

bestMSE = inf;

gammaBest = NaN;
lambdaBest = NaN;
pBest = NaN;

combinationCounter = 0;

fprintf('\n========== GRID SEARCH ==========\n');

fprintf('Total combinations: %d\n', totalCombinations);

tic;

for i = 1:length(gammaGrid)

    for j = 1:length(lambdaGrid)

        for k = 1:length(pGrid)

            gamma = gammaGrid(i);
            lambda = lambdaGrid(j);
            p = pGrid(k);

            totalSSE = 0;
            totalElements = 0;

            %% Evaluate all folds

            for f = 1:numberOfFolds

                validationMask = ismember( ...
                    groupsTrain, foldGroups{f});

                trainingMask = ~validationMask;

                XcvTrain = Xtrain(trainingMask, :);
                YcvTrain = Ytrain(trainingMask, :);

                XcvValidation = Xtrain(validationMask, :);
                YcvValidation = Ytrain(validationMask, :);

                %% Train model

                [alphaCV, bCV] = MLSSVRTrain( ...
                    XcvTrain, YcvTrain, ...
                    gamma, lambda, p);

                %% Predict validation data

                [predCV, ~, ~] = MLSSVRPredict( ...
                    XcvValidation, ...
                    YcvValidation, ...
                    XcvTrain, ...
                    alphaCV, bCV, ...
                    lambda, p);

                %% Accumulate squared errors

                errorsCV = predCV - YcvValidation;

                totalSSE = totalSSE + ...
                    sum(sum(errorsCV.^2));

                totalElements = totalElements + ...
                    numel(YcvValidation);

            end

            %% Calculate pooled CV MSE

            currentMSE = totalSSE / totalElements;

            combinationCounter = combinationCounter + 1;

            cvResults(combinationCounter, :) = ...
                [gamma, lambda, p, currentMSE];

            %% Update best parameters

            if currentMSE < bestMSE

                bestMSE = currentMSE;

                gammaBest = gamma;
                lambdaBest = lambda;
                pBest = p;

            end

            %% Progress information

            if mod(combinationCounter, 50) == 0

                fprintf('Progress: %d / %d | Best CV MSE: %.8f\n', ...
                    combinationCounter, ...
                    totalCombinations, ...
                    bestMSE);

            end

        end

    end

end

gridSearchTime = toc;

%% 8. Display optimal parameters

fprintf('\n========== BEST HYPERPARAMETERS ==========\n');

fprintf('Gamma: %g\n', gammaBest);

fprintf('Lambda: %g\n', lambdaBest);

fprintf('P: %.10g\n', pBest);

fprintf('Best CV MSE: %.10f\n', bestMSE);

fprintf('Grid search time: %.4f seconds\n', gridSearchTime);

%% 9. Train final model

fprintf('\n========== FINAL TRAINING ==========\n');

tic;

[alpha, b] = MLSSVRTrain( ...
    Xtrain, Ytrain, ...
    gammaBest, lambdaBest, pBest);

trainingTime = toc;

%% 10. Evaluate on independent test data

fprintf('\n========== TEST PREDICTION ==========\n');

[Ypred, TSE, R2corr] = MLSSVRPredict( ...
    Xtest, Ytest, Xtrain, ...
    alpha, b, lambdaBest, pBest);

%% 11. Calculate evaluation metrics

errors = Ypred - Ytest;

MAE = mean(abs(errors), 1);

RMSE = sqrt(mean(errors.^2, 1));

SSE = sum(errors.^2, 1);

SST = sum((Ytest - mean(Ytest, 1)).^2, 1);

R2standard = NaN(1, 2);

relativeError = NaN(1, 2);

for t = 1:2

    if SST(t) > eps

        R2standard(t) = 1 - SSE(t) / SST(t);

    end

    valid = abs(Ytest(:, t)) > eps;

    if any(valid)

        relativeError(t) = 100 * mean( ...
            abs(errors(valid, t)) ./ abs(Ytest(valid, t)));

    end

end

%% 12. Display results

targetNames = {'Kxx', 'Kyy'};

fprintf('\n========== FINAL RESULTS ==========\n');

for t = 1:2

    fprintf('\n%s\n', targetNames{t});

    fprintf('MAE: %.8f\n', MAE(t));

    fprintf('RMSE: %.8f\n', RMSE(t));

    fprintf('Standard R2: %.8f\n', R2standard(t));

    fprintf('Correlation R2: %.8f\n', R2corr(t));

    fprintf('Relative Error: %.4f %%\n', relativeError(t));

end

fprintf('\nTraining time: %.6f seconds\n', trainingTime);

%% 13. Save results

results.splitSeed = splitSeed;

results.trainProfileIDs = trainProfileIDs;
results.testProfileIDs = testProfileIDs;

results.trainIdx = trainIdx;
results.testIdx = testIdx;

results.foldGroups = foldGroups;

results.gammaGrid = gammaGrid;
results.lambdaGrid = lambdaGrid;
results.pGrid = pGrid;

results.gammaBest = gammaBest;
results.lambdaBest = lambdaBest;
results.pBest = pBest;

results.bestCVMSE = bestMSE;
results.cvResults = cvResults;

results.gridSearchTime = gridSearchTime;
results.trainingTime = trainingTime;

results.MAE = MAE;
results.RMSE = RMSE;

results.R2standard = R2standard;
results.R2corr = R2corr;

results.relativeError = relativeError;

results.predictions = Ypred;
results.actual = Ytest;

results.TSE = TSE;

results.alpha = alpha;
results.b = b;

save(fullfile(experimentFolder, ...
    'baseline_training_results.mat'), 'results');

fprintf('\n====================================\n');
fprintf('EXPERIMENT 01 COMPLETED\n');
fprintf('Results saved successfully.\n');
fprintf('====================================\n');

