%% 1. Project configuration

clear;
clc;

% Detect project root automatically from script location

scriptPath = mfilename('fullpath');

experimentFolder = fileparts(scriptPath);

projectRoot = fileparts(fileparts(fileparts(scriptPath)));

% Set working directory

cd(projectRoot);

% Add original MLSSVR functions

addpath(projectRoot);
rehash;

fprintf('Project root: %s\n', projectRoot);

%% 2. Verify original files

assert(exist(fullfile(projectRoot, 'MLSSVRTrain.m'), 'file') == 2, ...
    'MLSSVRTrain.m not found.');

assert(exist(fullfile(projectRoot, 'MLSSVRPredict.m'), 'file') == 2, ...
    'MLSSVRPredict.m not found.');

assert(exist(fullfile(projectRoot, 'Kerfun.m'), 'file') == 2, ...
    'Kerfun.m not found.');

fprintf('Original MLSSVR files found successfully.\n');

%% 3. Load author's dataset

D = load(fullfile(projectRoot, 'polymer.mat'));

requiredFields = {'trnX', 'trnY', 'tstX', 'tstY'};

for i = 1:length(requiredFields)
    assert(isfield(D, requiredFields{i}), ...
        ['Missing variable: ', requiredFields{i}]);
end

trnX = D.trnX;
trnY = D.trnY;
tstX = D.tstX;
tstY = D.tstY;

fprintf('\n========== DATASET ==========\n');

fprintf('Training X: %d x %d\n', size(trnX));
fprintf('Training Y: %d x %d\n', size(trnY));

fprintf('Testing X: %d x %d\n', size(tstX));
fprintf('Testing Y: %d x %d\n', size(tstY));

%% 4. Original hyperparameters from README

gamma = 0.5;
lambda = 4;
p = 2;

%% 5. Train original MLSSVR

fprintf('\n========== TRAINING ==========\n');

tic;

[alpha, b] = MLSSVRTrain( ...
    trnX, trnY, gamma, lambda, p);

trainingTime = toc;

fprintf('Training completed.\n');
fprintf('Time: %.6f seconds\n', trainingTime);

%% 6. Prediction

fprintf('\n========== PREDICTION ==========\n');

[Ypred, TSE, R2corr] = MLSSVRPredict( ...
    tstX, tstY, trnX, alpha, b, lambda, p);

fprintf('Prediction completed.\n');

%% 7. Calculate additional metrics

errors = Ypred - tstY;

MAE = mean(abs(errors), 1);

RMSE = sqrt(mean(errors.^2, 1));

SSE = sum(errors.^2, 1);

SST = sum((tstY - mean(tstY, 1)).^2, 1);

R2standard = NaN(1, size(tstY, 2));

for j = 1:size(tstY, 2)
    if SST(j) > eps
        R2standard(j) = 1 - SSE(j) / SST(j);
    end
end

relativeError = NaN(1, size(tstY, 2));

for j = 1:size(tstY, 2)
    valid = abs(tstY(:, j)) > eps;

    if any(valid)
        relativeError(j) = 100 * mean( ...
            abs(errors(valid, j)) ./ abs(tstY(valid, j)));
    end
end

%% 8. Display metrics

fprintf('\n========== RESULTS ==========\n');

for j = 1:size(tstY, 2)

    fprintf('\nOutput %d\n', j);

    fprintf('MAE: %.8f\n', MAE(j));
    fprintf('RMSE: %.8f\n', RMSE(j));

    fprintf('Standard R2: %.8f\n', R2standard(j));
    fprintf('Correlation R2: %.8f\n', R2corr(j));

    fprintf('Relative Error: %.4f %%\n', ...
        relativeError(j));

    fprintf('TSE: %.8f\n', TSE(j));

end

%% 9. Save results

results.gamma = gamma;
results.lambda = lambda;
results.p = p;

results.MAE = MAE;
results.RMSE = RMSE;

results.R2standard = R2standard;
results.R2corr = R2corr;

results.relativeError = relativeError;
results.TSE = TSE;

results.trainingTime = trainingTime;

results.predictions = Ypred;
results.actual = tstY;

results.alpha = alpha;
results.b = b;

results.dataset = 'polymer.mat';

save(fullfile(experimentFolder, ...
    'original_check_results.mat'), 'results');

fprintf('\n================================\n');
fprintf('EXPERIMENT 00 COMPLETED\n');
fprintf('Results saved successfully.\n');
fprintf('================================\n');

