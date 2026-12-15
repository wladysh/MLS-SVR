
function train_single_output()

clc;
close all;
format short g;

%% 1. PATHS

projectRoot = 'C:/dok/Bachelor/Modell/MLSSVR';

experimentDir = fullfile(projectRoot, ...
    'vergleich MLLSVR-SVR_Cholesky');

codeDir = fullfile(experimentDir, 'code');
dataDir = fullfile(experimentDir, 'data');
resultsDir = fullfile(experimentDir, 'results');

if exist(resultsDir, 'dir') ~= 7
    mkdir(resultsDir);
end

addpath(codeDir, '-begin');

datasetFile = fullfile(dataDir, 'dataset_2000.mat');

if exist(datasetFile, 'file') ~= 2
    error('Dataset not found: %s', datasetFile);
end

if exist('Kerfun', 'file') ~= 2
    error('Kerfun.m not found.');
end

%% 2. LOAD DATA

D = load(datasetFile);

X = D.X;

% Target columns: [Kxx, Kxy, Kyy].
% Only Kxx and Kyy are used.

Y = D.Y(:, [1 3]);

trainingPoolIDs = D.trainingPoolIDs(:);
testIDs = D.testIDs(:);
trainingOrder = D.trainingOrder;

Xtrain = X(trainingPoolIDs, :);
Ytrain = Y(trainingPoolIDs, :);

Xtest = X(testIDs, :);
Ytest = Y(testIDs, :);

fprintf('\n========================================\n');
fprintf('DATASET LOADED\n');
fprintf('========================================\n');

fprintf('X dimensions: %d x %d\n', size(X, 1), size(X, 2));
fprintf('Y dimensions: %d x %d\n', size(Y, 1), size(Y, 2));

fprintf('Training samples: %d\n', size(Xtrain, 1));
fprintf('Test samples: %d\n', size(Xtest, 1));

%% 3. CALIBRATION DATA

nCalibration = 300;

calibrationIDs = trainingOrder(1:nCalibration, 1);

Xcal = X(calibrationIDs, :);
Ycal = Y(calibrationIDs, :);

foldAssignment = mod((1:nCalibration)' - 1, 3) + 1;

fprintf('\nCROSS-VALIDATION SETUP\n');

for fold = 1:3

    fprintf('Fold %d: %d validation samples\n', ...
        fold, sum(foldAssignment == fold));

end

%% 4. KERNEL SCALE

% Calculate pairwise squared Euclidean distances.

squaredNorms = sum(Xcal.^2, 2);

distanceMatrix = ...
    bsxfun(@plus, squaredNorms, squaredNorms') ...
    - 2 * (Xcal * Xcal');

distanceMatrix = max(distanceMatrix, 0);

upperMask = triu(true(nCalibration), 1);

pairwiseDistances = distanceMatrix(upperMask);

medianDistance = median(pairwiseDistances);

pBase = log(2) / medianDistance;

pGrid = pBase .* 2.^(-4:4);

fprintf('\nKERNEL SCALE\n');
fprintf('Median squared distance: %.10g\n', medianDistance);
fprintf('Base P: %.10e\n', pBase);

%% 5. HYPERPARAMETER GRID

gammaGrid = [0.25 1 4 16 64];

nGamma = numel(gammaGrid);
nP = numel(pGrid);

fprintf('\nPARAMETER SEARCH\n');
fprintf('Gamma values: %d\n', nGamma);
fprintf('P values: %d\n', nP);
fprintf('Combinations per model: %d\n', nGamma * nP);

%% 6. INITIALIZE TWO INDEPENDENT MODELS

outputNames = {'Kxx', 'Kyy'};

bestGamma = zeros(1, 2);
bestP = zeros(1, 2);
bestCVRMSE = zeros(1, 2);

searchResults = cell(1, 2);

alphaSingle = cell(1, 2);
bSingle = zeros(1, 2);

predictedY = zeros(size(Ytest));

trainingTimes = zeros(1, 2);
predictionTimes = zeros(1, 2);

metrics = struct();

%% 7. TRAIN TWO INDEPENDENT SINGLE-OUTPUT MODELS

for t = 1:2

    fprintf('\n========================================\n');
    fprintf('TRAINING SINGLE-OUTPUT MODEL: %s\n', ...
        outputNames{t});
    fprintf('========================================\n');

    yCalibration = Ycal(:, t);

    candidate = 0;
    bestScore = Inf;

    currentResults = zeros(nGamma * nP, 3);

    %% 7A. CROSS-VALIDATION

    for ig = 1:nGamma

        for ip = 1:nP

            candidate = candidate + 1;

            gammaValue = gammaGrid(ig);
            pValue = pGrid(ip);

            foldScores = zeros(3, 1);

            for fold = 1:3

                fitMask = foldAssignment ~= fold;
                validationMask = foldAssignment == fold;

                Xfit = Xcal(fitMask, :);
                yfit = yCalibration(fitMask);

                Xvalidation = Xcal(validationMask, :);
                yvalidation = yCalibration(validationMask);

                % Cholesky-based LS-SVR training.

                [alpha, bias] = trainSingleLS( ...
                    Xfit, yfit, gammaValue, pValue);

                % Prediction.

                prediction = predictSingleLS( ...
                    Xvalidation, Xfit, alpha, bias, pValue);

                % Validation RMSE.

                foldScores(fold) = sqrt(mean( ...
                    (prediction - yvalidation).^2));

            end

            % Mean RMSE over three folds.

            cvRMSE = mean(foldScores);

            currentResults(candidate, :) = [
                gammaValue, pValue, cvRMSE
            ];

            if cvRMSE < bestScore

                bestScore = cvRMSE;
                bestGamma(t) = gammaValue;
                bestP(t) = pValue;

            end

        end

    end

    bestCVRMSE(t) = bestScore;
    searchResults{t} = currentResults;

    fprintf('\nBest parameters for %s:\n', outputNames{t});
    fprintf('Gamma: %.10g\n', bestGamma(t));
    fprintf('P: %.10e\n', bestP(t));
    fprintf('CV RMSE: %.8f D\n', bestCVRMSE(t));

    %% 7B. FINAL TRAINING ON 1600 SAMPLES

    tic;

    [alphaSingle{t}, bSingle(t)] = trainSingleLS( ...
        Xtrain, Ytrain(:, t), bestGamma(t), bestP(t));

    trainingTimes(t) = toc;

    fprintf('Final training time: %.6f seconds\n', ...
        trainingTimes(t));

    %% 7C. PREDICTION ON THE SAME 400 TEST SAMPLES

    tic;

    predictedY(:, t) = predictSingleLS( ...
        Xtest, Xtrain, ...
        alphaSingle{t}, bSingle(t), bestP(t));

    predictionTimes(t) = toc;

    %% 7D. TEST METRICS

    actual = Ytest(:, t);
    predicted = predictedY(:, t);

    errors = predicted - actual;

    mae = mean(abs(errors));
    rmse = sqrt(mean(errors.^2));

    sse = sum(errors.^2);
    sst = sum((actual - mean(actual)).^2);

    r2 = 1 - sse / sst;

    negativeCount = sum(predicted <= 0);

    metrics(t).name = outputNames{t};
    metrics(t).MAE = mae;
    metrics(t).RMSE = rmse;
    metrics(t).R2 = r2;
    metrics(t).negativePredictions = negativeCount;

    metrics(t).actualMin = min(actual);
    metrics(t).actualMax = max(actual);

    metrics(t).predictedMin = min(predicted);
    metrics(t).predictedMax = max(predicted);

    fprintf('\nTEST RESULTS: %s\n', outputNames{t});

    fprintf('MAE: %.6f D\n', mae);
    fprintf('RMSE: %.6f D\n', rmse);
    fprintf('R2: %.6f\n', r2);

    fprintf('Actual min/max: %.6f / %.6f D\n', ...
        min(actual), max(actual));

    fprintf('Predicted min/max: %.6f / %.6f D\n', ...
        min(predicted), max(predicted));

    fprintf('Non-positive predictions: %d / %d\n', ...
        negativeCount, numel(predicted));

    fprintf('Prediction time: %.6f seconds\n', ...
        predictionTimes(t));

end

%% 8. TOTAL TRAINING TIME

totalTrainingTime = sum(trainingTimes);

fprintf('\n========================================\n');
fprintf('SINGLE-OUTPUT TRAINING COMPLETE\n');
fprintf('========================================\n');

fprintf('Kxx model time: %.6f seconds\n', trainingTimes(1));
fprintf('Kyy model time: %.6f seconds\n', trainingTimes(2));

fprintf('Total training time: %.6f seconds\n', ...
    totalTrainingTime);

fprintf('Total prediction time: %.6f seconds\n', ...
    sum(predictionTimes));

%% 9. PLOT ACTUAL VS PREDICTED

figure('Color', 'w', 'Name', ...
    'Single-Output LS-SVR Cholesky Predictions');

for t = 1:2

    subplot(1, 2, t);

    actual = Ytest(:, t);
    predicted = predictedY(:, t);

    plot(actual, predicted, 'o');
    hold on;

    minValue = min([actual; predicted]);
    maxValue = max([actual; predicted]);

    plot([minValue maxValue], ...
         [minValue maxValue], 'k--');

    xlabel('Actual permeability (D)');
    ylabel('Predicted permeability (D)');

    title(outputNames{t});

    axis square;
    grid on;
    hold off;

end

plotFile = fullfile(resultsDir, ...
    'single_output_predictions.png');

print(gcf, plotFile, '-dpng', '-r150');

%% 10. COMPARE WITH MULTI-OUTPUT RESULTS

multiFile = fullfile(resultsDir, ...
    'multi_output_results.mat');

if exist(multiFile, 'file') == 2

    M = load(multiFile, 'results');

    if ~isequal(testIDs(:), M.results.testIDs(:))
        error('Multi and Single models use different test samples.');
    end

    fprintf('\n========================================\n');
    fprintf('MULTI-OUTPUT VS SINGLE-OUTPUT\n');
    fprintf('========================================\n');

    fprintf('\n%-12s %-14s %-14s\n', ...
        'Metric', 'Multi RMSE', 'Single RMSE');

    for t = 1:2

        fprintf('\n%s\n', outputNames{t});

        fprintf('RMSE:       %.6f       %.6f\n', ...
            M.results.metrics(t).RMSE, metrics(t).RMSE);

        fprintf('R2:         %.6f       %.6f\n', ...
            M.results.metrics(t).R2, metrics(t).R2);

        fprintf('MAE:        %.6f       %.6f\n', ...
            M.results.metrics(t).MAE, metrics(t).MAE);

        fprintf('Non-positive predictions: %d       %d\n', ...
            M.results.metrics(t).negativePredictions, ...
            metrics(t).negativePredictions);

    end

    fprintf('\nTraining time:\n');

    fprintf('Multi-Output: %.6f seconds\n', ...
        M.results.trainingTime);

    fprintf('Single-Output total: %.6f seconds\n', ...
        totalTrainingTime);

else

    fprintf('\nMulti-Output results file not found.\n');

end

%% 11. SAVE RESULTS

results = struct();

results.method = ...
    'Two independent Single-Output LS-SVR models using Cholesky';

results.trainingPoolIDs = trainingPoolIDs;
results.testIDs = testIDs;

results.calibrationIDs = calibrationIDs;
results.foldAssignment = foldAssignment;

results.bestGamma = bestGamma;
results.bestP = bestP;
results.bestCVRMSE = bestCVRMSE;

results.searchResults = searchResults;

results.alpha = alphaSingle;
results.b = bSingle;

results.trainingTimes = trainingTimes;
results.totalTrainingTime = totalTrainingTime;

results.predictionTimes = predictionTimes;

results.Ytest = Ytest;
results.predictedY = predictedY;

results.metrics = metrics;

results.plotFile = plotFile;

resultsFile = fullfile(resultsDir, ...
    'single_output_results.mat');

save(resultsFile, 'results', '-v7');

fprintf('\n========================================\n');
fprintf('SINGLE-OUTPUT RESULTS SAVED\n');
fprintf('========================================\n');

fprintf('Results: %s\n', resultsFile);
fprintf('Plot: %s\n', plotFile);

end


%% LOCAL FUNCTION 1: TRAIN SINGLE-OUTPUT LS-SVR
% Cholesky-based implementation.

function [alpha, bias] = trainSingleLS( ...
    Xtrain, ytrain, gammaValue, pValue)

    %% 1. VALIDATION

    n = size(Xtrain, 1);

    if numel(ytrain) ~= n
        error('Xtrain and ytrain must have equal sample counts.');
    end

    if gammaValue <= 0
        error('Gamma must be positive.');
    end

    ytrain = ytrain(:);

    %% 2. RBF KERNEL

    K = Kerfun('rbf', Xtrain, Xtrain, pValue, 0);

    K = (K + K') / 2;

    %% 3. POSITIVE DEFINITE MATRIX

    H = K + eye(n) / gammaValue;

    H = (H + H') / 2;

    %% 4. CHOLESKY DECOMPOSITION

    % H = L * L'

    [L, flag] = chol(H, 'lower');

    if flag ~= 0
        error(['Cholesky decomposition failed for ', ...
               'Single-Output LS-SVR.']);
    end

    %% 5. SOLVE TWO SYSTEMS USING THE SAME FACTORIZATION

    % H * g        = ones(n, 1)
    % H * mVector  = ytrain

    rhs = [ones(n, 1), ytrain];

    % Forward substitution.

    temp = L \ rhs;

    % Backward substitution.

    solution = L' \ temp;

    g = solution(:, 1);
    mVector = solution(:, 2);

    %% 6. CALCULATE BIAS

    denominator = sum(g);

    if ~isfinite(denominator) || abs(denominator) < eps
        error('Invalid denominator when calculating bias.');
    end

    bias = (g' * ytrain) / denominator;

    %% 7. CALCULATE ALPHA

    alpha = mVector - bias * g;

end


%% LOCAL FUNCTION 2: PREDICT SINGLE-OUTPUT LS-SVR

function prediction = predictSingleLS( ...
    Xnew, Xtrain, alpha, bias, pValue)

    K = Kerfun('rbf', Xnew, Xtrain, pValue, 0);

    prediction = K * alpha + bias;

end

