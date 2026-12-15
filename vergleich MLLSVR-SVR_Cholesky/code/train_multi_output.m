clear;
clc;
close all;
format short g;

%% PATHS

projectRoot = 'C:/dok/Bachelor/Modell/MLSSVR';

experimentDir = fullfile(projectRoot, ...
    'vergleich MLLSVR-SVR_Cholesky');

codeDir = fullfile(experimentDir, 'code');
dataDir = fullfile(experimentDir, 'data');
resultsDir = fullfile(experimentDir, 'results');

addpath(codeDir, '-begin');

datasetFile = fullfile(dataDir, 'dataset_2000.mat');

if exist(datasetFile, 'file') ~= 2
    error('Dataset not found: %s', datasetFile);
end

%% 2. CHECK ORIGINAL MLSSVR FUNCTIONS

if exist('MLSSVRTrain', 'file') ~= 2 || ...
   exist('MLSSVRPredict', 'file') ~= 2 || ...
   exist('Kerfun', 'file') ~= 2

    error('Original MLSSVR functions are missing.');

end

%% 3. LOAD DATASET

D = load(datasetFile);

X = D.X;

% IMPORTANT:
% Y columns are [Kxx, Kxy, Kyy].
% We train only Kxx and Kyy.

Y = D.Y(:, [1 3]);

trainingPoolIDs = D.trainingPoolIDs(:);
testIDs = D.testIDs(:);
trainingOrder = D.trainingOrder;

XtrainPool = X(trainingPoolIDs, :);
YtrainPool = Y(trainingPoolIDs, :);

Xtest = X(testIDs, :);
Ytest = Y(testIDs, :);

fprintf('\nDATASET LOADED\n');
fprintf('X: %d x %d\n', size(X,1), size(X,2));
fprintf('Y: %d x %d [Kxx, Kyy]\n', size(Y,1), size(Y,2));

fprintf('Training pool: %d\n', size(XtrainPool,1));
fprintf('Test samples: %d\n', size(Xtest,1));

%% 4. CALIBRATION DATA FOR CROSS-VALIDATION

nCalibration = 300;

calibrationIDs = trainingOrder(1:nCalibration, 1);

Xcal = X(calibrationIDs, :);
Ycal = Y(calibrationIDs, :);

% Three balanced folds.
foldAssignment = mod((1:nCalibration)' - 1, 3) + 1;

fprintf('\nCROSS-VALIDATION SETUP\n');
fprintf('Calibration samples: %d\n', nCalibration);

for fold = 1:3

    fprintf('Fold %d validation samples: %d\n', ...
        fold, sum(foldAssignment == fold));

end

%% 5. CALCULATE RBF KERNEL SCALE

% Calculate squared pairwise Euclidean distances.

squaredNorms = sum(Xcal.^2, 2);

distanceMatrix = ...
    bsxfun(@plus, squaredNorms, squaredNorms') ...
    - 2 * (Xcal * Xcal');

distanceMatrix = max(distanceMatrix, 0);

upperMask = triu(true(nCalibration), 1);

pairwiseDistances = distanceMatrix(upperMask);

medianDistance = median(pairwiseDistances);

pBase = log(2) / medianDistance;

fprintf('\nKERNEL SCALE\n');
fprintf('Median squared distance: %.10g\n', medianDistance);
fprintf('Base P: %.10e\n', pBase);

%% 6. HYPERPARAMETER GRID

gammaGrid = [0.25 1 4 16 64];

lambdaGrid = [
    2^-16
    2^-12
    2^-8
    2^-4
    1
    16
];

pGrid = pBase .* 2.^(-4:4);

nGamma = numel(gammaGrid);
nLambda = numel(lambdaGrid);
nP = numel(pGrid);

nCandidates = nGamma * nLambda * nP;

searchResults = zeros(nCandidates, 4);

fprintf('\nPARAMETER SEARCH\n');
fprintf('Gamma values: %d\n', nGamma);
fprintf('Lambda values: %d\n', nLambda);
fprintf('P values: %d\n', nP);
fprintf('Total combinations: %d\n', nCandidates);

%% 7. THREE-FOLD CROSS-VALIDATION

bestScore = Inf;

bestGamma = NaN;
bestLambda = NaN;
bestP = NaN;

candidate = 0;

searchTimer = tic;

for ig = 1:nGamma

    for il = 1:nLambda

        for ip = 1:nP

            candidate = candidate + 1;

            gammaValue = gammaGrid(ig);
            lambdaValue = lambdaGrid(il);
            pValue = pGrid(ip);

            foldScores = zeros(3, 1);

            for fold = 1:3

                fitMask = foldAssignment ~= fold;
                validationMask = foldAssignment == fold;

                Xfit = Xcal(fitMask, :);
                Yfit = Ycal(fitMask, :);

                Xvalidation = Xcal(validationMask, :);
                Yvalidation = Ycal(validationMask, :);

                [alpha, b] = MLSSVRTrain( ...
                    Xfit, Yfit, ...
                    gammaValue, lambdaValue, pValue);

                [predictedY, ~, ~] = MLSSVRPredict( ...
                    Xvalidation, Yvalidation, ...
                    Xfit, alpha, b, ...
                    lambdaValue, pValue);

                errors = predictedY - Yvalidation;

                rmseComponents = sqrt(mean(errors.^2, 1));

                % Both tensor components have equal importance.
                foldScores(fold) = mean(rmseComponents);

            end

            cvScore = mean(foldScores);

            searchResults(candidate, :) = [
                gammaValue, ...
                lambdaValue, ...
                pValue, ...
                cvScore
            ];

            if cvScore < bestScore

                bestScore = cvScore;

                bestGamma = gammaValue;
                bestLambda = lambdaValue;
                bestP = pValue;

            end

        end

    end

    fprintf('Gamma %d/%d completed. Best CV RMSE: %.6f D\n', ...
        ig, nGamma, bestScore);

end

searchTime = toc(searchTimer);

%% 8. PRINT BEST PARAMETERS

fprintf('\n========================================\n');
fprintf('BEST MULTI-OUTPUT PARAMETERS\n');
fprintf('========================================\n');

fprintf('Gamma:  %.10g\n', bestGamma);
fprintf('Lambda: %.10g\n', bestLambda);
fprintf('P:      %.10e\n', bestP);

fprintf('CV RMSE: %.8f D\n', bestScore);
fprintf('Search time: %.2f seconds\n', searchTime);

%% 9. TRAIN FINAL MODEL ON 1600 SAMPLES

fprintf('\nFINAL MODEL TRAINING\n');

tic;

[alphaMulti, bMulti] = MLSSVRTrain( ...
    XtrainPool, YtrainPool, ...
    bestGamma, bestLambda, bestP);

trainingTime = toc;

fprintf('Training completed.\n');
fprintf('Training time: %.6f seconds\n', trainingTime);

%% 10. PREDICT TEST DATA

fprintf('\nPREDICTING TEST DATA\n');

tic;

[predictedY, TSE, R2_original] = MLSSVRPredict( ...
    Xtest, Ytest, ...
    XtrainPool, alphaMulti, bMulti, ...
    bestLambda, bestP);

predictionTime = toc;

fprintf('Prediction completed.\n');
fprintf('Prediction time: %.6f seconds\n', predictionTime);

%% 11. CALCULATE TEST METRICS

outputNames = {'Kxx', 'Kyy'};

metrics = struct();

fprintf('\n========================================\n');
fprintf('MULTI-OUTPUT TEST RESULTS\n');
fprintf('========================================\n');

for t = 1:2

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

    fprintf('\n%s\n', outputNames{t});

    fprintf('MAE: %.6f D\n', mae);
    fprintf('RMSE: %.6f D\n', rmse);
    fprintf('R2: %.6f\n', r2);

    fprintf('Actual min/max: %.6f / %.6f D\n', ...
        min(actual), max(actual));

    fprintf('Predicted min/max: %.6f / %.6f D\n', ...
        min(predicted), max(predicted));

    fprintf('Non-positive predictions: %d / %d\n', ...
        negativeCount, numel(predicted));

end

%% 12. PLOT ACTUAL VS PREDICTED

figure('Color', 'w', 'Name', 'Multi-Output Predictions');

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
    'multi_output_predictions.png');

print(gcf, plotFile, '-dpng', '-r150');

%% 13. SAVE RESULTS

results = struct();

results.method = 'Multi-Output MLSSVR';

results.trainingPoolIDs = trainingPoolIDs;
results.testIDs = testIDs;

results.calibrationIDs = calibrationIDs;
results.foldAssignment = foldAssignment;

results.bestGamma = bestGamma;
results.bestLambda = bestLambda;
results.bestP = bestP;

results.cvRMSE = bestScore;
results.searchResults = searchResults;

results.trainingTime = trainingTime;
results.predictionTime = predictionTime;
results.searchTime = searchTime;

results.alpha = alphaMulti;
results.b = bMulti;

results.Ytest = Ytest;
results.predictedY = predictedY;

results.metrics = metrics;

results.plotFile = plotFile;

resultsFile = fullfile(resultsDir, ...
    'multi_output_results.mat');

save(resultsFile, 'results', '-v7');

fprintf('\n========================================\n');
fprintf('MULTI-OUTPUT EXPERIMENT SAVED\n');
fprintf('========================================\n');

fprintf('Results: %s\n', resultsFile);
fprintf('Plot: %s\n', plotFile);
