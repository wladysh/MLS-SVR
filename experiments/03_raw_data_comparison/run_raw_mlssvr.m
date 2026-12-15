
function run_raw_mlssvr()

    clc;

    fprintf('\n========================================\n');
    fprintf(' RAW DATA MLSSVR EXPERIMENT\n');
    fprintf(' No log transformation\n');
    fprintf('========================================\n');

    %% 1. PATHS

    scriptPath = mfilename('fullpath');
    experimentDir = fileparts(scriptPath);
    repoRoot = fileparts(fileparts(experimentDir));

    addpath(repoRoot);

    datasetFile = fullfile(experimentDir, 'dataset_raw.mat');

    if ~exist(datasetFile, 'file')
        error('dataset_raw.mat not found.');
    end

    if ~exist('MLSSVRTrain', 'file') || ...
       ~exist('MLSSVRPredict', 'file') || ...
       ~exist('Kerfun', 'file')

        error('Original MLSSVR functions were not found.');
    end

    %% 2. LOAD DATA

    D = load(datasetFile);

    X = D.X;
    Y = D.Y(:, 1:2);

    trainingPoolIDs = D.trainingPoolIDs(:);
    testIDs = D.testIDs(:);

    stratumID = D.stratumID;

    fprintf('\nDataset loaded.\n');
    fprintf('X: %d x %d\n', size(X,1), size(X,2));
    fprintf('Y: %d x %d\n', size(Y,1), size(Y,2));

    fprintf('X range: %.6f ... %.6f D\n', ...
        min(X(:)), max(X(:)));

    fprintf('Y range: %.6f ... %.6f D\n', ...
        min(Y(:)), max(Y(:)));

    %% 3. CHECK DATA

    if any(~isfinite(X(:))) || any(~isfinite(Y(:)))
        error('Dataset contains NaN or Inf.');
    end

    if any(Y(:) <= 0)
        error('Kxx and Kyy must be positive.');
    end

    if length(intersect(trainingPoolIDs, testIDs)) ~= 0
        error('Training and test sets overlap.');
    end

    %% 4. HYPERPARAMETER TUNING CONFIGURATION

    calibrationSize = 300;
    numberOfFolds = 3;

    calibrationIDs = ...
        D.trainingOrder(1:calibrationSize, 1);

    calibrationIDs = calibrationIDs(:);

    Xcal = X(calibrationIDs, :);
    Ycal = Y(calibrationIDs, :);

    fprintf('\nCalibration samples: %d\n', ...
        length(calibrationIDs));

    %% 5. CALCULATE RBF PARAMETER SCALE

    % Median squared Euclidean distance.
    % Input data remains in its original physical scale.

    squaredNorms = sum(Xcal.^2, 2);

    distanceMatrix = ...
        bsxfun(@plus, squaredNorms, squaredNorms') ...
        - 2 * (Xcal * Xcal');

    distanceMatrix(distanceMatrix < 0) = 0;

    upperMask = triu(true(calibrationSize), 1);

    pairwiseDistances = distanceMatrix(upperMask);

    medianDistance = median(pairwiseDistances);

    if medianDistance <= 0
        error('Median input distance must be positive.');
    end

    pScale = log(2) / medianDistance;

    fprintf('\nMedian squared distance: %.8e\n', ...
        medianDistance);

    fprintf('Base p value: %.8e\n', pScale);

    %% 6. DEFINE PARAMETER GRID

    gammaGrid = 2.^(-5:5:15);

    lambdaGrid = 2.^(-16:4:4);

    pFactors = [
    0.015625, ...
    0.03125, ...
    0.0625, ...
    0.125, ...
    0.25, ...
    0.5, ...
    1, ...
    2, ...
    4
    ];

    pGrid = pScale .* pFactors;

    fprintf('\nParameter search grid:\n');

    fprintf('Gamma values: ');
    fprintf('%.6g ', gammaGrid);
    fprintf('\n');

    fprintf('Lambda values: ');
    fprintf('%.6g ', lambdaGrid);
    fprintf('\n');

    fprintf('P values: ');
    fprintf('%.6e ', pGrid);
    fprintf('\n');

    totalCombinations = ...
        length(gammaGrid) * ...
        length(lambdaGrid) * ...
        length(pGrid);

    fprintf('\nTotal combinations: %d\n', ...
        totalCombinations);

    %% 7. CREATE STRATIFIED CV FOLDS

    foldID = createStratifiedFolds( ...
        calibrationIDs, stratumID, ...
        numberOfFolds, 20261214);

    fprintf('\nCross-validation fold sizes:\n');

    for f = 1:numberOfFolds

        fprintf('Fold %d: %d validation samples\n', ...
            f, sum(foldID == f));

    end

    %% 8. GRID SEARCH

    fprintf('\n========================================\n');
    fprintf(' STARTING HYPERPARAMETER SEARCH\n');
    fprintf('========================================\n');

    searchResults = zeros(totalCombinations, 4);

    bestScore = Inf;

    bestGamma = NaN;
    bestLambda = NaN;
    bestP = NaN;

    combination = 0;

    for ig = 1:length(gammaGrid)

        gamma = gammaGrid(ig);

        for il = 1:length(lambdaGrid)

            lambda = lambdaGrid(il);

            for ip = 1:length(pGrid)

                p = pGrid(ip);

                combination = combination + 1;

                cvPredictions = NaN(size(Ycal));

                candidateValid = true;

                %% Cross-validation

                for f = 1:numberOfFolds

                    trainPositions = find(foldID ~= f);
                    validationPositions = find(foldID == f);

                    trainIDs = calibrationIDs(trainPositions);
                    validationIDs = calibrationIDs(validationPositions);

                    Xtrain = X(trainIDs, :);
                    Ytrain = Y(trainIDs, :);

                    Xvalidation = X(validationIDs, :);
                    Yvalidation = Y(validationIDs, :);

                    try

                        [alpha, b] = MLSSVRTrain( ...
                            Xtrain, Ytrain, ...
                            gamma, lambda, p);

                        [prediction, ~, ~] = MLSSVRPredict( ...
                            Xvalidation, Yvalidation, ...
                            Xtrain, alpha, b, lambda, p);

                        if any(~isfinite(prediction(:)))
                            candidateValid = false;
                            break;
                        end

                        cvPredictions(validationPositions, :) = ...
                            prediction;

                    catch

                        candidateValid = false;
                        break;

                    end

                end

                %% Calculate pooled CV RMSE in Darcy

                if candidateValid && ...
                   all(isfinite(cvPredictions(:)))

                    score = sqrt(mean( ...
                        (cvPredictions(:) - Ycal(:)).^2));

                else

                    score = Inf;

                end

                searchResults(combination, :) = ...
                    [gamma, lambda, p, score];

                %% Update best parameters

                if score < bestScore

                    bestScore = score;

                    bestGamma = gamma;
                    bestLambda = lambda;
                    bestP = p;

                end

            end

        end

        fprintf('Gamma group %d/%d completed. ', ...
            ig, length(gammaGrid));

        fprintf('Best RMSE so far: %.8f D\n', bestScore);

    end

    if ~isfinite(bestScore)
        error('All parameter combinations failed.');
    end

    %% 9. DISPLAY BEST PARAMETERS

    [~, bestRow] = min(searchResults(:, 4));

nG = length(gammaGrid);
nL = length(lambdaGrid);
nP = length(pGrid);

bestGammaIndex = floor((bestRow - 1) / (nL*nP)) + 1;

remainder = mod(bestRow - 1, nL*nP);

bestLambdaIndex = floor(remainder / nP) + 1;

bestPIndex = mod(bestRow - 1, nP) + 1;

bestOnBoundary = ...
    bestGammaIndex == 1 || bestGammaIndex == nG || ...
    bestLambdaIndex == 1 || bestLambdaIndex == nL || ...
    bestPIndex == 1 || bestPIndex == nP;

fprintf('\nBest parameter grid positions:\n');
fprintf('Gamma index: %d / %d\n', bestGammaIndex, nG);
fprintf('Lambda index: %d / %d\n', bestLambdaIndex, nL);
fprintf('P index: %d / %d\n', bestPIndex, nP);

    fprintf('\n========================================\n');
    fprintf(' BEST HYPERPARAMETERS\n');
    fprintf('========================================\n');

    fprintf('Gamma:  %.10g\n', bestGamma);
    fprintf('Lambda: %.10g\n', bestLambda);
    fprintf('P:      %.10e\n', bestP);

    fprintf('CV RMSE: %.8f D\n', bestScore);

    %% 10. TRAIN FINAL MODEL ON ALL 1600 SAMPLES

    fprintf('\n========================================\n');
    fprintf(' TRAINING FINAL MODEL\n');
    fprintf('========================================\n');

    Xtrain = X(trainingPoolIDs, :);
    Ytrain = Y(trainingPoolIDs, :);

    Xtest = X(testIDs, :);
    Ytest = Y(testIDs, :);

    tic;

    [alpha, b] = MLSSVRTrain( ...
        Xtrain, Ytrain, ...
        bestGamma, bestLambda, bestP);

    trainingTime = toc;

    fprintf('Training completed.\n');
    fprintf('Training time: %.6f seconds\n', trainingTime);

    %% 11. TEST PREDICTIONS

    [predictedY, ~, correlationR2] = MLSSVRPredict( ...
        Xtest, Ytest, Xtrain, ...
        alpha, b, bestLambda, bestP);

    if any(~isfinite(predictedY(:)))
        error('Test predictions contain NaN or Inf.');
    end

    %% 12. CALCULATE TEST METRICS

    metrics = struct();

    outputNames = {'Kxx', 'Kyy'};

    fprintf('\n========================================\n');
    fprintf(' TEST RESULTS\n');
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

        rangeValue = max(actual) - min(actual);
        nrmse = rmse / rangeValue;

        baselinePrediction = mean(Ytrain(:, t));

        baselineRMSE = sqrt(mean( ...
            (baselinePrediction - actual).^2));

        metrics(t).name = outputNames{t};
        metrics(t).MAE = mae;
        metrics(t).RMSE = rmse;
        metrics(t).R2 = r2;
        metrics(t).NRMSE_range = nrmse;
        metrics(t).baselineRMSE = baselineRMSE;
        metrics(t).correlationR2 = correlationR2(t);

        fprintf('\n%s\n', outputNames{t});

        fprintf('MAE:              %.8f D\n', mae);
        fprintf('RMSE:             %.8f D\n', rmse);
        fprintf('R2:               %.8f\n', r2);
        fprintf('NRMSE (range):    %.6f\n', nrmse);

        fprintf('Mean baseline RMSE: %.8f D\n', ...
            baselineRMSE);

        fprintf('Correlation R2:   %.8f\n', ...
            correlationR2(t));

        fprintf('Actual min/max: %.8f / %.8f D\n', ...
            min(actual), max(actual));

        fprintf('Predicted min/max: %.8f / %.8f D\n', ...
            min(predicted), max(predicted));

        fprintf('Negative predictions: %d\n', ...
            sum(predicted < 0));

    end

    %% 13. SAVE RESULTS

    results = struct();

    results.method = 'MLSSVR raw data';
    results.inputTransformation = 'none';
    results.outputTransformation = 'none';
    results.unit = 'Darcy';

    results.calibrationIDs = calibrationIDs;
    results.testIDs = testIDs;
    results.trainingIDs = trainingPoolIDs;

    results.gammaGrid = gammaGrid;
    results.lambdaGrid = lambdaGrid;
    results.pGrid = pGrid;

    results.searchResults = searchResults;

    results.bestGamma = bestGamma;
    results.bestLambda = bestLambda;
    results.bestP = bestP;

    results.cvRMSE = bestScore;
    results.bestOnBoundary = bestOnBoundary;

    results.alpha = alpha;
    results.b = b;

    results.predictedY = predictedY;
    results.actualY = Ytest;

    results.metrics = metrics;
    results.trainingTime = trainingTime;

    results.medianSquaredDistance = medianDistance;
    results.pScale = pScale;

    results.datasetInfo = D.datasetInfo;

    outputFile = fullfile( ...
        experimentDir, 'raw_mlssvr_results.mat');

    save(outputFile, 'results');

    fprintf('\nResults saved:\n%s\n', outputFile);

    %% 14. SAVE PREDICTION PLOT

    figureHandle = figure('visible', 'off');

    for t = 1:2

        subplot(1, 2, t);

        scatter(Ytest(:, t), predictedY(:, t), ...
            16, 'filled');

        hold on;

        plotLimits = [
            min([Ytest(:, t); predictedY(:, t)]), ...
            max([Ytest(:, t); predictedY(:, t)])
        ];

        plot(plotLimits, plotLimits, 'k--', ...
            'LineWidth', 1.2);

        xlabel('Actual permeability (D)');
        ylabel('Predicted permeability (D)');

        title(outputNames{t});

        grid on;
        axis square;

    end

    plotFile = fullfile( ...
        experimentDir, 'raw_mlssvr_predictions.png');

    print(figureHandle, plotFile, '-dpng', '-r150');

    close(figureHandle);

    fprintf('Prediction plot saved:\n%s\n', plotFile);

    %% 15. FINAL MESSAGE

    fprintf('\n========================================\n');
    fprintf(' EXPERIMENT COMPLETED\n');
    fprintf('========================================\n');

    if bestOnBoundary
        fprintf(['WARNING: Best parameters are at a gamma ' ...
            'grid boundary. Consider extending the search.\n']);
    end

end


function foldID = createStratifiedFolds(ids, stratumID, k, seed)

    rng(seed, 'twister');

    foldID = zeros(length(ids), 1);

    strata = unique(stratumID(ids));

    for s = 1:length(strata)

        positions = find(stratumID(ids) == strata(s));

        positions = positions(randperm(length(positions)));

        for j = 1:length(positions)

            foldID(positions(j)) = mod(j - 1, k) + 1;

        end

    end

end

