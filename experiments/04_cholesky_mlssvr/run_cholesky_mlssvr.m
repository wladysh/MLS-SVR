function run_cholesky_mlssvr()

    clc;

    fprintf('\n========================================\n');
    fprintf(' CHOLESKY MLSSVR - RAW INPUT DATA\n');
    fprintf(' Diagonal permeability tensor (Kxy = 0)\n');
    fprintf('========================================\n');

    %% 1. PATHS

    scriptPath = mfilename('fullpath');
    experimentDir = fileparts(scriptPath);
    experimentsDir = fileparts(experimentDir);
    repoRoot = fileparts(experimentsDir);

    addpath(repoRoot);

    sourceDir = fullfile(experimentsDir, ...
        '03_raw_data_comparison');

    datasetFile = fullfile(sourceDir, 'dataset_raw.mat');

    if ~exist(datasetFile, 'file')
        error('dataset_raw.mat not found: %s', datasetFile);
    end

    if ~exist('MLSSVRTrain', 'file') || ...
       ~exist('MLSSVRPredict', 'file') || ...
       ~exist('Kerfun', 'file')

        error('Original MLSSVR functions were not found in repository root.');
    end

    %% 2. LOAD DATA

    D = load(datasetFile);

    X = D.X;
    Kphysical = D.Y(:, 1:2);

    % This first Cholesky experiment is for diagonal tensors only.
    % A full 3-parameter Cholesky model will be used when Kxy is nonzero.

    if size(D.Y, 2) >= 3 && any(abs(D.Y(:, 3)) > 1e-12)
        error(['This script currently assumes Kxy = 0. ', ...
               'Use the full Cholesky parameterization for nonzero Kxy.']);
    end

    if any(Kphysical(:) <= 0) || any(~isfinite(Kphysical(:)))
        error('Kxx and Kyy must be finite and strictly positive.');
    end

    trainingPoolIDs = D.trainingPoolIDs(:);
    testIDs = D.testIDs(:);
    trainingOrder = D.trainingOrder;
    trainingSizes = D.trainingSizes;

    fprintf('\nDataset loaded.\n');
    fprintf('X: %d x %d\n', size(X, 1), size(X, 2));
    fprintf('Physical targets: %d x 2 (Kxx, Kyy)\n', ...
        size(Kphysical, 1));
    fprintf('Input range: %.6f ... %.6f D\n', ...
        min(X(:)), max(X(:)));
    fprintf('Kxx range: %.6f ... %.6f D\n', ...
        min(Kphysical(:,1)), max(Kphysical(:,1)));
    fprintf('Kyy range: %.6f ... %.6f D\n', ...
        min(Kphysical(:,2)), max(Kphysical(:,2)));

    %% 3. CHOLESKY TARGET PARAMETERIZATION

    % For the current diagonal tensor:
    %
    % K = [Kxx  0  ]
    %     [ 0   Kyy]
    %
    % L = [a  0]
    %     [0  c]
    %
    % K = L * L'
    %
    % a = exp(u), c = exp(w)
    %
    % Therefore:
    % Kxx = exp(2*u)
    % Kyy = exp(2*w)
    %
    % The network predicts u and w. Inputs X are NOT transformed.

    Z = 0.5 .* log(Kphysical);

    fprintf('\nCholesky target transformation:\n');
    fprintf('Z1 = 0.5 * ln(Kxx)\n');
    fprintf('Z2 = 0.5 * ln(Kyy)\n');
    fprintf('Input X transformation: none\n');

    %% 4. TRAIN / TEST VALIDATION

    if ~isempty(intersect(trainingPoolIDs, testIDs))
        error('Training pool and test set overlap.');
    end

    if length(testIDs) ~= 400 || length(trainingPoolIDs) ~= 1600
        warning('Expected 1600 training-pool and 400 test samples.');
    end

    calibrationSize = 300;
    numberOfFolds = 3;

    calibrationIDs = trainingOrder(1:calibrationSize, 1);
    calibrationIDs = calibrationIDs(:);

    if length(unique(calibrationIDs)) ~= calibrationSize
        error('Calibration IDs contain duplicates.');
    end

    Xcal = X(calibrationIDs, :);
    Zcal = Z(calibrationIDs, :);
    Kcal = Kphysical(calibrationIDs, :);

    fprintf('\nCalibration samples: %d\n', calibrationSize);
    fprintf('Test samples: %d\n', length(testIDs));

    %% 5. RBF PARAMETER SCALE FROM RAW INPUT X

    squaredNorms = sum(Xcal.^2, 2);

    distanceMatrix = ...
        bsxfun(@plus, squaredNorms, squaredNorms') ...
        - 2 .* (Xcal * Xcal');

    distanceMatrix(distanceMatrix < 0) = 0;

    upperMask = triu(true(calibrationSize), 1);
    pairwiseDistances = distanceMatrix(upperMask);

    medianDistance = median(pairwiseDistances);

    if ~isfinite(medianDistance) || medianDistance <= 0
        error('Could not calculate a positive median input distance.');
    end

    pScale = log(2) / medianDistance;

    %% 6. HYPERPARAMETER GRID

    gammaGrid = 2.^(-5:5:15);

    lambdaGrid = 2.^(-16:4:4);

    pFactors = [
        0.015625, 0.03125, 0.0625, ...
        0.125, 0.25, 0.5, 1, 2, 4
    ];

    pGrid = pScale .* pFactors;

    fprintf('\nMedian squared input distance: %.8e\n', ...
        medianDistance);
    fprintf('p base scale: %.8e\n', pScale);

    fprintf('\nGamma grid: ');
    fprintf('%.6g ', gammaGrid);
    fprintf('\n');

    fprintf('Lambda grid: ');
    fprintf('%.6g ', lambdaGrid);
    fprintf('\n');

    fprintf('P grid: ');
    fprintf('%.6e ', pGrid);
    fprintf('\n');

    totalCombinations = ...
        length(gammaGrid) * length(lambdaGrid) * length(pGrid);

    fprintf('Total combinations: %d\n', totalCombinations);

    %% 7. STRATIFIED CROSS-VALIDATION FOLDS

    foldID = createStratifiedFolds( ...
        calibrationIDs, D.stratumID, numberOfFolds, 20261214);

    fprintf('\nCV fold sizes:\n');

    for f = 1:numberOfFolds
        fprintf('Fold %d: %d validation samples\n', ...
            f, sum(foldID == f));
    end

    %% 8. GRID SEARCH
    %
    % The selection score is calculated after reconstructing Kxx/Kyy
    % in physical Darcy units. This makes the tuning objective directly
    % relevant to the final physical prediction task.

    fprintf('\n========================================\n');
    fprintf(' STARTING CHOLESKY HYPERPARAMETER SEARCH\n');
    fprintf('========================================\n');

    searchResults = NaN(totalCombinations, 6);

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

                cvPredictedK = NaN(size(Kcal));
                candidateValid = true;

                for f = 1:numberOfFolds

                    trainPositions = find(foldID ~= f);
                    validationPositions = find(foldID == f);

                    trainIDs = calibrationIDs(trainPositions);
                    validationIDs = calibrationIDs(validationPositions);

                    Xtrain = X(trainIDs, :);
                    Ztrain = Z(trainIDs, :);

                    Xvalidation = X(validationIDs, :);
                    Zvalidation = Z(validationIDs, :);

                    try

                        [alpha, b] = MLSSVRTrain( ...
                            Xtrain, Ztrain, gamma, lambda, p);

                        [predictedZ, ~, ~] = MLSSVRPredict( ...
                            Xvalidation, Zvalidation, ...
                            Xtrain, alpha, b, lambda, p);

                        if any(~isfinite(predictedZ(:)))
                            candidateValid = false;
                            break;
                        end

                        % Reconstruct the physical diagonal tensor:
                        % Kxx = exp(2*u), Kyy = exp(2*w).

                        if any(2 .* predictedZ(:) > log(realmax))
                            candidateValid = false;
                            break;
                        end

                        predictedK = exp(2 .* predictedZ);

                        if any(~isfinite(predictedK(:))) || ...
                           any(predictedK(:) <= 0)
                            candidateValid = false;
                            break;
                        end

                        cvPredictedK(validationPositions, :) = predictedK;

                    catch
                        candidateValid = false;
                        break;
                    end

                end

                if candidateValid && all(isfinite(cvPredictedK(:)))

                    errorMatrix = cvPredictedK - Kcal;

                    scoreKxx = sqrt(mean(errorMatrix(:,1).^2));
                    scoreKyy = sqrt(mean(errorMatrix(:,2).^2));

                    % Equal weighting of the two tensor components
                    score = sqrt(mean(errorMatrix(:).^2));

                else

                    score = Inf;
                    scoreKxx = Inf;
                    scoreKyy = Inf;

                end

                searchResults(combination, :) = ...
                    [gamma, lambda, p, score, scoreKxx, scoreKyy];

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
        fprintf('Best physical CV RMSE: %.8f D\n', bestScore);

    end

    if ~isfinite(bestScore)
        error('All Cholesky hyperparameter combinations failed.');
    end

    %% 9. BEST PARAMETER POSITIONS AND BOUNDARY CHECK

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

    fprintf('\n========================================\n');
    fprintf(' BEST CHOLESKY HYPERPARAMETERS\n');
    fprintf('========================================\n');

    fprintf('Gamma:  %.10g\n', bestGamma);
    fprintf('Lambda: %.10g\n', bestLambda);
    fprintf('P:      %.10e\n', bestP);
    fprintf('CV RMSE Kxx: %.8f D\n', searchResults(bestRow, 5));
    fprintf('CV RMSE Kyy: %.8f D\n', searchResults(bestRow, 6));
    fprintf('Combined physical CV RMSE: %.8f D\n', bestScore);

    fprintf('\nBest grid positions:\n');
    fprintf('Gamma:  %d / %d\n', bestGammaIndex, nG);
    fprintf('Lambda: %d / %d\n', bestLambdaIndex, nL);
    fprintf('P:      %d / %d\n', bestPIndex, nP);

    %% 10. TRAIN FINAL MODEL ON ALL 1600 TRAINING MATERIALS

    Xtrain = X(trainingPoolIDs, :);
    Ztrain = Z(trainingPoolIDs, :);

    Xtest = X(testIDs, :);
    Ztest = Z(testIDs, :);

    Ktest = Kphysical(testIDs, :);

    fprintf('\n========================================\n');
    fprintf(' TRAINING FINAL CHOLESKY MODEL\n');
    fprintf('========================================\n');

    tic;

    [alpha, b] = MLSSVRTrain( ...
        Xtrain, Ztrain, bestGamma, bestLambda, bestP);

    fitTime = toc;

    fprintf('Final model fitted in %.6f seconds.\n', fitTime);

    %% 11. TEST PREDICTIONS AND CHOLESKY RECONSTRUCTION

    [predictedZ, ~, ~] = MLSSVRPredict( ...
        Xtest, Ztest, Xtrain, alpha, b, bestLambda, bestP);

    if any(~isfinite(predictedZ(:)))
        error('Cholesky latent predictions contain NaN or Inf.');
    end

    if any(2 .* predictedZ(:) > log(realmax))
        error('Predicted Cholesky values are too large to exponentiate.');
    end

    predictedK = exp(2 .* predictedZ);

    if any(~isfinite(predictedK(:))) || any(predictedK(:) <= 0)
        error('Reconstructed permeability is not finite and positive.');
    end

    %% 12. TEST METRICS IN PHYSICAL DARCY UNITS

    outputNames = {'Kxx', 'Kyy'};

    metrics = struct();

    fprintf('\n========================================\n');
    fprintf(' CHOLESKY TEST RESULTS\n');
    fprintf('========================================\n');

    for t = 1:2

        actual = Ktest(:, t);
        predicted = predictedK(:, t);

        errors = predicted - actual;

        mae = mean(abs(errors));
        rmse = sqrt(mean(errors.^2));

        sse = sum(errors.^2);
        sst = sum((actual - mean(actual)).^2);

        r2 = 1 - sse / sst;

        rangeValue = max(actual) - min(actual);
        nrmse = rmse / rangeValue;

        baselinePrediction = mean(Kphysical(trainingPoolIDs, t));
        baselineRMSE = sqrt(mean((baselinePrediction - actual).^2));

        metrics(t).name = outputNames{t};
        metrics(t).MAE = mae;
        metrics(t).RMSE = rmse;
        metrics(t).R2 = r2;
        metrics(t).NRMSE_range = nrmse;
        metrics(t).baselineRMSE = baselineRMSE;
        metrics(t).negativePredictions = sum(predicted <= 0);

        fprintf('\n%s\n', outputNames{t});
        fprintf('MAE: %.8f D\n', mae);
        fprintf('RMSE: %.8f D\n', rmse);
        fprintf('R2: %.8f\n', r2);
        fprintf('NRMSE (range): %.6f\n', nrmse);
        fprintf('Mean baseline RMSE: %.8f D\n', baselineRMSE);
        fprintf('Actual min/max: %.8f / %.8f D\n', ...
            min(actual), max(actual));
        fprintf('Predicted min/max: %.8f / %.8f D\n', ...
            min(predicted), max(predicted));
        fprintf('Non-positive predictions: %d\n', ...
            sum(predicted <= 0));

    end

    %% 13. VERIFY POSITIVE DEFINITENESS

    % Because Kxy = 0, the reconstructed matrix is:
    % [Kxx  0  ]
    % [0    Kyy]
    %
    % Both diagonal components are strictly positive. Therefore the
    % tensor is symmetric positive definite for every finite prediction.

    minKxx = min(predictedK(:,1));
    minKyy = min(predictedK(:,2));

    allSPD = all(predictedK(:) > 0);

    fprintf('\n========================================\n');
    fprintf(' POSITIVE DEFINITENESS CHECK\n');
    fprintf('========================================\n');

    fprintf('Minimum predicted Kxx: %.10e D\n', minKxx);
    fprintf('Minimum predicted Kyy: %.10e D\n', minKyy);
    fprintf('All reconstructed tensors are SPD: %d\n', allSPD);

    %% 14. OPTIONAL COMPARISON WITH RAW MLSSVR

    rawResultsFile = fullfile(sourceDir, 'raw_mlssvr_results.mat');

    rawComparison = struct();
    rawComparison.available = false;

    if exist(rawResultsFile, 'file')

        R = load(rawResultsFile);

        if isfield(R, 'results') && ...
           isequal(testIDs(:), R.results.testIDs(:))

            rawPredictedK = R.results.predictedY;

            rawComparison.available = true;
            rawComparison.rawPredictedK = rawPredictedK;

            fprintf('\n========================================\n');
            fprintf(' RAW MLSSVR VS CHOLESKY MLSSVR\n');
            fprintf('========================================\n');

            for t = 1:2

                rawError = rawPredictedK(:,t) - Ktest(:,t);
                cholError = predictedK(:,t) - Ktest(:,t);

                rawRMSE = sqrt(mean(rawError.^2));
                cholRMSE = sqrt(mean(cholError.^2));

                rawNegative = sum(rawPredictedK(:,t) <= 0);
                cholNegative = sum(predictedK(:,t) <= 0);

                fprintf('\n%s\n', outputNames{t});
                fprintf('Raw MLSSVR RMSE: %.8f D\n', rawRMSE);
                fprintf('Cholesky RMSE:   %.8f D\n', cholRMSE);
                fprintf('Raw non-positive predictions: %d\n', rawNegative);
                fprintf('Cholesky non-positive predictions: %d\n', cholNegative);

                rawComparison.metrics(t).rawRMSE = rawRMSE;
                rawComparison.metrics(t).choleskyRMSE = cholRMSE;
                rawComparison.metrics(t).rawNonPositive = rawNegative;
                rawComparison.metrics(t).choleskyNonPositive = cholNegative;

            end

        end

    end

    %% 15. SAVE RESULTS

    results = struct();

    results.method = 'Cholesky-parameterized MLSSVR';
    results.tensorCase = 'Diagonal permeability tensor, Kxy = 0';
    results.inputTransformation = 'none';
    results.targetParameterization = ...
        'u = 0.5*ln(Kxx), w = 0.5*ln(Kyy)';
    results.reconstruction = ...
        'Kxx = exp(2*u), Kyy = exp(2*w)';
    results.unit = 'Darcy';

    results.trainingIDs = trainingPoolIDs;
    results.calibrationIDs = calibrationIDs;
    results.testIDs = testIDs;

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

    results.ZtestActual = Ztest;
    results.ZtestPredicted = predictedZ;

    results.KtestActual = Ktest;
    results.KtestPredicted = predictedK;

    results.metrics = metrics;
    results.fitTime = fitTime;

    results.positiveDefiniteness.allSPD = allSPD;
    results.positiveDefiniteness.minKxx = minKxx;
    results.positiveDefiniteness.minKyy = minKyy;

    results.rawComparison = rawComparison;

    results.datasetInfo = D.datasetInfo;

    outputFile = fullfile(experimentDir, ...
        'cholesky_mlssvr_results.mat');

    save(outputFile, 'results');

    %% 16. ACTUAL VS PREDICTED PLOT

    figureHandle = figure('visible', 'off');

    subplot(1, 2, 1);

    plot(Ktest(:,1), predictedK(:,1), 'o');
    hold on;

    limits = [
        min([Ktest(:,1); predictedK(:,1)]), ...
        max([Ktest(:,1); predictedK(:,1)])
    ];

    plot(limits, limits, 'k--');
    xlabel('Actual Kxx (D)');
    ylabel('Predicted Kxx (D)');
    title('Cholesky MLSSVR - Kxx');
    grid on;
    hold off;

    subplot(1, 2, 2);

    plot(Ktest(:,2), predictedK(:,2), 'o');
    hold on;

    limits = [
        min([Ktest(:,2); predictedK(:,2)]), ...
        max([Ktest(:,2); predictedK(:,2)])
    ];

    plot(limits, limits, 'k--');
    xlabel('Actual Kyy (D)');
    ylabel('Predicted Kyy (D)');
    title('Cholesky MLSSVR - Kyy');
    grid on;
    hold off;

    plotFile = fullfile(experimentDir, ...
        'cholesky_mlssvr_predictions.png');

    print(figureHandle, plotFile, '-dpng', '-r160');
    close(figureHandle);

    %% 17. FINISH

    fprintf('\n========================================\n');
    fprintf(' CHOLESKY EXPERIMENT COMPLETED\n');
    fprintf('========================================\n');

    fprintf('Results saved:\n%s\n', outputFile);
    fprintf('Prediction plot saved:\n%s\n', plotFile);

    if bestOnBoundary
        fprintf(['WARNING: Best hyperparameter is on a grid boundary. ', ...
            'Consider expanding the search grid.\n']);
    end

    fprintf(['\nReminder: this experiment guarantees positive Kxx/Kyy ', ...
        'for the current diagonal tensor case (Kxy = 0).\n']);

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
