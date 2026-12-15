
function run_learning_curve()

%% EXPERIMENT 02: LEARNING CURVE
%
% Compare:
% 1. Single-Output LS-SVR
% 2. Multi-Output MLSSVR
%
% 2000 materials
% Fixed test set: 400
% Training pool: 1600
% Training sizes: 200, 500, 1000, 1400, 1600
% Repetitions: 3
%
% All model parameters tuned on a calibration set
% of 200 materials using 3-fold CV.
%
% X and Y are transformed using log10.
% Evaluation is performed in physical units.

clc;

%% 1. PROJECT CONFIGURATION

scriptPath = mfilename('fullpath');

experimentFolder = fileparts(scriptPath);

projectRoot = fileparts(fileparts(experimentFolder));

cd(projectRoot);
addpath(projectRoot);
rehash;

fprintf('Project root: %s\n', projectRoot);

%% 2. LOAD DATASET

D = load(fullfile(experimentFolder, 'dataset.mat'));

X = D.X;
Y = D.Y(:, 1:2);

stratumID = D.stratumID;

testIDs = find(D.testIdx);
trainPoolIDs = D.trainPoolProfileIDs;

trainingSizes = D.trainingSizes;

assert(length(testIDs) == 400);
assert(length(trainPoolIDs) == 1600);

assert(isempty(intersect(testIDs, trainPoolIDs)));

assert(all(X(:) > 0));
assert(all(Y(:) > 0));

%% 3. LOG TRANSFORMATION

Xlog = log10(X);
Ylog = log10(Y);

Xtest = Xlog(testIDs, :);
YtestLog = Ylog(testIDs, :);
YtestPhysical = Y(testIDs, :);

numberOfTest = length(testIDs);
numberOfSizes = length(trainingSizes);

targetNames = {'Kxx', 'Kyy'};

%% 4. EXPERIMENT CONFIGURATION

numberOfRepeats = 3;
numberOfFolds = 3;
calibrationSize = 200;

cvSeed = 20261214;

assert(calibrationSize <= length(D.trainingOrder));

%% 5. HYPERPARAMETER GRIDS

gammaGrid = 2.^(-5:5:15);

lambdaGrid = 2.^(-16:4:4);

%% 6. CALCULATE RBF SCALE

calibrationIDs = D.trainingOrder(1:calibrationSize);

Xcal = Xlog(calibrationIDs, :);
Ycal = Ylog(calibrationIDs, :);

numberCalibration = size(Xcal, 1);

pairDistances = zeros( ...
    numberCalibration*(numberCalibration-1)/2, 1);

distanceCounter = 0;

for i = 1:numberCalibration-1

    differences = Xcal(i+1:end, :) - Xcal(i, :);

    currentDistances = sum(differences.^2, 2);

    count = length(currentDistances);

    pairDistances(distanceCounter+1:distanceCounter+count) = ...
        currentDistances;

    distanceCounter = distanceCounter + count;

end

medianDistance = median(pairDistances);

assert(medianDistance > 0);

% Median RBF similarity is approximately 0.5
% at the central P value.

pScale = log(2) / medianDistance;

pGrid = pScale * 2.^(-2:2);

fprintf('\n========== RBF SCALE ==========\n');

fprintf('Median squared distance: %.8f\n', medianDistance);

fprintf('Base P: %.10g\n', pScale);

fprintf('P grid:\n');

disp(pGrid);

%% 7. CREATE STRATIFIED CV FOLDS

cvFoldID = createStratifiedFolds( ...
    calibrationIDs, stratumID, numberOfFolds, cvSeed);

fprintf('\n========== CV FOLDS ==========\n');

for f = 1:numberOfFolds

    fprintf('Fold %d: %d materials\n', ...
        f, sum(cvFoldID == f));

end

%% 8. TUNE MULTI-OUTPUT MLSSVR

fprintf('\n========== MLSSVR HYPERPARAMETER SEARCH ==========\n');

totalMultiCombinations = ...
    length(gammaGrid) * ...
    length(lambdaGrid) * ...
    length(pGrid);

cvResultsMulti = zeros(totalMultiCombinations, 4);

bestMSEMulti = inf;

bestGammaMulti = NaN;
bestLambdaMulti = NaN;
bestPMulti = NaN;

counter = 0;

tic;

for i = 1:length(gammaGrid)

    for j = 1:length(lambdaGrid)

        for k = 1:length(pGrid)

            gamma = gammaGrid(i);
            lambda = lambdaGrid(j);
            p = pGrid(k);

            totalSSE = 0;
            totalN = 0;

            failed = false;

            for f = 1:numberOfFolds

                trainMask = cvFoldID ~= f;
                validMask = cvFoldID == f;

                XcvTrain = Xcal(trainMask, :);
                YcvTrain = Ycal(trainMask, :);

                XcvValid = Xcal(validMask, :);
                YcvValid = Ycal(validMask, :);

                try

                    [alphaCV, bCV] = MLSSVRTrain( ...
                        XcvTrain, YcvTrain, gamma, lambda, p);

                    [predCV, ~, ~] = MLSSVRPredict( ...
                        XcvValid, YcvValid, XcvTrain, ...
                        alphaCV, bCV, lambda, p);

                    if any(~isfinite(predCV(:)))

                        failed = true;
                        break;

                    end

                    errors = predCV - YcvValid;

                    totalSSE = totalSSE + sum(errors(:).^2);
                    totalN = totalN + numel(YcvValid);

                catch

                    failed = true;
                    break;

                end

            end

            if failed
                currentMSE = inf;
            else
                currentMSE = totalSSE / totalN;
            end

            counter = counter + 1;

            cvResultsMulti(counter, :) = ...
                [gamma, lambda, p, currentMSE];

            if currentMSE < bestMSEMulti

                bestMSEMulti = currentMSE;

                bestGammaMulti = gamma;
                bestLambdaMulti = lambda;
                bestPMulti = p;

            end

        end

    end

end

multiTuningTime = toc;

assert(isfinite(bestMSEMulti), ...
    'MLSSVR hyperparameter search failed.');

fprintf('\nBest MLSSVR parameters:\n');

fprintf('Gamma: %.10g\n', bestGammaMulti);
fprintf('Lambda: %.10g\n', bestLambdaMulti);
fprintf('P: %.10g\n', bestPMulti);

fprintf('CV MSE: %.10f\n', bestMSEMulti);
fprintf('Tuning time: %.4f seconds\n', multiTuningTime);

%% 9. TUNE SINGLE-OUTPUT LS-SVR

fprintf('\n========== SINGLE-OUTPUT LS-SVR SEARCH ==========\n');

bestGammaSingle = NaN(1, 2);
bestPSingle = NaN(1, 2);
bestMSESingle = NaN(1, 2);

cvResultsSingle = cell(1, 2);

singleTuningClock = tic;

for target = 1:2

    bestMSE = inf;

    combinations = zeros( ...
        length(gammaGrid)*length(pGrid), 3);

    counter = 0;

    for i = 1:length(gammaGrid)

        for k = 1:length(pGrid)

            gamma = gammaGrid(i);
            p = pGrid(k);

            totalSSE = 0;
            totalN = 0;

            failed = false;

            for f = 1:numberOfFolds

                trainMask = cvFoldID ~= f;
                validMask = cvFoldID == f;

                XcvTrain = Xcal(trainMask, :);
                ycvTrain = Ycal(trainMask, target);

                XcvValid = Xcal(validMask, :);
                ycvValid = Ycal(validMask, target);

                try

                    [alphaSVR, bSVR] = fitSingleLSSVR( ...
                        XcvTrain, ycvTrain, gamma, p);

                    predCV = predictSingleLSSVR( ...
                        XcvValid, XcvTrain, ...
                        alphaSVR, bSVR, p);

                    if any(~isfinite(predCV))

                        failed = true;
                        break;

                    end

                    errors = predCV - ycvValid;

                    totalSSE = totalSSE + sum(errors.^2);
                    totalN = totalN + numel(ycvValid);

                catch

                    failed = true;
                    break;

                end

            end

            if failed
                currentMSE = inf;
            else
                currentMSE = totalSSE / totalN;
            end

            counter = counter + 1;

            combinations(counter, :) = ...
                [gamma, p, currentMSE];

            if currentMSE < bestMSE

                bestMSE = currentMSE;

                bestGammaSingle(target) = gamma;
                bestPSingle(target) = p;

            end

        end

    end

    bestMSESingle(target) = bestMSE;

    cvResultsSingle{target} = combinations;

    fprintf('\nTarget: %s\n', targetNames{target});

    fprintf('Gamma: %.10g\n', bestGammaSingle(target));
    fprintf('P: %.10g\n', bestPSingle(target));

    fprintf('CV MSE: %.10f\n', bestMSE);

end

singleTuningTime = toc(singleTuningClock);

%% 10. INITIALIZE RESULTS

multiMAE = NaN(numberOfSizes, numberOfRepeats, 2);
multiRMSE = NaN(numberOfSizes, numberOfRepeats, 2);
multiR2 = NaN(numberOfSizes, numberOfRepeats, 2);
multiMAPE = NaN(numberOfSizes, numberOfRepeats, 2);
multiLogRMSE = NaN(numberOfSizes, numberOfRepeats, 2);

singleMAE = NaN(numberOfSizes, numberOfRepeats, 2);
singleRMSE = NaN(numberOfSizes, numberOfRepeats, 2);
singleR2 = NaN(numberOfSizes, numberOfRepeats, 2);
singleMAPE = NaN(numberOfSizes, numberOfRepeats, 2);
singleLogRMSE = NaN(numberOfSizes, numberOfRepeats, 2);

multiTrainingTime = NaN(numberOfSizes, numberOfRepeats);
singleTrainingTime = NaN(numberOfSizes, numberOfRepeats);

predictionsMulti = NaN( ...
    numberOfTest, 2, numberOfSizes, numberOfRepeats);

predictionsSingle = NaN( ...
    numberOfTest, 2, numberOfSizes, numberOfRepeats);

trainingOrders = NaN(1600, numberOfRepeats);

%% 11. LEARNING CURVE

fprintf('\n========================================\n');
fprintf('STARTING LEARNING CURVE EXPERIMENT\n');
fprintf('========================================\n');

for repeat = 1:numberOfRepeats

    fprintf('\n========== REPEAT %d / %d ==========\n', ...
        repeat, numberOfRepeats);

    %% Create balanced training order

    if repeat == 1

        currentOrder = D.trainingOrder(:);

    else

        currentOrder = createBalancedOrder( ...
            trainPoolIDs, stratumID, 3000 + repeat);

    end

    trainingOrders(:, repeat) = currentOrder;

    %% Training sizes

    for sizeIndex = 1:numberOfSizes

        nTrain = trainingSizes(sizeIndex);

        currentIDs = currentOrder(1:nTrain);

        Xtrain = Xlog(currentIDs, :);
        YtrainLog = Ylog(currentIDs, :);

        fprintf('\nTraining size: %d materials\n', nTrain);

        %% Multi-output MLSSVR

        tic;

        [alphaMulti, bMulti] = MLSSVRTrain( ...
            Xtrain, YtrainLog, ...
            bestGammaMulti, bestLambdaMulti, bestPMulti);

        trainTimeMulti = toc;

        [predMultiLog, ~, ~] = MLSSVRPredict( ...
            Xtest, YtestLog, Xtrain, ...
            alphaMulti, bMulti, ...
            bestLambdaMulti, bestPMulti);

        assert(all(isfinite(predMultiLog(:))));

        predMultiPhysical = 10.^predMultiLog;

        assert(all(isfinite(predMultiPhysical(:))));

        %% Single-output LS-SVR

        tic;

        predSingleLog = zeros(numberOfTest, 2);

        for target = 1:2

            [alphaSVR, bSVR] = fitSingleLSSVR( ...
                Xtrain, YtrainLog(:, target), ...
                bestGammaSingle(target), bestPSingle(target));

            predSingleLog(:, target) = predictSingleLSSVR( ...
                Xtest, Xtrain, alphaSVR, bSVR, ...
                bestPSingle(target));

        end

        trainTimeSingle = toc;

        assert(all(isfinite(predSingleLog(:))));

        predSinglePhysical = 10.^predSingleLog;

        assert(all(isfinite(predSinglePhysical(:))));

        %% Evaluate physical predictions

        metricsMulti = calculateMetrics( ...
            YtestPhysical, predMultiPhysical);

        metricsSingle = calculateMetrics( ...
            YtestPhysical, predSinglePhysical);

        %% Store metrics

        multiMAE(sizeIndex, repeat, :) = metricsMulti.MAE;
        multiRMSE(sizeIndex, repeat, :) = metricsMulti.RMSE;
        multiR2(sizeIndex, repeat, :) = metricsMulti.R2;
        multiMAPE(sizeIndex, repeat, :) = metricsMulti.MAPE;
        multiLogRMSE(sizeIndex, repeat, :) = metricsMulti.LogRMSE;

        singleMAE(sizeIndex, repeat, :) = metricsSingle.MAE;
        singleRMSE(sizeIndex, repeat, :) = metricsSingle.RMSE;
        singleR2(sizeIndex, repeat, :) = metricsSingle.R2;
        singleMAPE(sizeIndex, repeat, :) = metricsSingle.MAPE;
        singleLogRMSE(sizeIndex, repeat, :) = metricsSingle.LogRMSE;

        multiTrainingTime(sizeIndex, repeat) = trainTimeMulti;
        singleTrainingTime(sizeIndex, repeat) = trainTimeSingle;

        predictionsMulti(:, :, sizeIndex, repeat) = ...
            predMultiPhysical;

        predictionsSingle(:, :, sizeIndex, repeat) = ...
            predSinglePhysical;

        %% Display progress

        fprintf('MLSSVR average MAPE: %.4f %%\n', ...
            mean(metricsMulti.MAPE));

        fprintf('MLSSVR training time: %.4f seconds\n', ...
            trainTimeMulti);

        fprintf('Single LS-SVR average MAPE: %.4f %%\n', ...
            mean(metricsSingle.MAPE));

        fprintf('Single LS-SVR training time: %.4f seconds\n', ...
            trainTimeSingle);

        %% Save intermediate checkpoint

        checkpoint.multiMAPE = multiMAPE;
        checkpoint.singleMAPE = singleMAPE;

        checkpoint.multiTrainingTime = multiTrainingTime;
        checkpoint.singleTrainingTime = singleTrainingTime;

        checkpoint.completedSize = sizeIndex;
        checkpoint.completedRepeat = repeat;

        save(fullfile(experimentFolder, ...
            'learning_curve_checkpoint.mat'), ...
            'checkpoint', '-v7');

    end

end

%% 12. SUMMARY

fprintf('\n========================================\n');
fprintf('FINAL LEARNING CURVE SUMMARY\n');
fprintf('========================================\n');

for i = 1:numberOfSizes

    fprintf('\nTraining materials: %d\n', trainingSizes(i));

    for target = 1:2

        fprintf('\n%s\n', targetNames{target});

        fprintf('MLSSVR MAPE: %.4f +/- %.4f %%\n', ...
            mean(multiMAPE(i,:,target)), ...
            std(multiMAPE(i,:,target)));

        fprintf('Single SVR MAPE: %.4f +/- %.4f %%\n', ...
            mean(singleMAPE(i,:,target)), ...
            std(singleMAPE(i,:,target)));

    end

    fprintf('MLSSVR mean time: %.4f seconds\n', ...
        mean(multiTrainingTime(i,:)));

    fprintf('Single SVR mean time: %.4f seconds\n', ...
        mean(singleTrainingTime(i,:)));

end

%% 13. SAVE FINAL RESULTS

results.trainingSizes = trainingSizes;
results.numberOfRepeats = numberOfRepeats;

results.calibrationIDs = calibrationIDs;
results.cvFoldID = cvFoldID;
results.testIDs = testIDs;

results.Ytest = YtestPhysical;

results.hyperparameters.multi.gamma = bestGammaMulti;
results.hyperparameters.multi.lambda = bestLambdaMulti;
results.hyperparameters.multi.p = bestPMulti;
results.hyperparameters.multi.CVMSE = bestMSEMulti;

results.hyperparameters.single.gamma = bestGammaSingle;
results.hyperparameters.single.p = bestPSingle;
results.hyperparameters.single.CVMSE = bestMSESingle;

results.cvResults.multi = cvResultsMulti;
results.cvResults.single = cvResultsSingle;

results.metrics.multi.MAE = multiMAE;
results.metrics.multi.RMSE = multiRMSE;
results.metrics.multi.R2 = multiR2;
results.metrics.multi.MAPE = multiMAPE;
results.metrics.multi.LogRMSE = multiLogRMSE;

results.metrics.single.MAE = singleMAE;
results.metrics.single.RMSE = singleRMSE;
results.metrics.single.R2 = singleR2;
results.metrics.single.MAPE = singleMAPE;
results.metrics.single.LogRMSE = singleLogRMSE;

results.trainingTime.multi = multiTrainingTime;
results.trainingTime.single = singleTrainingTime;

results.predictions.multi = predictionsMulti;
results.predictions.single = predictionsSingle;

results.trainingOrders = trainingOrders;

results.testSetDescription = ...
    'Fixed independent test set of 400 materials';

results.inputTransformation = 'log10(X)';
results.targetTransformation = 'log10(Kxx,Kyy)';
results.evaluationScale = 'Physical scale';

results.multiTuningTime = multiTuningTime;
results.singleTuningTime = singleTuningTime;

save(fullfile(experimentFolder, 'results.mat'), ...
    'results', '-v7');

%% 14. PLOT LEARNING CURVES

try

    figure('visible', 'off');

    for target = 1:2

        subplot(1, 2, target);

        multiValues = reshape( ...
            multiMAPE(:,:,target), ...
            numberOfSizes, numberOfRepeats);

        singleValues = reshape( ...
            singleMAPE(:,:,target), ...
            numberOfSizes, numberOfRepeats);

        errorbar(trainingSizes, ...
            mean(multiValues, 2), ...
            std(multiValues, 0, 2), '-o');

        hold on;

        errorbar(trainingSizes, ...
            mean(singleValues, 2), ...
            std(singleValues, 0, 2), '-s');

        xlabel('Training materials');
        ylabel('MAPE (%)');

        title(targetNames{target});

        legend('MLSSVR', 'Single-Output LS-SVR', ...
            'Location', 'best');

        grid on;

    end

    print(gcf, fullfile(experimentFolder, ...
        'learning_curve_mape.png'), '-dpng', '-r150');

    close(gcf);

catch err

    fprintf('Plotting warning: %s\n', err.message);

end

fprintf('\n========================================\n');
fprintf('EXPERIMENT 02 COMPLETED\n');
fprintf('Results saved successfully.\n');
fprintf('========================================\n');

end


%% =========================================================
% LOCAL FUNCTIONS
% ==========================================================

function foldID = createStratifiedFolds(ids, stratumID, k, seed)

    rng(seed, 'twister');

    foldID = zeros(length(ids), 1);

    strata = unique(stratumID(ids));

    for s = strata(:)'

        positions = find(stratumID(ids) == s);

        positions = positions(randperm(length(positions)));

        for j = 1:length(positions)

            foldID(positions(j)) = mod(j-1, k) + 1;

        end

    end

end


function order = createBalancedOrder(poolIDs, stratumID, seed)

    rng(seed, 'twister');

    strata = unique(stratumID(poolIDs));

    lists = cell(length(strata), 1);

    for s = 1:length(strata)

        ids = poolIDs(stratumID(poolIDs) == strata(s));

        lists{s} = ids(randperm(length(ids)));

    end

    order = [];

    position = 1;

    while true

        added = false;

        for s = 1:length(strata)

            if position <= length(lists{s})

                order(end+1, 1) = lists{s}(position);

                added = true;

            end

        end

        if ~added
            break;
        end

        position = position + 1;

    end

end


function [alpha, b] = fitSingleLSSVR(X, y, gamma, p)

    n = size(X, 1);

    K = Kerfun('rbf', X, X, p, 0);

    A = [0, ones(1,n); ...
         ones(n,1), K + eye(n)/gamma];

    rhs = [0; y(:)];

    solution = A \ rhs;

    b = solution(1);

    alpha = solution(2:end);

end


function yPred = predictSingleLSSVR( ...
    Xtest, Xtrain, alpha, b, p)

    K = Kerfun('rbf', Xtest, Xtrain, p, 0);

    yPred = K * alpha + b;

end


function metrics = calculateMetrics(yTrue, yPred)

    numberOutputs = size(yTrue, 2);

    metrics.MAE = zeros(1, numberOutputs);
    metrics.RMSE = zeros(1, numberOutputs);
    metrics.R2 = NaN(1, numberOutputs);
    metrics.MAPE = zeros(1, numberOutputs);
    metrics.LogRMSE = zeros(1, numberOutputs);

    for t = 1:numberOutputs

        actual = yTrue(:, t);

        predicted = yPred(:, t);

        errors = predicted - actual;

        metrics.MAE(t) = mean(abs(errors));

        metrics.RMSE(t) = sqrt(mean(errors.^2));

        SSE = sum(errors.^2);

        SST = sum((actual - mean(actual)).^2);

        if SST > eps

            metrics.R2(t) = 1 - SSE/SST;

        end

        metrics.MAPE(t) = 100 * mean( ...
            abs(errors) ./ abs(actual));

        metrics.LogRMSE(t) = sqrt(mean( ...
            (log10(predicted) - log10(actual)).^2));

    end

end

