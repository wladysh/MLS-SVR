function run_learning_curve()

clc;
close all;
format short g;

%% 1. PATHS

projectRoot = 'C:/dok/Bachelor/Modell/MLSSVR';

experimentDir = fullfile(projectRoot, ...
    'vergleich MLLSVR-SVR');

addpath(projectRoot);

datasetFile = fullfile(experimentDir, ...
    'dataset_2000.mat');

multiFile = fullfile(experimentDir, ...
    'multi_output_results.mat');

singleFile = fullfile(experimentDir, ...
    'single_output_results.mat');

if exist(datasetFile, 'file') ~= 2 || ...
   exist(multiFile, 'file') ~= 2 || ...
   exist(singleFile, 'file') ~= 2

    error('Dataset or previous model results are missing.');

end

%% 2. CHECK REQUIRED FUNCTIONS

if exist('MLSSVRTrain', 'file') ~= 2 || ...
   exist('MLSSVRPredict', 'file') ~= 2 || ...
   exist('Kerfun', 'file') ~= 2

    error('Required MLSSVR functions were not found.');

end

%% 3. LOAD DATA

D = load(datasetFile);

X = D.X;
Y = D.Y(:, [1 3]);

trainingPoolIDs = D.trainingPoolIDs(:);
testIDs = D.testIDs(:);

trainingOrder = D.trainingOrder;

trainingSizes = D.trainingSizes(:)';
numberOfRepeats = D.numberOfRepeats;

Xtest = X(testIDs, :);
Ytest = Y(testIDs, :);

nSizes = numel(trainingSizes);
nTest = numel(testIDs);

fprintf('\n========================================\n');
fprintf('LEARNING CURVE EXPERIMENT\n');
fprintf('========================================\n');

fprintf('Total materials: %d\n', size(X, 1));
fprintf('Training pool: %d\n', numel(trainingPoolIDs));
fprintf('Fixed test set: %d\n', nTest);

fprintf('Training sizes: ');
fprintf('%d ', trainingSizes);
fprintf('\n');

fprintf('Repeats: %d\n', numberOfRepeats);

%% 4. LOAD PREVIOUSLY SELECTED HYPERPARAMETERS

M = load(multiFile, 'results');
S = load(singleFile, 'results');

MR = M.results;
SR = S.results;

% Check that all experiments use the same test set.

if ~isequal(testIDs(:), MR.testIDs(:)) || ...
   ~isequal(testIDs(:), SR.testIDs(:))

    error('Test sets do not match.');

end

% Multi-Output parameters.

multiGamma = MR.bestGamma;
multiLambda = MR.bestLambda;
multiP = MR.bestP;

% Two Single-Output parameter sets.

singleGamma = SR.bestGamma(:)';
singleP = SR.bestP(:)';

fprintf('\nFIXED HYPERPARAMETERS\n');

fprintf('\nMulti-Output:\n');
fprintf('Gamma:  %.10g\n', multiGamma);
fprintf('Lambda: %.10g\n', multiLambda);
fprintf('P:      %.10e\n', multiP);

fprintf('\nSingle Kxx:\n');
fprintf('Gamma: %.10g\n', singleGamma(1));
fprintf('P:     %.10e\n', singleP(1));

fprintf('\nSingle Kyy:\n');
fprintf('Gamma: %.10g\n', singleGamma(2));
fprintf('P:     %.10e\n', singleP(2));

%% 5. PREALLOCATE RESULTS

rmseMulti = zeros(nSizes, numberOfRepeats, 2);
rmseSingle = zeros(nSizes, numberOfRepeats, 2);

maeMulti = zeros(nSizes, numberOfRepeats, 2);
maeSingle = zeros(nSizes, numberOfRepeats, 2);

r2Multi = zeros(nSizes, numberOfRepeats, 2);
r2Single = zeros(nSizes, numberOfRepeats, 2);

negativeMulti = zeros(nSizes, numberOfRepeats, 2);
negativeSingle = zeros(nSizes, numberOfRepeats, 2);

trainTimeMulti = zeros(nSizes, numberOfRepeats);
trainTimeSingle = zeros(nSizes, numberOfRepeats);

predictTimeMulti = zeros(nSizes, numberOfRepeats);
predictTimeSingle = zeros(nSizes, numberOfRepeats);

predictionsMulti = zeros(nTest, 2, nSizes, numberOfRepeats);
predictionsSingle = zeros(nTest, 2, nSizes, numberOfRepeats);

%% 6. START LEARNING CURVE

fprintf('\n========================================\n');
fprintf('STARTING LEARNING CURVE\n');
fprintf('========================================\n');

experimentTimer = tic;

for i = 1:nSizes

    n = trainingSizes(i);

    fprintf('\n----------------------------------------\n');
    fprintf('TRAINING SIZE: %d\n', n);
    fprintf('----------------------------------------\n');

    for repeat = 1:numberOfRepeats

        fprintf('\nRepeat %d/%d\n', ...
            repeat, numberOfRepeats);

        %% A. SELECT TRAINING SAMPLES

        trainIDs = trainingOrder(1:n, repeat);
        trainIDs = trainIDs(:);

        if any(ismember(trainIDs, testIDs))
            error('Training and test data overlap.');
        end

        Xtrain = X(trainIDs, :);
        Ytrain = Y(trainIDs, :);

        %% B. MULTI-OUTPUT MLSSVR

        tic;

        [alphaMulti, bMulti] = MLSSVRTrain( ...
            Xtrain, Ytrain, ...
            multiGamma, multiLambda, multiP);

        trainTimeMulti(i, repeat) = toc;

        tic;

        [predMulti, ~, ~] = MLSSVRPredict( ...
            Xtest, Ytest, ...
            Xtrain, alphaMulti, bMulti, ...
            multiLambda, multiP);

        predictTimeMulti(i, repeat) = toc;

        predictionsMulti(:, :, i, repeat) = predMulti;

        %% C. TWO SINGLE-OUTPUT LS-SVR MODELS

        tic;

        predSingle = zeros(nTest, 2);

        for t = 1:2

            [alpha, bias] = trainSingleLS( ...
                Xtrain, Ytrain(:, t), ...
                singleGamma(t), singleP(t));

            predSingle(:, t) = predictSingleLS( ...
                Xtest, Xtrain, alpha, bias, singleP(t));

        end

        trainTimeSingle(i, repeat) = toc;

        predictionsSingle(:, :, i, repeat) = predSingle;

        %% D. PREDICTION TIME

        % This timing is measured separately from model fitting.

        tic;

        for t = 1:2

            % Recalculate prediction for timing.
            [alpha, bias] = trainSingleLS( ...
                Xtrain, Ytrain(:, t), ...
                singleGamma(t), singleP(t));

            predictSingleLS( ...
                Xtest, Xtrain, alpha, bias, singleP(t));

        end

        % The above also includes fitting; do not use this value
        % as pure prediction time. We measure prediction separately
        % below using the stored final models in the next section.

        %% E. CALCULATE METRICS

        for t = 1:2

            actual = Ytest(:, t);

            predM = predMulti(:, t);
            predS = predSingle(:, t);

            errorM = predM - actual;
            errorS = predS - actual;

            sst = sum((actual - mean(actual)).^2);

            rmseMulti(i, repeat, t) = ...
                sqrt(mean(errorM.^2));

            rmseSingle(i, repeat, t) = ...
                sqrt(mean(errorS.^2));

            maeMulti(i, repeat, t) = ...
                mean(abs(errorM));

            maeSingle(i, repeat, t) = ...
                mean(abs(errorS));

            r2Multi(i, repeat, t) = ...
                1 - sum(errorM.^2) / sst;

            r2Single(i, repeat, t) = ...
                1 - sum(errorS.^2) / sst;

            negativeMulti(i, repeat, t) = ...
                sum(predM <= 0);

            negativeSingle(i, repeat, t) = ...
                sum(predS <= 0);

        end

        fprintf('Multi RMSE Kxx: %.6f D\n', ...
            rmseMulti(i, repeat, 1));

        fprintf('Multi RMSE Kyy: %.6f D\n', ...
            rmseMulti(i, repeat, 2));

        fprintf('Single RMSE Kxx: %.6f D\n', ...
            rmseSingle(i, repeat, 1));

        fprintf('Single RMSE Kyy: %.6f D\n', ...
            rmseSingle(i, repeat, 2));

        fprintf('Multi fit time: %.6f s\n', ...
            trainTimeMulti(i, repeat));

        fprintf('Single total fit time: %.6f s\n', ...
            trainTimeSingle(i, repeat));

    end
end

totalExperimentTime = toc(experimentTimer);

%% 7. CALCULATE MEANS AND STANDARD DEVIATIONS

meanRMSEMulti = zeros(nSizes, 2);
meanRMSESingle = zeros(nSizes, 2);

stdRMSEMulti = zeros(nSizes, 2);
stdRMSESingle = zeros(nSizes, 2);

meanMAEMulti = zeros(nSizes, 2);
meanMAESingle = zeros(nSizes, 2);

meanR2Multi = zeros(nSizes, 2);
meanR2Single = zeros(nSizes, 2);

stdR2Multi = zeros(nSizes, 2);
stdR2Single = zeros(nSizes, 2);

meanTrainTimeMulti = zeros(nSizes, 1);
meanTrainTimeSingle = zeros(nSizes, 1);

meanNegativeMulti = zeros(nSizes, 2);
meanNegativeSingle = zeros(nSizes, 2);

for i = 1:nSizes

    meanTrainTimeMulti(i) = mean(trainTimeMulti(i, :));
    meanTrainTimeSingle(i) = mean(trainTimeSingle(i, :));

    for t = 1:2

        values = squeeze(rmseMulti(i, :, t));
        meanRMSEMulti(i, t) = mean(values);
        stdRMSEMulti(i, t) = std(values);

        values = squeeze(rmseSingle(i, :, t));
        meanRMSESingle(i, t) = mean(values);
        stdRMSESingle(i, t) = std(values);

        meanMAEMulti(i, t) = ...
            mean(squeeze(maeMulti(i, :, t)));

        meanMAESingle(i, t) = ...
            mean(squeeze(maeSingle(i, :, t)));

        values = squeeze(r2Multi(i, :, t));
        meanR2Multi(i, t) = mean(values);
        stdR2Multi(i, t) = std(values);

        values = squeeze(r2Single(i, :, t));
        meanR2Single(i, t) = mean(values);
        stdR2Single(i, t) = std(values);

        meanNegativeMulti(i, t) = ...
            mean(squeeze(negativeMulti(i, :, t)));

        meanNegativeSingle(i, t) = ...
            mean(squeeze(negativeSingle(i, :, t)));

    end
end

%% 8. PRINT RMSE RESULTS

fprintf('\n========================================\n');
fprintf('LEARNING CURVE: RMSE\n');
fprintf('========================================\n');

for t = 1:2

    if t == 1
        outputName = 'Kxx';
    else
        outputName = 'Kyy';
    end

    fprintf('\n%s\n', outputName);

    fprintf(['N       Multi RMSE       Single RMSE\n' ...
             '---------------------------------------------\n']);

    for i = 1:nSizes

        fprintf('%-7d %.6f +/- %.6f   %.6f +/- %.6f\n', ...
            trainingSizes(i), ...
            meanRMSEMulti(i, t), ...
            stdRMSEMulti(i, t), ...
            meanRMSESingle(i, t), ...
            stdRMSESingle(i, t));

    end
end

%% 9. PRINT R2 RESULTS

fprintf('\n========================================\n');
fprintf('LEARNING CURVE: R2\n');
fprintf('========================================\n');

for t = 1:2

    if t == 1
        outputName = 'Kxx';
    else
        outputName = 'Kyy';
    end

    fprintf('\n%s\n', outputName);

    fprintf(['N       Multi R2         Single R2\n' ...
             '---------------------------------------------\n']);

    for i = 1:nSizes

        fprintf('%-7d %.6f +/- %.6f   %.6f +/- %.6f\n', ...
            trainingSizes(i), ...
            meanR2Multi(i, t), ...
            stdR2Multi(i, t), ...
            meanR2Single(i, t), ...
            stdR2Single(i, t));

    end
end

%% 10. PRINT TIME RESULTS

fprintf('\n========================================\n');
fprintf('TRAINING TIME\n');
fprintf('========================================\n');

fprintf('N       Multi (s)     Single total (s)\n');

for i = 1:nSizes

    fprintf('%-7d %.6f      %.6f\n', ...
        trainingSizes(i), ...
        meanTrainTimeMulti(i), ...
        meanTrainTimeSingle(i));

end

fprintf('\nTotal experiment time: %.2f seconds\n', ...
    totalExperimentTime);

%% 11. PLOT RMSE LEARNING CURVE

x = trainingSizes(:);

figure('Color', 'w', 'Name', 'RMSE Learning Curve');

for t = 1:2

    subplot(1, 2, t);
    hold on;
    grid on;

    h1 = plot(x, meanRMSEMulti(:, t), '-o', ...
        'LineWidth', 1.7, 'MarkerSize', 6);

    h2 = plot(x, meanRMSESingle(:, t), '-s', ...
        'LineWidth', 1.7, 'MarkerSize', 6);

    drawErrorBars(x, meanRMSEMulti(:, t), ...
        stdRMSEMulti(:, t), get(h1, 'Color'));

    drawErrorBars(x, meanRMSESingle(:, t), ...
        stdRMSESingle(:, t), get(h2, 'Color'));

    xlabel('Number of training samples');
    ylabel('RMSE (Darcy)');

    if t == 1
        title('Kxx');
    else
        title('Kyy');
    end

    legend([h1 h2], ...
        {'Multi-Output MLSSVR', 'Single-Output LS-SVR'}, ...
        'Location', 'northeast');

    hold off;

end

rmsePlotFile = fullfile(experimentDir, ...
    'learning_curve_rmse.png');

print(gcf, rmsePlotFile, '-dpng', '-r180');

%% 12. PLOT R2 LEARNING CURVE

figure('Color', 'w', 'Name', 'R2 Learning Curve');

for t = 1:2

    subplot(1, 2, t);
    hold on;
    grid on;

    h1 = plot(x, meanR2Multi(:, t), '-o', ...
        'LineWidth', 1.7, 'MarkerSize', 6);

    h2 = plot(x, meanR2Single(:, t), '-s', ...
        'LineWidth', 1.7, 'MarkerSize', 6);

    drawErrorBars(x, meanR2Multi(:, t), ...
        stdR2Multi(:, t), get(h1, 'Color'));

    drawErrorBars(x, meanR2Single(:, t), ...
        stdR2Single(:, t), get(h2, 'Color'));

    xlabel('Number of training samples');
    ylabel('R^2');

    if t == 1
        title('Kxx');
    else
        title('Kyy');
    end

    legend([h1 h2], ...
        {'Multi-Output MLSSVR', 'Single-Output LS-SVR'}, ...
        'Location', 'southeast');

    hold off;

end

r2PlotFile = fullfile(experimentDir, ...
    'learning_curve_r2.png');

print(gcf, r2PlotFile, '-dpng', '-r180');

%% 13. SAVE RESULTS

results = struct();

results.method = 'Learning Curve: Multi vs Single Output';

results.trainingSizes = trainingSizes;
results.numberOfRepeats = numberOfRepeats;

results.trainingPoolIDs = trainingPoolIDs;
results.testIDs = testIDs;
results.trainingOrder = trainingOrder;

results.hyperparameters.multi.gamma = multiGamma;
results.hyperparameters.multi.lambda = multiLambda;
results.hyperparameters.multi.p = multiP;

results.hyperparameters.single.gamma = singleGamma;
results.hyperparameters.single.p = singleP;

results.rmse.multi = rmseMulti;
results.rmse.single = rmseSingle;

results.mae.multi = maeMulti;
results.mae.single = maeSingle;

results.r2.multi = r2Multi;
results.r2.single = r2Single;

results.meanRMSE.multi = meanRMSEMulti;
results.meanRMSE.single = meanRMSESingle;

results.stdRMSE.multi = stdRMSEMulti;
results.stdRMSE.single = stdRMSESingle;

results.meanMAE.multi = meanMAEMulti;
results.meanMAE.single = meanMAESingle;

results.meanR2.multi = meanR2Multi;
results.meanR2.single = meanR2Single;

results.stdR2.multi = stdR2Multi;
results.stdR2.single = stdR2Single;

results.negativePredictions.multi = negativeMulti;
results.negativePredictions.single = negativeSingle;

results.meanNegative.multi = meanNegativeMulti;
results.meanNegative.single = meanNegativeSingle;

results.trainingTime.multi = trainTimeMulti;
results.trainingTime.single = trainTimeSingle;

results.meanTrainingTime.multi = meanTrainTimeMulti;
results.meanTrainingTime.single = meanTrainTimeSingle;

results.predictions.multi = predictionsMulti;
results.predictions.single = predictionsSingle;

results.Ytest = Ytest;

results.totalExperimentTime = totalExperimentTime;

results.rmsePlotFile = rmsePlotFile;
results.r2PlotFile = r2PlotFile;

resultsFile = fullfile(experimentDir, ...
    'learning_curve_results.mat');

save(resultsFile, 'results', '-v7');

%% 14. FINISH

fprintf('\n========================================\n');
fprintf('LEARNING CURVE COMPLETED\n');
fprintf('========================================\n');

fprintf('Results: %s\n', resultsFile);
fprintf('RMSE plot: %s\n', rmsePlotFile);
fprintf('R2 plot: %s\n', r2PlotFile);

fprintf('\nEND OF EXPERIMENT\n');

end


%% LOCAL FUNCTION 1: TRAIN SINGLE LS-SVR

function [alpha, bias] = trainSingleLS( ...
    Xtrain, ytrain, gammaValue, pValue)

    n = size(Xtrain, 1);

    K = Kerfun('rbf', Xtrain, Xtrain, pValue, 0);

    A = [
        0, ones(1, n)
        ones(n, 1), K + eye(n) / gammaValue
    ];

    rhs = [0; ytrain(:)];

    solution = A \ rhs;

    bias = solution(1);
    alpha = solution(2:end);

end


%% LOCAL FUNCTION 2: PREDICT SINGLE LS-SVR

function prediction = predictSingleLS( ...
    Xnew, Xtrain, alpha, bias, pValue)

    K = Kerfun('rbf', Xnew, Xtrain, pValue, 0);

    prediction = K * alpha + bias;

end


%% LOCAL FUNCTION 3: DRAW STANDARD DEVIATION BARS

function drawErrorBars(x, y, e, lineColor)

    capWidth = 0.015 * (max(x) - min(x));

    for k = 1:numel(x)

        plot([x(k) x(k)], ...
            [y(k)-e(k) y(k)+e(k)], ...
            '-', 'Color', lineColor);

        plot([x(k)-capWidth x(k)+capWidth], ...
            [y(k)-e(k) y(k)-e(k)], ...
            '-', 'Color', lineColor);

        plot([x(k)-capWidth x(k)+capWidth], ...
            [y(k)+e(k) y(k)+e(k)], ...
            '-', 'Color', lineColor);

    end

end
