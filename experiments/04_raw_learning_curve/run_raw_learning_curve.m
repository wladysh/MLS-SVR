
function run_raw_learning_curve()

    clc;

    fprintf('\n========================================\n');
    fprintf(' RAW DATA LEARNING CURVE\n');
    fprintf(' Multi-Output vs Single-Output LS-SVR\n');
    fprintf('========================================\n');

    %% 1. PATHS

    scriptPath = mfilename('fullpath');
    experimentDir = fileparts(scriptPath);
    repoRoot = fileparts(fileparts(experimentDir));

    addpath(repoRoot);

    %% 2. LOAD DATA

    D = load(fullfile(experimentDir, 'dataset_raw.mat'));

    X = D.X;
    Y = D.Y(:, 1:2);

    testIDs = D.testIDs(:);
    trainingOrder = D.trainingOrder;

    trainingSizes = D.trainingSizes;
    numberOfRepeats = D.numberOfRepeats;

    Xtest = X(testIDs, :);
    Ytest = Y(testIDs, :);

    nSizes = length(trainingSizes);

    fprintf('\nDataset loaded.\n');
    fprintf('Training sizes: ');
    fprintf('%d ', trainingSizes);
    fprintf('\n');

    fprintf('Test samples: %d\n', length(testIDs));
    fprintf('Repeats: %d\n', numberOfRepeats);

    %% 3. FIXED HYPERPARAMETERS

    % Multi-Output MLSSVR

    multiGamma = 1;
    multiLambda = 0.0625;
    multiP = 3.0813606778e-7;

    % Independent Single-Output models

    singleGamma = [32, 32];
    singleP = [3.0813606778e-7, 3.0813606778e-7];

    %% 4. ALLOCATE ARRAYS

    % Dimensions:
    % [training size, repeat, output]

    rmseMulti = zeros(nSizes, numberOfRepeats, 2);
    maeMulti = zeros(nSizes, numberOfRepeats, 2);
    r2Multi = zeros(nSizes, numberOfRepeats, 2);

    rmseSingle = zeros(nSizes, numberOfRepeats, 2);
    maeSingle = zeros(nSizes, numberOfRepeats, 2);
    r2Single = zeros(nSizes, numberOfRepeats, 2);

    rmseBaseline = zeros(nSizes, numberOfRepeats, 2);
    r2Baseline = zeros(nSizes, numberOfRepeats, 2);

    negativeMulti = zeros(nSizes, numberOfRepeats, 2);
    negativeSingle = zeros(nSizes, numberOfRepeats, 2);

    timeMulti = zeros(nSizes, numberOfRepeats);
    timeSingle = zeros(nSizes, numberOfRepeats);

    % Store predictions for later analysis

    predictionsMulti = zeros( ...
        length(testIDs), 2, nSizes, numberOfRepeats);

    predictionsSingle = zeros( ...
        length(testIDs), 2, nSizes, numberOfRepeats);

    %% 5. LEARNING CURVE

    fprintf('\n========================================\n');
    fprintf(' STARTING LEARNING CURVE\n');
    fprintf('========================================\n');

    for i = 1:nSizes

        n = trainingSizes(i);

        fprintf('\n----------------------------------------\n');
        fprintf('Training size: %d\n', n);
        fprintf('----------------------------------------\n');

        for repeat = 1:numberOfRepeats

            fprintf('\nRepeat %d/%d\n', ...
                repeat, numberOfRepeats);

            %% Training subset

            trainIDs = trainingOrder(1:n, repeat);
            trainIDs = trainIDs(:);

            Xtrain = X(trainIDs, :);
            Ytrain = Y(trainIDs, :);

            %% A. MULTI-OUTPUT MLSSVR

            tic;

            [alphaMulti, bMulti] = MLSSVRTrain( ...
                Xtrain, Ytrain, ...
                multiGamma, multiLambda, multiP);

            [predMulti, ~, ~] = MLSSVRPredict( ...
                Xtest, Ytest, Xtrain, ...
                alphaMulti, bMulti, multiLambda, multiP);

            timeMulti(i, repeat) = toc;

            %% B. SINGLE-OUTPUT LS-SVR

            tic;

            predSingle = zeros(length(testIDs), 2);

            for t = 1:2

                [alphaSingle, bSingle] = trainSingleLS( ...
                    Xtrain, Ytrain(:, t), ...
                    singleGamma(t), singleP(t));

                predSingle(:, t) = predictSingleLS( ...
                    Xtest, Xtrain, ...
                    alphaSingle, bSingle, singleP(t));

            end

            timeSingle(i, repeat) = toc;

            %% C. CALCULATE METRICS

            for t = 1:2

                actual = Ytest(:, t);

                predictionMulti = predMulti(:, t);
                predictionSingle = predSingle(:, t);

                errorMulti = predictionMulti - actual;
                errorSingle = predictionSingle - actual;

                sst = sum((actual - mean(actual)).^2);

                %% Multi-Output metrics

                rmseMulti(i, repeat, t) = sqrt( ...
                    mean(errorMulti.^2));

                maeMulti(i, repeat, t) = ...
                    mean(abs(errorMulti));

                r2Multi(i, repeat, t) = ...
                    1 - sum(errorMulti.^2) / sst;

                negativeMulti(i, repeat, t) = ...
                    sum(predictionMulti < 0);

                %% Single-Output metrics

                rmseSingle(i, repeat, t) = sqrt( ...
                    mean(errorSingle.^2));

                maeSingle(i, repeat, t) = ...
                    mean(abs(errorSingle));

                r2Single(i, repeat, t) = ...
                    1 - sum(errorSingle.^2) / sst;

                negativeSingle(i, repeat, t) = ...
                    sum(predictionSingle < 0);

                %% Mean baseline

                meanPrediction = mean(Ytrain(:, t));

                baselineError = meanPrediction - actual;

                rmseBaseline(i, repeat, t) = sqrt( ...
                    mean(baselineError.^2));

                r2Baseline(i, repeat, t) = ...
                    1 - sum(baselineError.^2) / sst;

            end

            %% Save predictions in memory

            predictionsMulti(:, :, i, repeat) = predMulti;

            predictionsSingle(:, :, i, repeat) = predSingle;

            %% Progress output

            fprintf('MLSSVR RMSE: Kxx %.5f | Kyy %.5f D\n', ...
                rmseMulti(i, repeat, 1), ...
                rmseMulti(i, repeat, 2));

            fprintf('Single RMSE: Kxx %.5f | Kyy %.5f D\n', ...
                rmseSingle(i, repeat, 1), ...
                rmseSingle(i, repeat, 2));

        end

    end

    %% 6. AGGREGATE RESULTS

    meanRMSEMulti = mean(rmseMulti, 2);
    stdRMSEMulti = std(rmseMulti, 0, 2);

    meanRMSESingle = mean(rmseSingle, 2);
    stdRMSESingle = std(rmseSingle, 0, 2);

    meanRMSEBaseline = mean(rmseBaseline, 2);
    stdRMSEBaseline = std(rmseBaseline, 0, 2);

    meanR2Multi = mean(r2Multi, 2);
    stdR2Multi = std(r2Multi, 0, 2);

    meanR2Single = mean(r2Single, 2);
    stdR2Single = std(r2Single, 0, 2);

    %% 7. PRINT FINAL TABLE

    fprintf('\n========================================\n');
    fprintf(' FINAL LEARNING CURVE RESULTS\n');
    fprintf('========================================\n');

    for i = 1:nSizes

        fprintf('\nTraining size: %d\n', trainingSizes(i));

        for t = 1:2

            if t == 1
                outputName = 'Kxx';
            else
                outputName = 'Kyy';
            end

            fprintf('\n%s\n', outputName);

            fprintf('MLSSVR RMSE: %.6f +/- %.6f D\n', ...
                meanRMSEMulti(i, 1, t), ...
                stdRMSEMulti(i, 1, t));

            fprintf('Single RMSE: %.6f +/- %.6f D\n', ...
                meanRMSESingle(i, 1, t), ...
                stdRMSESingle(i, 1, t));

            fprintf('Baseline RMSE: %.6f +/- %.6f D\n', ...
                meanRMSEBaseline(i, 1, t), ...
                stdRMSEBaseline(i, 1, t));

            fprintf('MLSSVR R2: %.6f +/- %.6f\n', ...
                meanR2Multi(i, 1, t), ...
                stdR2Multi(i, 1, t));

            fprintf('Single R2: %.6f +/- %.6f\n', ...
                meanR2Single(i, 1, t), ...
                stdR2Single(i, 1, t));

            fprintf('Negative MLSSVR predictions: %.1f\n', ...
                mean(negativeMulti(i, :, t)));

            fprintf('Negative Single predictions: %.1f\n', ...
                mean(negativeSingle(i, :, t)));

        end

        fprintf('\nTraining time Multi: %.6f sec\n', ...
            mean(timeMulti(i, :)));

        fprintf('Training time Single (both): %.6f sec\n', ...
            mean(timeSingle(i, :)));

    end

    %% 8. PLOT 1: RMSE LEARNING CURVE

    figureHandle = figure('visible', 'off');

    hold on;

    % Multi-Output Kxx
    errorbar(trainingSizes, ...
        squeeze(meanRMSEMulti(:, 1, 1)), ...
        squeeze(stdRMSEMulti(:, 1, 1)), ...
        '-o', 'LineWidth', 1.5);

    % Multi-Output Kyy
    errorbar(trainingSizes, ...
        squeeze(meanRMSEMulti(:, 1, 2)), ...
        squeeze(stdRMSEMulti(:, 1, 2)), ...
        '-s', 'LineWidth', 1.5);

    % Single-Output Kxx
    errorbar(trainingSizes, ...
        squeeze(meanRMSESingle(:, 1, 1)), ...
        squeeze(stdRMSESingle(:, 1, 1)), ...
        '-^', 'LineWidth', 1.5);

    % Single-Output Kyy
    errorbar(trainingSizes, ...
        squeeze(meanRMSESingle(:, 1, 2)), ...
        squeeze(stdRMSESingle(:, 1, 2)), ...
        '-d', 'LineWidth', 1.5);

    % Mean baselines
    errorbar(trainingSizes, ...
        squeeze(meanRMSEBaseline(:, 1, 1)), ...
        squeeze(stdRMSEBaseline(:, 1, 1)), ...
        '--o', 'LineWidth', 1);

    errorbar(trainingSizes, ...
        squeeze(meanRMSEBaseline(:, 1, 2)), ...
        squeeze(stdRMSEBaseline(:, 1, 2)), ...
        '--s', 'LineWidth', 1);

    xlabel('Number of training samples');
    ylabel('RMSE (Darcy)');

    title('Learning Curve - Raw Permeability Data');

    legend( ...
        'MLSSVR Kxx', ...
        'MLSSVR Kyy', ...
        'Single LS-SVR Kxx', ...
        'Single LS-SVR Kyy', ...
        'Mean baseline Kxx', ...
        'Mean baseline Kyy', ...
        'Location', 'northeast');

    grid on;
    hold off;

    rmsePlotFile = fullfile( ...
        experimentDir, 'raw_learning_curve_rmse.png');

    print(figureHandle, rmsePlotFile, '-dpng', '-r180');

    close(figureHandle);

    %% 9. PLOT 2: R2 LEARNING CURVE

    figureHandle = figure('visible', 'off');

    hold on;

    errorbar(trainingSizes, ...
        squeeze(meanR2Multi(:, 1, 1)), ...
        squeeze(stdR2Multi(:, 1, 1)), ...
        '-o', 'LineWidth', 1.5);

    errorbar(trainingSizes, ...
        squeeze(meanR2Multi(:, 1, 2)), ...
        squeeze(stdR2Multi(:, 1, 2)), ...
        '-s', 'LineWidth', 1.5);

    errorbar(trainingSizes, ...
        squeeze(meanR2Single(:, 1, 1)), ...
        squeeze(stdR2Single(:, 1, 1)), ...
        '-^', 'LineWidth', 1.5);

    errorbar(trainingSizes, ...
        squeeze(meanR2Single(:, 1, 2)), ...
        squeeze(stdR2Single(:, 1, 2)), ...
        '-d', 'LineWidth', 1.5);

    xlabel('Number of training samples');
    ylabel('R^2');

    title('R^2 Learning Curve - Raw Permeability Data');

    legend( ...
        'MLSSVR Kxx', ...
        'MLSSVR Kyy', ...
        'Single LS-SVR Kxx', ...
        'Single LS-SVR Kyy', ...
        'Location', 'southeast');

    grid on;
    hold off;

    r2PlotFile = fullfile( ...
        experimentDir, 'raw_learning_curve_r2.png');

    print(figureHandle, r2PlotFile, '-dpng', '-r180');

    close(figureHandle);

    %% 10. SAVE RESULTS

    results = struct();

    results.method = 'Raw data learning curve';
    results.unit = 'Darcy';

    results.inputTransformation = 'none';
    results.outputTransformation = 'none';

    results.trainingSizes = trainingSizes;
    results.numberOfRepeats = numberOfRepeats;

    results.testIDs = testIDs;

    results.hyperparameters.multi.gamma = multiGamma;
    results.hyperparameters.multi.lambda = multiLambda;
    results.hyperparameters.multi.p = multiP;

    results.hyperparameters.single.gamma = singleGamma;
    results.hyperparameters.single.p = singleP;

    results.rmse.multi = rmseMulti;
    results.rmse.single = rmseSingle;
    results.rmse.baseline = rmseBaseline;

    results.mae.multi = maeMulti;
    results.mae.single = maeSingle;

    results.r2.multi = r2Multi;
    results.r2.single = r2Single;
    results.r2.baseline = r2Baseline;

    results.meanRMSE.multi = meanRMSEMulti;
    results.meanRMSE.single = meanRMSESingle;
    results.meanRMSE.baseline = meanRMSEBaseline;

    results.stdRMSE.multi = stdRMSEMulti;
    results.stdRMSE.single = stdRMSESingle;
    results.stdRMSE.baseline = stdRMSEBaseline;

    results.meanR2.multi = meanR2Multi;
    results.meanR2.single = meanR2Single;

    results.stdR2.multi = stdR2Multi;
    results.stdR2.single = stdR2Single;

    results.negativePredictions.multi = negativeMulti;
    results.negativePredictions.single = negativeSingle;

    results.trainingTime.multi = timeMulti;
    results.trainingTime.single = timeSingle;

    results.predictions.multi = predictionsMulti;
    results.predictions.single = predictionsSingle;

    results.actualY = Ytest;

    results.rmsePlotFile = rmsePlotFile;
    results.r2PlotFile = r2PlotFile;

    outputFile = fullfile( ...
        experimentDir, 'raw_learning_curve_results.mat');

    save(outputFile, 'results');

    %% 11. FINISH

    fprintf('\n========================================\n');
    fprintf(' LEARNING CURVE COMPLETED\n');
    fprintf('========================================\n');

    fprintf('Results:\n%s\n', outputFile);

    fprintf('\nRMSE graph:\n%s\n', rmsePlotFile);

    fprintf('\nR2 graph:\n%s\n', r2PlotFile);

end


function [alpha, b] = trainSingleLS(Xtrain, Ytrain, gamma, p)

    n = size(Xtrain, 1);

    K = Kerfun('rbf', Xtrain, Xtrain, p, 0);

    A = [
        0, ones(1, n);
        ones(n, 1), K + eye(n) / gamma
    ];

    rhs = [0; Ytrain(:)];

    solution = A \ rhs;

    b = solution(1);
    alpha = solution(2:end);

end


function prediction = predictSingleLS( ...
    Xnew, Xtrain, alpha, b, p)

    Ktest = Kerfun('rbf', Xnew, Xtrain, p, 0);

    prediction = Ktest * alpha + b;

end

