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

    %% 2. CHECK REQUIRED FUNCTIONS
    if exist('MLSSVRTrain', 'file') ~= 2 || ...
       exist('MLSSVRPredict', 'file') ~= 2 || ...
       exist('Kerfun', 'file') ~= 2
        error(['Original MLSSVR functions were not found. ', ...
               'Check repoRoot and the project folder.']);
    end

    %% 3. LOAD DATA
    datasetFile = fullfile(experimentDir, 'dataset_raw.mat');
    if exist(datasetFile, 'file') ~= 2
        error('dataset_raw.mat was not found in %s', experimentDir);
    end

    D = load(datasetFile);
    X = D.X;
    Y = D.Y(:, 1:2);
    testIDs = D.testIDs(:);
    trainingOrder = D.trainingOrder;
    trainingSizes = D.trainingSizes(:)';
    numberOfRepeats = D.numberOfRepeats;

    Xtest = X(testIDs, :);
    Ytest = Y(testIDs, :);

    if size(trainingOrder, 2) < numberOfRepeats
        error('trainingOrder has fewer columns than numberOfRepeats.');
    end
    if max(trainingSizes) > size(trainingOrder, 1)
        error('Largest training size exceeds trainingOrder length.');
    end

    nSizes = length(trainingSizes);
    nTest = length(testIDs);

    fprintf('\nDataset loaded.\n');
    fprintf('X: %d x %d\n', size(X, 1), size(X, 2));
    fprintf('Y: %d x %d (Kxx, Kyy)\n', size(Y, 1), size(Y, 2));
    fprintf('Training sizes: ');
    fprintf('%d ', trainingSizes);
    fprintf('\nTest samples: %d\n', nTest);
    fprintf('Repeats: %d\n', numberOfRepeats);

    %% 4. FIXED HYPERPARAMETERS FROM PREVIOUS CV SEARCH
    multiGamma = 1;
    multiLambda = 0.0625;
    multiP = 3.0813606778e-7;

    singleGamma = [32, 32];
    singleP = [3.0813606778e-7, 3.0813606778e-7];

    fprintf('\nFixed hyperparameters:\n');
    fprintf('Multi: gamma=%.8g, lambda=%.8g, p=%.10e\n', ...
        multiGamma, multiLambda, multiP);
    fprintf('Single Kxx: gamma=%.8g, p=%.10e\n', ...
        singleGamma(1), singleP(1));
    fprintf('Single Kyy: gamma=%.8g, p=%.10e\n', ...
        singleGamma(2), singleP(2));

    %% 5. PREALLOCATE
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

    trainTimeMulti = zeros(nSizes, numberOfRepeats);
    trainTimeSingle = zeros(nSizes, numberOfRepeats);
    predictTimeMulti = zeros(nSizes, numberOfRepeats);
    predictTimeSingle = zeros(nSizes, numberOfRepeats);

    predictionsMulti = zeros(nTest, 2, nSizes, numberOfRepeats);
    predictionsSingle = zeros(nTest, 2, nSizes, numberOfRepeats);

    %% 6. LEARNING CURVE
    fprintf('\n========================================\n');
    fprintf(' STARTING LEARNING CURVE\n');
    fprintf('========================================\n');

    for i = 1:nSizes
        n = trainingSizes(i);
        fprintf('\n----------------------------------------\n');
        fprintf('Training size: %d\n', n);
        fprintf('----------------------------------------\n');

        for repeat = 1:numberOfRepeats
            trainIDs = trainingOrder(1:n, repeat);
            trainIDs = trainIDs(:);
            Xtrain = X(trainIDs, :);
            Ytrain = Y(trainIDs, :);

            fprintf('\nRepeat %d/%d\n', repeat, numberOfRepeats);

            %% A. MULTI-OUTPUT MLSSVR: FIT TIME
            tic;
            [alphaMulti, bMulti] = MLSSVRTrain( ...
                Xtrain, Ytrain, multiGamma, multiLambda, multiP);
            trainTimeMulti(i, repeat) = toc;

            %% A2. MULTI-OUTPUT MLSSVR: PREDICTION TIME
            tic;
            [predMulti, ~, ~] = MLSSVRPredict( ...
                Xtest, Ytest, Xtrain, alphaMulti, bMulti, ...
                multiLambda, multiP);
            predictTimeMulti(i, repeat) = toc;

            %% B. TWO SINGLE-OUTPUT MODELS: FIT TIME
            tic;
            alphaSingle = cell(1, 2);
            bSingle = zeros(1, 2);
            for t = 1:2
                [alphaSingle{t}, bSingle(t)] = trainSingleLS( ...
                    Xtrain, Ytrain(:, t), singleGamma(t), singleP(t));
            end
            trainTimeSingle(i, repeat) = toc;

            %% B2. SINGLE-OUTPUT MODELS: PREDICTION TIME
            tic;
            predSingle = zeros(nTest, 2);
            for t = 1:2
                predSingle(:, t) = predictSingleLS( ...
                    Xtest, Xtrain, alphaSingle{t}, bSingle(t), singleP(t));
            end
            predictTimeSingle(i, repeat) = toc;

            %% C. METRICS
            for t = 1:2
                actual = Ytest(:, t);
                eMulti = predMulti(:, t) - actual;
                eSingle = predSingle(:, t) - actual;
                sst = sum((actual - mean(actual)).^2);

                rmseMulti(i, repeat, t) = sqrt(mean(eMulti.^2));
                maeMulti(i, repeat, t) = mean(abs(eMulti));
                r2Multi(i, repeat, t) = 1 - sum(eMulti.^2) / sst;
                negativeMulti(i, repeat, t) = sum(predMulti(:, t) < 0);

                rmseSingle(i, repeat, t) = sqrt(mean(eSingle.^2));
                maeSingle(i, repeat, t) = mean(abs(eSingle));
                r2Single(i, repeat, t) = 1 - sum(eSingle.^2) / sst;
                negativeSingle(i, repeat, t) = sum(predSingle(:, t) < 0);

                meanPrediction = mean(Ytrain(:, t));
                eBaseline = meanPrediction - actual;
                rmseBaseline(i, repeat, t) = sqrt(mean(eBaseline.^2));
                r2Baseline(i, repeat, t) = 1 - sum(eBaseline.^2) / sst;
            end

            predictionsMulti(:, :, i, repeat) = predMulti;
            predictionsSingle(:, :, i, repeat) = predSingle;

            fprintf('MLSSVR RMSE: Kxx %.5f | Kyy %.5f D\n', ...
                rmseMulti(i, repeat, 1), rmseMulti(i, repeat, 2));
            fprintf('Single RMSE: Kxx %.5f | Kyy %.5f D\n', ...
                rmseSingle(i, repeat, 1), rmseSingle(i, repeat, 2));
            fprintf('Fit time: Multi %.4fs | Single %.4fs\n', ...
                trainTimeMulti(i, repeat), trainTimeSingle(i, repeat));
        end
    end

    %% 7. AGGREGATE MEAN AND STANDARD DEVIATION
    meanRMSEMulti = mean(rmseMulti, 2);
    stdRMSEMulti = std(rmseMulti, 0, 2);
    meanRMSESingle = mean(rmseSingle, 2);
    stdRMSESingle = std(rmseSingle, 0, 2);
    meanRMSEBaseline = mean(rmseBaseline, 2);
    stdRMSEBaseline = std(rmseBaseline, 0, 2);

    meanMAEMulti = mean(maeMulti, 2);
    meanMAESingle = mean(maeSingle, 2);
    meanR2Multi = mean(r2Multi, 2);
    stdR2Multi = std(r2Multi, 0, 2);
    meanR2Single = mean(r2Single, 2);
    stdR2Single = std(r2Single, 0, 2);
    meanR2Baseline = mean(r2Baseline, 2);

    meanTrainTimeMulti = mean(trainTimeMulti, 2);
    stdTrainTimeMulti = std(trainTimeMulti, 0, 2);
    meanTrainTimeSingle = mean(trainTimeSingle, 2);
    stdTrainTimeSingle = std(trainTimeSingle, 0, 2);

    %% 8. PRINT SUMMARY
    fprintf('\n========================================\n');
    fprintf(' FINAL LEARNING CURVE RESULTS\n');
    fprintf('========================================\n');

    for i = 1:nSizes
        fprintf('\nN = %d\n', trainingSizes(i));
        for t = 1:2
            if t == 1
                name = 'Kxx';
            else
                name = 'Kyy';
            end
            fprintf('\n%s\n', name);
            fprintf('Multi RMSE:    %.6f +/- %.6f D\n', ...
                meanRMSEMulti(i, 1, t), stdRMSEMulti(i, 1, t));
            fprintf('Single RMSE:   %.6f +/- %.6f D\n', ...
                meanRMSESingle(i, 1, t), stdRMSESingle(i, 1, t));
            fprintf('Baseline RMSE: %.6f +/- %.6f D\n', ...
                meanRMSEBaseline(i, 1, t), stdRMSEBaseline(i, 1, t));
            fprintf('Multi R2:      %.6f +/- %.6f\n', ...
                meanR2Multi(i, 1, t), stdR2Multi(i, 1, t));
            fprintf('Single R2:     %.6f +/- %.6f\n', ...
                meanR2Single(i, 1, t), stdR2Single(i, 1, t));
            fprintf('Baseline R2:   %.6f\n', meanR2Baseline(i, 1, t));
            fprintf('Negative predictions Multi/Single: %.1f / %.1f\n', ...
                mean(negativeMulti(i, :, t)), ...
                mean(negativeSingle(i, :, t)));
        end
        fprintf('\nFit time Multi:  %.6f +/- %.6f sec\n', ...
            meanTrainTimeMulti(i), stdTrainTimeMulti(i));
        fprintf('Fit time Single: %.6f +/- %.6f sec\n', ...
            meanTrainTimeSingle(i), stdTrainTimeSingle(i));
    end

    %% 9. PLOT RMSE LEARNING CURVE
    % Use plot() plus manually drawn error bars for compatibility with
    % GNU Octave versions that do not accept MATLAB-style LineWidth
    % name/value arguments in errorbar().

    x = trainingSizes(:);

    rmseY = cell(1, 6);
    rmseE = cell(1, 6);
    rmseY{1} = squeeze(meanRMSEMulti(:, 1, 1));
    rmseE{1} = squeeze(stdRMSEMulti(:, 1, 1));
    rmseY{2} = squeeze(meanRMSEMulti(:, 1, 2));
    rmseE{2} = squeeze(stdRMSEMulti(:, 1, 2));
    rmseY{3} = squeeze(meanRMSESingle(:, 1, 1));
    rmseE{3} = squeeze(stdRMSESingle(:, 1, 1));
    rmseY{4} = squeeze(meanRMSESingle(:, 1, 2));
    rmseE{4} = squeeze(stdRMSESingle(:, 1, 2));
    rmseY{5} = squeeze(meanRMSEBaseline(:, 1, 1));
    rmseE{5} = squeeze(stdRMSEBaseline(:, 1, 1));
    rmseY{6} = squeeze(meanRMSEBaseline(:, 1, 2));
    rmseE{6} = squeeze(stdRMSEBaseline(:, 1, 2));

    rmseFormats = {'-o', '-s', '-^', '-d', '--o', '--s'};
    rmseWidths = [1.5, 1.5, 1.5, 1.5, 1.0, 1.0];
    rmseLabels = {'MLSSVR Kxx', 'MLSSVR Kyy', ...
                  'Single LS-SVR Kxx', 'Single LS-SVR Kyy', ...
                  'Mean baseline Kxx', 'Mean baseline Kyy'};

    figureHandle = figure('visible', 'off');
    hold on;
    rmseHandles = zeros(1, 6);

    for j = 1:6
        rmseHandles(j) = plot(x, rmseY{j}(:), rmseFormats{j});
        set(rmseHandles(j), 'LineWidth', rmseWidths(j));
    end

    legend(rmseHandles, rmseLabels, 'Location', 'northeast');

    for j = 1:6
        drawVerticalErrorBars(x, rmseY{j}(:), rmseE{j}(:), ...
                              get(rmseHandles(j), 'Color'));
    end

    xlabel('Number of training samples');
    ylabel('RMSE (Darcy)');
    title('Learning Curve - Raw Permeability Data');
    grid on;
    hold off;

    rmsePlotFile = fullfile(experimentDir, 'raw_learning_curve_rmse.png');
    print(figureHandle, rmsePlotFile, '-dpng', '-r180');
    close(figureHandle);

    %% 10. PLOT R2 LEARNING CURVE

    r2Y = cell(1, 4);
    r2E = cell(1, 4);
    r2Y{1} = squeeze(meanR2Multi(:, 1, 1));
    r2E{1} = squeeze(stdR2Multi(:, 1, 1));
    r2Y{2} = squeeze(meanR2Multi(:, 1, 2));
    r2E{2} = squeeze(stdR2Multi(:, 1, 2));
    r2Y{3} = squeeze(meanR2Single(:, 1, 1));
    r2E{3} = squeeze(stdR2Single(:, 1, 1));
    r2Y{4} = squeeze(meanR2Single(:, 1, 2));
    r2E{4} = squeeze(stdR2Single(:, 1, 2));

    r2Formats = {'-o', '-s', '-^', '-d'};
    r2Labels = {'MLSSVR Kxx', 'MLSSVR Kyy', ...
                'Single LS-SVR Kxx', 'Single LS-SVR Kyy'};

    figureHandle = figure('visible', 'off');
    hold on;
    r2Handles = zeros(1, 4);

    for j = 1:4
        r2Handles(j) = plot(x, r2Y{j}(:), r2Formats{j});
        set(r2Handles(j), 'LineWidth', 1.5);
    end

    legend(r2Handles, r2Labels, 'Location', 'southeast');

    for j = 1:4
        drawVerticalErrorBars(x, r2Y{j}(:), r2E{j}(:), ...
                              get(r2Handles(j), 'Color'));
    end

    xlabel('Number of training samples');
    ylabel('R^2');
    title('R^2 Learning Curve - Raw Permeability Data');
    grid on;
    hold off;

    r2PlotFile = fullfile(experimentDir, 'raw_learning_curve_r2.png');
    print(figureHandle, r2PlotFile, '-dpng', '-r180');
    close(figureHandle);

    %% 11. SAVE RESULTS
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
    results.meanMAE.multi = meanMAEMulti;
    results.meanMAE.single = meanMAESingle;
    results.meanR2.multi = meanR2Multi;
    results.meanR2.single = meanR2Single;
    results.meanR2.baseline = meanR2Baseline;
    results.stdR2.multi = stdR2Multi;
    results.stdR2.single = stdR2Single;

    results.negativePredictions.multi = negativeMulti;
    results.negativePredictions.single = negativeSingle;
    results.trainingTime.multi = trainTimeMulti;
    results.trainingTime.single = trainTimeSingle;
    results.predictionTime.multi = predictTimeMulti;
    results.predictionTime.single = predictTimeSingle;
    results.meanTrainingTime.multi = meanTrainTimeMulti;
    results.meanTrainingTime.single = meanTrainTimeSingle;
    results.predictions.multi = predictionsMulti;
    results.predictions.single = predictionsSingle;
    results.actualY = Ytest;
    results.rmsePlotFile = rmsePlotFile;
    results.r2PlotFile = r2PlotFile;

    outputFile = fullfile(experimentDir, 'raw_learning_curve_results.mat');
    save(outputFile, 'results');

    fprintf('\n========================================\n');
    fprintf(' LEARNING CURVE COMPLETED\n');
    fprintf('========================================\n');
    fprintf('Results: %s\n', outputFile);
    fprintf('RMSE graph: %s\n', rmsePlotFile);
    fprintf('R2 graph: %s\n', r2PlotFile);
    fprintf(['\nNote: at N=1600, all repeats contain the same ', ...
             'training pool, so the repeat standard deviation ', ...
             'is expected to be zero.\n']);

end


function [alpha, b] = trainSingleLS(Xtrain, Ytrain, gamma, p)

    n = size(Xtrain, 1);
    K = Kerfun('rbf', Xtrain, Xtrain, p, 0);

    A = [0, ones(1, n); ...
         ones(n, 1), K + eye(n) / gamma];

    rhs = [0; Ytrain(:)];
    solution = A \ rhs;

    if any(~isfinite(solution))
        error('Single-output LS-SVR returned non-finite parameters.');
    end

    b = solution(1);
    alpha = solution(2:end);

end


function prediction = predictSingleLS(Xnew, Xtrain, alpha, b, p)

    Ktest = Kerfun('rbf', Xnew, Xtrain, p, 0);
    prediction = Ktest * alpha + b;

end


function drawVerticalErrorBars(x, y, e, lineColor)

    % Draw standard-deviation bars without errorbar() for broad Octave
    % compatibility. The main series and legend are created beforehand.
    for i = 1:length(x)
        if isfinite(x(i)) && isfinite(y(i)) && isfinite(e(i))
            plot([x(i), x(i)], [y(i)-e(i), y(i)+e(i)], '-', ...
                 'Color', lineColor, 'LineWidth', 0.8);
        end
    end

end
