clear;
clc;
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

%% 2. LOAD DATA

D = load(datasetFile);
M = load(multiFile, 'results');
S = load(singleFile, 'results');

MR = M.results;
SR = S.results;

X = D.X;
Y = D.Y(:, [1 3]);

trainingIDs = D.trainingPoolIDs(:);
testIDs = D.testIDs(:);

nLayers = D.layerCount;
orientation = D.orientation;

Xtrain = X(trainingIDs, :);
Ytrain = Y(trainingIDs, :);

Xtest = X(testIDs, :);
Ytest = Y(testIDs, :);

%% 3. CHECK PREDICTIONS

if ~isequal(testIDs, MR.testIDs(:)) || ...
   ~isequal(testIDs, SR.testIDs(:))

    error('Test IDs do not match.');

end

if ~isequal(size(MR.predictedY), size(Ytest)) || ...
   ~isequal(size(SR.predictedY), size(Ytest))

    error('Prediction dimensions do not match.');

end

predMultiTest = MR.predictedY;
predSingleTest = SR.predictedY;

fprintf('\n========================================\n');
fprintf('NEGATIVE PREDICTION DIAGNOSTICS\n');
fprintf('========================================\n');

fprintf('Training samples: %d\n', numel(trainingIDs));
fprintf('Test samples: %d\n', numel(testIDs));

%% 4. RECONSTRUCT TRAINING PREDICTIONS

fprintf('\nRECONSTRUCTING TRAINING PREDICTIONS\n');

% Multi-Output training predictions.

[predMultiTrain, ~, ~] = MLSSVRPredict( ...
    Xtrain, Ytrain, Xtrain, ...
    MR.alpha, MR.b, ...
    MR.bestLambda, MR.bestP);

% Single-Output training predictions.

predSingleTrain = zeros(size(Ytrain));

for t = 1:2

    Ktrain = Kerfun( ...
        'rbf', Xtrain, Xtrain, SR.bestP(t), 0);

    predSingleTrain(:, t) = ...
        Ktrain * SR.alpha{t} + SR.b(t);

end

%% 5. COMPARE TRAINING AND TEST PREDICTIONS

outputNames = {'Kxx', 'Kyy'};

fprintf('\n========================================\n');
fprintf('TRAINING VS TEST SET\n');
fprintf('========================================\n');

for t = 1:2

    fprintf('\n%s\n', outputNames{t});

    fprintf(['Model          Set       Non-positive    ' ...
             'Minimum prediction\n']);

    fprintf('--------------------------------------------------\n');

    fprintf('Multi-Output   Train     %4d / %4d     % .6f\n', ...
        sum(predMultiTrain(:,t) <= 0), ...
        size(predMultiTrain,1), ...
        min(predMultiTrain(:,t)));

    fprintf('Multi-Output   Test      %4d / %4d     % .6f\n', ...
        sum(predMultiTest(:,t) <= 0), ...
        size(predMultiTest,1), ...
        min(predMultiTest(:,t)));

    fprintf('Single-Output  Train     %4d / %4d     % .6f\n', ...
        sum(predSingleTrain(:,t) <= 0), ...
        size(predSingleTrain,1), ...
        min(predSingleTrain(:,t)));

    fprintf('Single-Output  Test      %4d / %4d     % .6f\n', ...
        sum(predSingleTest(:,t) <= 0), ...
        size(predSingleTest,1), ...
        min(predSingleTest(:,t)));

end

%% 6. ANALYSE TRUE VALUES FOR NEGATIVE PREDICTIONS

fprintf('\n========================================\n');
fprintf('ACTUAL VALUES OF NEGATIVE PREDICTIONS\n');
fprintf('========================================\n');

for t = 1:2

    fprintf('\n%s\n', outputNames{t});

    for model = 1:2

        if model == 1
            prediction = predMultiTest(:,t);
            modelName = 'Multi-Output';
        else
            prediction = predSingleTest(:,t);
            modelName = 'Single-Output';
        end

        mask = prediction <= 0;

        actualNegativeCases = Ytest(mask,t);

        fprintf('\n%s\n', modelName);
        fprintf('Negative cases: %d\n', sum(mask));

        if any(mask)

            fprintf('Actual minimum: %.6f D\n', ...
                min(actualNegativeCases));

            fprintf('Actual median: %.6f D\n', ...
                median(actualNegativeCases));

            fprintf('Actual mean: %.6f D\n', ...
                mean(actualNegativeCases));

            fprintf('Actual maximum: %.6f D\n', ...
                max(actualNegativeCases));

            fprintf('Most negative prediction: %.6f D\n', ...
                min(prediction));

        end

    end

    fprintf('\nActual target distribution:\n');

    fprintf('Minimum: %.6f D\n', min(Ytest(:,t)));
    fprintf('25%% quantile: %.6f D\n', ...
        quantile(Ytest(:,t), 0.25));

    fprintf('Median: %.6f D\n', median(Ytest(:,t)));

    fprintf('75%% quantile: %.6f D\n', ...
        quantile(Ytest(:,t), 0.75));

end

%% 7. NEGATIVE PREDICTIONS BY LAYER COUNT AND ORIENTATION

fprintf('\n========================================\n');
fprintf('NEGATIVE PREDICTIONS BY MATERIAL TYPE\n');
fprintf('========================================\n');

fprintf(['Layers   Orientation   Samples   ' ...
         'Multi Kxx   Multi Kyy   Single Kxx   Single Kyy\n']);

fprintf(['------------------------------------------------------' ...
         '----------------\n']);

layerValues = [2 3 4];

for li = 1:numel(layerValues)

    for oi = 1:2

        if oi == 1
            orientationCode = 1;
            orientationName = 'Horizontal';
        else
            orientationCode = 2;
            orientationName = 'Vertical';
        end

        mask = ...
            nLayers(testIDs) == layerValues(li) & ...
            orientation(testIDs) == orientationCode;

        count = sum(mask);

        fprintf('%-8d %-14s %-9d ', ...
            layerValues(li), orientationName, count);

        fprintf('%-11d %-11d %-12d %-11d\n', ...
            sum(predMultiTest(mask,1) <= 0), ...
            sum(predMultiTest(mask,2) <= 0), ...
            sum(predSingleTest(mask,1) <= 0), ...
            sum(predSingleTest(mask,2) <= 0));

    end
end

%% 8. PRINT THE 10 MOST NEGATIVE PREDICTIONS

fprintf('\n========================================\n');
fprintf('10 MOST NEGATIVE TEST PREDICTIONS\n');
fprintf('========================================\n');

for t = 1:2

    for model = 1:2

        if model == 1

            prediction = predMultiTest(:,t);
            modelName = 'Multi-Output';

        else

            prediction = predSingleTest(:,t);
            modelName = 'Single-Output';

        end

        [sortedPredictions, order] = sort(prediction);

        negativePositions = order( ...
            sortedPredictions <= 0);

        nShow = min(10, numel(negativePositions));

        fprintf('\n%s - %s\n', modelName, outputNames{t});

        fprintf(['TestID   Layers   Orientation   ' ...
                 'Actual       Predicted      Error\n']);

        fprintf('--------------------------------------------------\n');

        for j = 1:nShow

            pos = negativePositions(j);
            originalID = testIDs(pos);

            if orientation(originalID) == 1
                orientationName = 'H';
            else
                orientationName = 'V';
            end

            actual = Ytest(pos,t);
            predicted = prediction(pos);
            errorValue = predicted - actual;

            fprintf('%-8d %-8d %-14s %.6f   % .6f   % .6f\n', ...
                originalID, ...
                nLayers(originalID), ...
                orientationName, ...
                actual, ...
                predicted, ...
                errorValue);

        end

    end
end

%% 9. SAVE DIAGNOSTIC RESULTS

diagnostics = struct();

diagnostics.testIDs = testIDs;

diagnostics.predMultiTrain = predMultiTrain;
diagnostics.predSingleTrain = predSingleTrain;

diagnostics.predMultiTest = predMultiTest;
diagnostics.predSingleTest = predSingleTest;

diagnostics.Ytest = Ytest;

diagnostics.layerCountTest = nLayers(testIDs);
diagnostics.orientationTest = orientation(testIDs);

diagnostics.multiNegative = predMultiTest <= 0;
diagnostics.singleNegative = predSingleTest <= 0;

diagnosticFile = fullfile(experimentDir, ...
    'negative_prediction_diagnostics.mat');

save(diagnosticFile, 'diagnostics', '-v7');

fprintf('\n========================================\n');
fprintf('DIAGNOSTICS COMPLETED\n');
fprintf('========================================\n');

fprintf('Saved: %s\n', diagnosticFile);
