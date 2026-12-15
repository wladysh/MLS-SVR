
%% EXPERIMENT 01: TRAINING RESULT INSPECTION

clear;
clc;

%% 1. Load experiment data

scriptPath = mfilename('fullpath');

experimentFolder = fileparts(scriptPath);

projectRoot = fileparts(fileparts(experimentFolder));

cd(projectRoot);

D = load(fullfile(experimentFolder, 'dataset.mat'));

R = load(fullfile(experimentFolder, ...
    'baseline_training_results.mat'));

Y = D.Y(:, 1:2);
groups = D.groups;
metadata = D.metadata;

results = R.results;

Yactual = results.actual;
Ypred = results.predictions;

%% 2. Display predictions for individual samples

testRows = find(results.testIdx);

fprintf('\n========== INDIVIDUAL PREDICTIONS ==========\n');

fprintf(['Group  Orientation   Actual Kxx   Pred Kxx', ...
    '   Actual Kyy   Pred Kyy\n']);

for i = 1:length(testRows)

    idx = testRows(i);

    fprintf('%3d    %-12s  %9.4f   %9.4f   %9.4f   %9.4f\n', ...
        groups(idx), ...
        metadata.orientation{idx}, ...
        Y(idx,1), ...
        Ypred(i,1), ...
        Y(idx,2), ...
        Ypred(i,2));

end

%% 3. Check output symmetry

fprintf('\n========== OUTPUT SYMMETRY ==========\n');

fprintf('Actual Kxx-Kyy norm: %.10f\n', ...
    norm(Yactual(:,1) - Yactual(:,2)));

fprintf('Predicted Kxx-Kyy norm: %.10f\n', ...
    norm(Ypred(:,1) - Ypred(:,2)));

fprintf('Alpha columns difference: %.10f\n', ...
    norm(results.alpha(:,1) - results.alpha(:,2)));

fprintf('Bias difference: %.10f\n', ...
    abs(results.b(1) - results.b(2)));

%% 4. Check orientation consistency per profile

fprintf('\n========== PROFILE PAIR CHECK ==========\n');

testGroups = unique(groups(testRows));

maxPredictionSymmetryError = 0;

for g = 1:length(testGroups)

    localRows = find(groups(testRows) == testGroups(g));

    h = [];
    v = [];

    for j = 1:length(localRows)

        localIdx = localRows(j);
        originalIdx = testRows(localIdx);

        if strcmp(metadata.orientation{originalIdx}, 'horizontal')
            h = localIdx;
        else
            v = localIdx;
        end

    end

    if ~isempty(h) && ~isempty(v)

        error1 = abs(Ypred(h,1) - Ypred(v,2));

        error2 = abs(Ypred(h,2) - Ypred(v,1));

        pairError = max(error1, error2);

        maxPredictionSymmetryError = max( ...
            maxPredictionSymmetryError, pairError);

        fprintf('Profile %d: prediction symmetry error = %.10f\n', ...
            testGroups(g), pairError);

    else

        fprintf('Profile %d: incomplete orientation pair!\n', ...
            testGroups(g));

    end

end

fprintf('Maximum pair symmetry error: %.10f\n', ...
    maxPredictionSymmetryError);

%% 5. Compare Cross-Validation and Test errors

testMSE = mean((Ypred(:) - Yactual(:)).^2);

fprintf('\n========== ERROR COMPARISON ==========\n');

fprintf('Cross-validation MSE: %.10f\n', results.bestCVMSE);

fprintf('Test MSE: %.10f\n', testMSE);

fprintf('CV / Test MSE ratio: %.4f\n', ...
    results.bestCVMSE / testMSE);

%% 6. Check hyperparameter boundaries

fprintf('\n========== GRID BOUNDARIES ==========\n');

fprintf('Gamma grid: %.10g to %.10g\n', ...
    min(results.gammaGrid), max(results.gammaGrid));

fprintf('Lambda grid: %.10g to %.10g\n', ...
    min(results.lambdaGrid), max(results.lambdaGrid));

fprintf('P grid: %.10g to %.10g\n', ...
    min(results.pGrid), max(results.pGrid));

fprintf('\nSelected parameters:\n');

fprintf('Gamma: %.10g\n', results.gammaBest);

fprintf('Lambda: %.10g\n', results.lambdaBest);

fprintf('P: %.10g\n', results.pBest);

fprintf('\nBoundary checks:\n');

fprintf('Gamma at upper boundary: %d\n', ...
    results.gammaBest == max(results.gammaGrid));

fprintf('Lambda at lower boundary: %d\n', ...
    results.lambdaBest == min(results.lambdaGrid));

fprintf('P at lower boundary: %d\n', ...
    results.pBest == min(results.pGrid));

%% 7. Show the 10 best CV combinations

fprintf('\n========== TOP 10 HYPERPARAMETER COMBINATIONS ==========\n');

sortedResults = sortrows(results.cvResults, 4);

numberToShow = min(10, size(sortedResults,1));

disp(sortedResults(1:numberToShow,:));

fprintf('\nColumns: Gamma | Lambda | P | CV MSE\n');

fprintf('\nINSPECTION COMPLETED.\n');

