function plot_raw_learning_curve()

    clc;

    fprintf('\n========================================\n');
    fprintf(' PLOT RAW DATA LEARNING CURVES\n');
    fprintf(' Loading existing results (no retraining)\n');
    fprintf('========================================\n');

    %% 1. Locate and load saved results
    scriptPath = mfilename('fullpath');
    experimentDir = fileparts(scriptPath);
    resultsFile = fullfile(experimentDir, 'raw_learning_curve_results.mat');

    if exist(resultsFile, 'file') ~= 2
        error('raw_learning_curve_results.mat was not found in %s', experimentDir);
    end

    S = load(resultsFile);
    if ~isfield(S, 'results')
        error('The MAT file does not contain the results structure.');
    end
    R = S.results;

    x = R.trainingSizes(:);

    %% 2. Extract RMSE means and standard deviations
    rmseY = cell(1, 4);
    rmseE = cell(1, 4);

    rmseY{1} = squeeze(R.meanRMSE.multi(:, 1, 1));
    rmseE{1} = squeeze(R.stdRMSE.multi(:, 1, 1));
    rmseY{2} = squeeze(R.meanRMSE.single(:, 1, 1));
    rmseE{2} = squeeze(R.stdRMSE.single(:, 1, 1));
    rmseY{3} = squeeze(R.meanRMSE.multi(:, 1, 2));
    rmseE{3} = squeeze(R.stdRMSE.multi(:, 1, 2));
    rmseY{4} = squeeze(R.meanRMSE.single(:, 1, 2));
    rmseE{4} = squeeze(R.stdRMSE.single(:, 1, 2));

    rmseFormats = {'-o', '-s', '-^', '-d'};
    rmseWidths = [1.7, 1.7, 1.7, 1.7];
    rmseLabels = {'MLSSVR Kxx', 'Single LS-SVR Kxx', ...
                  'MLSSVR Kyy', 'Single LS-SVR Kyy'};

    %% 3. RMSE plot
    fig = figure('visible', 'off');
    hold on;
    grid on;

    h = zeros(1, 4);
    for j = 1:4
        y = rmseY{j}(:);
        h(j) = plot(x, y, rmseFormats{j});
        set(h(j), 'LineWidth', rmseWidths(j), 'MarkerSize', 6);
    end

    % Draw standard-deviation bars BEFORE creating the legend.
    % This avoids Octave's legend auto-update callback dimension error.
    capWidth = 0.012 * (max(x) - min(x));
    for j = 1:4
        drawErrorBars(x, rmseY{j}(:), rmseE{j}(:), ...
                      get(h(j), 'Color'), capWidth);
    end

    legend(h, rmseLabels, 'Location', 'northeast');
    xlabel('Number of training samples');
    ylabel('RMSE (Darcy)');
    title('Learning Curve - Raw Permeability Data');
    set(gca, 'FontSize', 10);

    rmseFile = fullfile(experimentDir, 'raw_learning_curve_rmse.png');
    print(fig, rmseFile, '-dpng', '-r180');
    close(fig);

    %% 4. Extract R2 means and standard deviations
    r2Y = cell(1, 4);
    r2E = cell(1, 4);

    r2Y{1} = squeeze(R.meanR2.multi(:, 1, 1));
    r2E{1} = squeeze(R.stdR2.multi(:, 1, 1));
    r2Y{2} = squeeze(R.meanR2.single(:, 1, 1));
    r2E{2} = squeeze(R.stdR2.single(:, 1, 1));
    r2Y{3} = squeeze(R.meanR2.multi(:, 1, 2));
    r2E{3} = squeeze(R.stdR2.multi(:, 1, 2));
    r2Y{4} = squeeze(R.meanR2.single(:, 1, 2));
    r2E{4} = squeeze(R.stdR2.single(:, 1, 2));

    r2Formats = {'-o', '-s', '-^', '-d'};
    r2Labels = {'MLSSVR Kxx', 'Single LS-SVR Kxx', ...
                'MLSSVR Kyy', 'Single LS-SVR Kyy'};

    %% 5. R2 plot
    fig = figure('visible', 'off');
    hold on;
    grid on;

    h = zeros(1, 4);
    for j = 1:4
        y = r2Y{j}(:);
        h(j) = plot(x, y, r2Formats{j});
        set(h(j), 'LineWidth', 1.7, 'MarkerSize', 6);
    end

    % Draw standard-deviation bars BEFORE creating the legend.
    capWidth = 0.012 * (max(x) - min(x));
    for j = 1:4
        drawErrorBars(x, r2Y{j}(:), r2E{j}(:), ...
                      get(h(j), 'Color'), capWidth);
    end

    legend(h, r2Labels, 'Location', 'southeast');
    xlabel('Number of training samples');
    ylabel('R^2');
    title('R^2 Learning Curve - Raw Permeability Data');
    set(gca, 'FontSize', 10);

    r2File = fullfile(experimentDir, 'raw_learning_curve_r2.png');
    print(fig, r2File, '-dpng', '-r180');
    close(fig);

    fprintf('\n========================================\n');
    fprintf(' PLOTS CREATED SUCCESSFULLY\n');
    fprintf('========================================\n');
    fprintf('RMSE graph: %s\n', rmseFile);
    fprintf('R2 graph:   %s\n', r2File);
    fprintf('\nNo model training was performed.\n');

end


function drawErrorBars(x, y, e, lineColor, capWidth)

    for i = 1:length(x)
        if isfinite(x(i)) && isfinite(y(i)) && isfinite(e(i))
            xLine = [x(i), x(i)];
            yLine = [y(i)-e(i), y(i)+e(i)];
            plot(xLine, yLine, '-', 'Color', lineColor, 'LineWidth', 0.9);

            plot([x(i)-capWidth, x(i)+capWidth], ...
                 [y(i)-e(i), y(i)-e(i)], '-', ...
                 'Color', lineColor, 'LineWidth', 0.9);

            plot([x(i)-capWidth, x(i)+capWidth], ...
                 [y(i)+e(i), y(i)+e(i)], '-', ...
                 'Color', lineColor, 'LineWidth', 0.9);
        end
    end

end
