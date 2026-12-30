function [P, curve] = evaluate_curve(out, models, X, Y)
    % Fixed holdout, one row per training size.
    curve = zeros(numel(models), 6);
    for i = 1:numel(models)
        P = predict_tensor(models{i}, X);
        e = relative_error(P, Y);
        curve(i, :) = [size(models{i}.X, 1) sqrt(mean((P - Y).^2, 1)) median(e) mean(e)];
    end
    fid = fopen(fullfile(out, 'learning_curve.csv'), 'w');
    assert(fid >= 0);
    fprintf(fid, 'grids,rmse_xx,rmse_yy,rmse_xy,median_pct,mean_pct\n');
    fclose(fid);
    dlmwrite(fullfile(out, 'learning_curve.csv'), curve, '-append', 'precision', '%.12g', 'delimiter', ',');
    save(fullfile(out, 'evaluation.mat'), 'P', 'Y', 'curve', '-v7');
    fprintf('%d grids, %d test rows, median %.5g%%, mean %.5g%%\n', curve(end, 1), size(Y, 1), curve(end, 5:6));
end
