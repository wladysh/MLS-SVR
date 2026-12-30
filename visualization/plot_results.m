function plot_results(out)
    % Plot a saved run without fitting the model again.
    r = load(fullfile(out, 'evaluation.mat'));
    figure('Name', 'Tensor regression');
    subplot(2, 1, 1);
    plot(r.curve(:, 1), r.curve(:, 2:4), '-o');
    grid on;
    ylabel('RMSE');
    xlabel('Training grids');
    legend('Kxx', 'Kyy', 'Kxy');
    subplot(2, 1, 2);
    plot(r.curve(:, 1), r.curve(:, 5:6), '-o');
    grid on;
    ylabel('Relative Frobenius error (%)');
    xlabel('Training grids');
    legend('Median', 'Mean');
    print(fullfile(out, 'learning_curve.png'), '-dpng', '-r140');
    figure('Name', 'Test tensors', 'position', [50 50 1050 340]);
    names = {'Kxx', 'Kyy', 'Kxy'};
    for j = 1:3
        subplot(1, 3, j);
        lim = [min([r.Y(:, j); r.P(:, j)]) max([r.Y(:, j); r.P(:, j)])];
        plot(lim, lim, 'k--', r.Y(:, j), r.P(:, j), 'b.');
        axis equal;
        grid on;
        title(names{j});
        xlabel('Reference');
        ylabel('Predicted');
    end
    print(fullfile(out, 'parity.png'), '-dpng', '-r140');
end
