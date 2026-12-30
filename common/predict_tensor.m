function P = predict_tensor(model, X)
    P = zeros(size(X, 1), 3);
    for first = 1:256:size(X, 1)
        rows = first:min(first + 255, size(X, 1));
        K = Kerfun('rbf', X(rows, :), model.X, model.p, 0);
        P(rows, :) = tensor_exp(K * model.W + model.b);
    end
end
