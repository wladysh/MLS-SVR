function Z = tensor_log(Y)
    % Symmetric tensors are stored in the order xx, yy, xy.
    Z = zeros(size(Y));
    for i = 1:size(Y, 1)
        [V, D] = eig([Y(i, 1) Y(i, 3); Y(i, 3) Y(i, 2)]);
        assert(all(diag(D) > 0), 'Tensor must be positive definite');
        H = V * diag(log(diag(D))) * V';
        Z(i, :) = [H(1, 1) H(2, 2) H(1, 2)];
    end
end
