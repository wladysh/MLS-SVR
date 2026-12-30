function model = fit_brinkman(X, Z, hp)
    % Fold the three-output coupling of Xu et al. into the stored weights.
    p = hp(1);
    lambda = hp(2);
    gamma = hp(3);
    [alpha, b] = MLSSVRTrain(X, Z, gamma, lambda, p);
    W = alpha * (ones(3) + 3 / lambda * eye(3));
    model = struct('X', X, 'W', W, 'b', b(:)', 'p', p);
end
