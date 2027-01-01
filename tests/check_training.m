function check_training()
    % Small independent check against the original Xu toolbox.
    setup_paths();
    rng(42, 'twister');
    X = randn(48,41);
    Z = randn(48,3);
    assert(max(max(abs(tensor_log(tensor_exp(Z)) - Z))) < 1e-9);
    tr = 1:24; te = 25:48;
    p = 0.02; gamma = 2/(3e-6); lambda = 2;
    [alpha,bias] = MLSSVRTrain(X(tr,:),Z(tr,:),gamma,lambda,p);
    ref = MLSSVRPredict(X(te,:),Z(te,:),X(tr,:),alpha,bias,lambda,p);
    [W,b] = fit_laplace_binary(X(tr,:),Z(tr,:),gamma,lambda,p);
    pred = Kerfun('rbf',X(te,:),X(tr,:),p,0)*W+b;
    assert(max(abs(ref(:)-pred(:))) < 1e-6);
    % Compare the coupled Brinkman solve with Xu on a small training subset.
    root = setup_paths();
    source = fullfile(root, 'runs', 'brinkman', 'training.mat');
    assert(exist(source, 'file') == 2, 'Run python3 brinkman/prepare.py first');
    d = load(source);
    assert(isequal(size(d.X), [2796 38]) && isequal(size(d.Y), [2796 3]));
    tr = 1:24; te = 25:48;
    [alpha, bias] = MLSSVRTrain(d.X(tr,:), d.Y(tr,:), d.gamma, d.lambda, d.p);
    ref = MLSSVRPredict(d.X(te,:), d.Y(te,:), d.X(tr,:), alpha, bias, d.lambda, d.p);
    [W,b] = fit_brinkman(d.X(tr,:), d.Y(tr,:), d.gamma, d.lambda, d.p);
    pred = Kerfun('rbf', d.X(te,:), d.X(tr,:), d.p, 0) * W + b;
    assert(max(abs(ref(:)-pred(:))) < 1e-7);
    disp('Training checks passed');
end
