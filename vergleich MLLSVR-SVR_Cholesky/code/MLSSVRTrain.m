
function [alpha, b] = MLSSVRTrain(trnX, trnY, gamma, lambda, p)
%
% Multi-Output LS-SVR training using Cholesky decomposition.
% Original mathematical formulation by Xu et al. (2013).
%
% Only the numerical solution method is modified.
%

%% 1. INPUT VALIDATION

if size(trnX, 1) ~= size(trnY, 1)
    error('The number of rows in trnX and trnY must be equal.');
end

if gamma <= 0 || lambda <= 0
    error('Gamma and Lambda must be positive.');
end

[l, m] = size(trnY);

%% 2. RBF KERNEL

K = Kerfun('rbf', trnX, trnX, p, 0);

K = (K + K') / 2;

%% 3. CONSTRUCT MULTI-OUTPUT MATRIX

H = repmat(K, m, m) + eye(m * l) / gamma;

P = zeros(m * l, m);

for t = 1:m

    idx1 = l * (t - 1) + 1;
    idx2 = l * t;

    H(idx1:idx2, idx1:idx2) = ...
        H(idx1:idx2, idx1:idx2) + K * (m / lambda);

    P(idx1:idx2, t) = ones(l, 1);

end

H = (H + H') / 2;

%% 4. CHOLESKY DECOMPOSITION

% H = L * L'

[L, flag] = chol(H, 'lower');

if flag ~= 0
    error('Cholesky decomposition of H failed.');
end

%% 5. SOLVE SYSTEMS USING THE SAME FACTORIZATION

rhs = [P, trnY(:)];

temp = L \ rhs;

solution = L' \ temp;

eta = solution(:, 1:m);
nu = solution(:, m + 1);

%% 6. CALCULATE BIAS

S = P' * eta;

S = (S + S') / 2;

rhsBias = eta' * trnY(:);

[LS, flagS] = chol(S, 'lower');

if flagS ~= 0
    error('Cholesky decomposition of S failed.');
end

tempBias = LS \ rhsBias;

b = LS' \ tempBias;

%% 7. CALCULATE ALPHA

alpha = nu - eta * b;

alpha = reshape(alpha, l, m);

end

