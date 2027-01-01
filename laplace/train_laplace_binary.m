function out = train_laplace_binary()
  root = setup_paths();
  out = fullfile(root, 'runs', 'laplace_binary');
  d = load(fullfile(out, 'training.mat'));
  assert(isequal(size(d.X),[4900 41]) && isequal(size(d.Y),[4900 3]));
  gamma = 2/(3*d.r);
  lambda = 2;
  tr = 1:24; te = 25:48;
  [alpha,bias] = MLSSVRTrain(d.X(tr,:),d.Y(tr,:),gamma,lambda,d.p);
  ref = MLSSVRPredict(d.X(te,:),d.Y(te,:),d.X(tr,:),alpha,bias,lambda,d.p);
  [w,c] = fit_laplace_binary(d.X(tr,:),d.Y(tr,:),gamma,lambda,d.p);
  pred = Kerfun('rbf',d.X(te,:),d.X(tr,:),d.p,0)*w+c;
  assert(max(abs(ref(:)-pred(:))) < 1e-6);
  [W,b] = fit_laplace_binary(d.X,d.Y,gamma,lambda,d.p);
  values = [d.mu(:); d.sd(:); b(:); reshape(d.X',[],1); reshape(W',[],1)];
  assert(all(isfinite(values)) && all(d.sd > 0));
  fid = fopen(fullfile(out,'laplace.txt'),'wb');
  assert(fid >= 0);
  fprintf(fid,'LB2 4900 41 %.17g\n',d.p);
  fprintf(fid,'%.17g\n',values);
  assert(fclose(fid)==0);
  export_packed(fullfile(out,'laplace.bin'),'L2B1',4900,41,d.p,values);
  disp('LB2 training complete');
end
