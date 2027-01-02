function d = model_data(name)
  root = setup_paths();
  assert(any(strcmp(name, {'laplace','brinkman'})));
  d = load(fullfile(root,name,'data','layers.mat'));
  d.name = name;
  d.out = fullfile(root,'runs',name);
  d.lambda = 2;
  if strcmp(name,'laplace')
    d.tag = 'L2B1'; d.n = 4900; d.p = 0.020085909319900168;
    d.gamma = 2/(3e-6);
    d.groups = {'validation','test','stress','fresh','fresh_stress'};
    d.count = [700 1400 350 700 210];
    d.test = 7351:8050;
    d.sizes = [350 700 1400 2450 3500 4900];
    d.Y = tensor_log(d.K(1:d.n,:)./d.H(1:d.n))./log(d.A(1:d.n)./d.H(1:d.n));
    assert(columns(d.F)==41);
  else
    d.tag = 'B3B1'; d.n = 2796; d.p = 0.005;
    d.gamma = 2/(3e-5);
    d.groups = {'validation','test','FEM','slope','multi','crop','extreme','sweep'};
    d.count = [100 180 24 15 3 7 4 180];
    d.test = 2897:3076;
    d.sizes = [100 300 600 1200 1800 2796];
    d.Y = tensor_log(d.K(1:d.n,:));
    assert(columns(d.F)==38);
  end
  assert(rows(d.F)==d.n+sum(d.count) && rows(d.K)==rows(d.F));
end
