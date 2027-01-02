function check_training()
  setup_paths();
  for name={'laplace','brinkman'}
    d=model_data(name{1});
    m=train_model(d,1:24);
    X=(d.F(25:48,:)-m.mu)./m.sd;
    [alpha,b]=MLSSVRTrain(m.X,d.Y(1:24,:),d.gamma,d.lambda,d.p);
    ref=MLSSVRPredict(X,d.Y(25:48,:),m.X,alpha,b,d.lambda,d.p);
    pred=Kerfun('rbf',X,m.X,d.p,0)*m.W+m.b;
    assert(max(abs(ref(:)-pred(:)))<1e-6);
    v=d.K(1:24,:);
    assert(max(max(abs(tensor_exp(tensor_log(v))-v)))<1e-9);
    for j=[1,25,d.n+1,d.test(1),rows(d.F)]
      f=feval(['features_' d.name],d,j);
      assert(max(abs(f-d.F(j,:)))<1e-8);
    end
    fprintf('%s checks passed\n',d.name);
  end
end
