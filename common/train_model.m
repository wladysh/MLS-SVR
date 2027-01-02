function m = train_model(d,idx)
  A=orbit(d.F(idx,:));
  m.mu=mean(A,1);
  if strcmp(d.name,'laplace')
    m.sd=[1 0.12 ones(1,36) 4 4 4];
  else
    m.sd=std(A,1,1);
  end
  assert(all(m.sd>0));
  m.X=(d.F(idx,:)-m.mu)./m.sd;
  m.p=d.p;
  [m.W,m.b]=fit_model(m.X,d.Y(idx,:),d.gamma,d.lambda,m.p);
end
