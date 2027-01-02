function K = predict_model(d,m,idx)
  K=zeros(numel(idx),3);
  for start=1:128:numel(idx)
    rows_out=start:min(start+127,numel(idx));
    i=idx(rows_out);
    X=(orbit(d.F(i,:))-m.mu)./m.sd;
    P=Kerfun('rbf',X,m.X,m.p,0)*m.W+m.b;
    q=numel(i); r=1:q;
    Z=(P(r,:)+P(q+r,:).*[1 1 -1]+P(2*q+r,[2 1 3])+P(3*q+r,[2 1 3]).*[1 1 -1])/4;
    if strcmp(d.name,'laplace')
      c=(Z(:,1)+Z(:,2))/2; v=(Z(:,1)-Z(:,2))/2;
      rho=hypot(v,Z(:,3));
      hi=min(1,max(0,c+rho)); lo=min(1,max(0,c-rho));
      t=(hi+lo)/2; s=(hi-lo)./(2*max(realmin,rho));
      Z=[t+s.*v,t-s.*v,s.*Z(:,3)].*log(d.A(i)./d.H(i));
      K(rows_out,:)=tensor_exp(Z).*d.H(i);
    else
      K(rows_out,:)=tensor_exp(Z);
    end
  end
end
