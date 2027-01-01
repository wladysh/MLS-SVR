function [W,bias,K] = fit_laplace_binary(X,Y,gamma,lambda,p)
  n=rows(X); m=columns(Y);
  D=sum(X.^2,2);
  K=exp(-p*max(0,D+D'-2*(X*X')));
  Yc=mean(Y,2);
  [w0,b0]=component(K,Yc,1/(gamma*(m+m/lambda)));
  [w1,b1]=component(K,Y-Yc,1/(gamma*(m/lambda)));
  W=w1+w0; bias=b1+b0;
end
function [W,b]=component(K,T,penalty)
  n=rows(K);
  H=(K+penalty*eye(n))\[T,ones(n,1)];
  b=sum(H(:,1:end-1),1)/sum(H(:,end));
  W=H(:,1:end-1)-H(:,end)*b;
end
