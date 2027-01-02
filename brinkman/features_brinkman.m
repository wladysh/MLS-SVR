function features=features_brinkman(d,j)
  % Compact input: a true bit marks fluid. Index = 32*x+y.
  b=reshape(double(d.fields(j,:)),32,32)';
  f=mean(b(:)); assert(f>0 && f<1);
  [x,y]=ndgrid([0:15 -16:-1]);
  D=x.^2+y.^2; D(1,1)=1;
  q=-x.*y./D; q(17,:)=0; q(:,17)=0;
  F=fft2(b); F(1,1)=0;
  features=[log(f/(1-f)),f];
  avg=@(z) sum(z(:))/(1024*f*(1-f));
  for scale=[2.25 16 144]
    G=F.*exp(-D/scale);
    u=real(ifft2(G.*(y.^2./D)));
    v=real(ifft2(G.*(x.^2./D)));
    t=real(ifft2(G.*q));
    features=[features,avg(b.*u),avg(b.*v),avg(b.*t)];
    for phase={b,1-b}
      w=phase{1};
      features=[features,avg(w.*(u.^2+t.^2)),avg(w.*(v.^2+t.^2)),avg(w.*t.*(u+v))];
    end
    features=[features,avg(b.*(u.^3+t.^2.*(2*u+v))), ...
              avg(b.*(v.^3+t.^2.*(2*v+u))),avg(b.*t.*(u.^2+v.^2+u.*v+t.^2))];
  end
end
