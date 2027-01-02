function features=features_laplace(d,j)
  % Top-first raster -> physical x,y coordinates.
  b=fliplr(reshape(double(d.fields(j,:)),32,32));
  r=2*b-1; f=mean(b(:)); c=log(d.hi(j)/d.lo(j));
  features=[c,f]; factor=1/(4*f*(1-f));
  [x,y]=ndgrid(pi*[0:15 -16:-1]/32);
  g=cat(3,sin(x).*cos(y),cos(x).*sin(y),1i*sqrt(2/3)*sin(x).*sin(y));
  den=sum(abs(g).^2,3); den(1,1)=1;
  u=cat(3,r,1i*r,zeros(32));
  for k=1:6
    F=fft2(u);
    F=F-2.*g.*(sum(conj(g).*F,3)./den);
    F(1,1,1:2)=0;
    v=ifft2(F);
    features=[features,factor*gram3(u,v)];
    factor=factor*tanh(c/4);
    u=v.*r;
    features=[features,factor*gram3(u,v)];
    factor=factor*tanh(c/4);
  end
  features=[features,c*directions(b)];
end

function t=gram3(a,b)
  p=sum(a(:).*b(:))/2048;
  q=real(sum(conj(a(:)).*b(:)))/2048;
  t=[q+real(p),q-real(p),imag(p)];
end

function t=directions(b)
  % Projector onto winding directions of 8-connected periodic components.
  seen=false(32); X=zeros(32); Y=zeros(32); queue=zeros(1024,1);
  dx=0; dy=0; t=[0 0 0];
  for start=find(b(:))'
    if seen(start), continue; end
    seen(start)=true; queue(1)=start; last=1; first=1;
    while first<=last
      i=queue(first); first=first+1;
      x=mod(i-1,32); y=floor((i-1)/32);
      for u=-1:1
        for v=-1:1
          k=1+mod(x+u,32)+32*mod(y+v,32);
          if ~b(k), continue; end
          a=X(i)+u; c=Y(i)+v;
          if ~seen(k)
            seen(k)=true; last=last+1; queue(last)=k; X(k)=a; Y(k)=c;
          else
            a=a-X(k); c=c-Y(k);
            if dx*c~=dy*a, t=[1 1 0]; return; end
            if a~=0 || c~=0, dx=a; dy=c; end
          end
        end
      end
    end
  end
  if dx~=0 || dy~=0, t=[dx^2,dy^2,dx*dy]/(dx^2+dy^2); end
end
