function e=tensor_error(P,Y)
  normF=@(x) sqrt(x(:,1).^2+x(:,2).^2+2*x(:,3).^2);
  e=100*normF(P-Y)./normF(Y);
end
