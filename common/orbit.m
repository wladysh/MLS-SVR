function A = orbit(X)
  j=3:3:columns(X);
  V=X; V(:,j)=X(:,j+1); V(:,j+1)=X(:,j);
  R=X; R(:,j+2)=-R(:,j+2);
  S=V; S(:,j+2)=-S(:,j+2);
  A=[X; R; V; S];
end
