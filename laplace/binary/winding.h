#pragma once
#include <array>
// Project onto the winding directions of the high phase on the torus.
inline std::array<double,3> winding(const std::array<bool,1024>& b,int neighbors){
 int x[1024]={},y[1024]={},q[1024],dx=0,dy=0;
 bool seen[1024]={};
 for(int s=0;s<1024;++s){
  if(!b[s]||seen[s])continue;
  seen[s]=true;q[0]=s;
  int end=1;
  for(int j=0;j<end;++j){
   int i=q[j];
   for(int u=-1;u<=1;++u)for(int v=-1;v<=1;++v){
    if((!u&&!v)||(neighbors==4&&u&&v))continue;
    int k=((i/32+u+32)%32)*32+(i%32+v+32)%32;
    if(!b[k])continue;
    int a=x[i]+u,c=y[i]+v;
    if(!seen[k]){seen[k]=true;q[end++]=k;x[k]=a;y[k]=c;continue;}
    a-=x[k];c-=y[k];
    if(!a&&!c)continue;
    if(dx*c!=dy*a)return {1,1,0};
    dx=a;dy=c;
   }
  }
 }
 double d=dx*dx+dy*dy;
 if(!d)return {0,0,0};
 return {dx*dx/d,dy*dy/d,dx*dy/d};
}
