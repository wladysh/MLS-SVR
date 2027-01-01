#include "winding.h"
#include <iostream>
#include <iomanip>
int main(){
 std::array<unsigned char,1024> z;
 std::cout<<std::setprecision(17);
 while(std::cin.read((char*)z.data(),1024)){
  std::array<bool,1024> b;
  for(int i=0;i<1024;++i)b[i]=z[i];
  for(int j:{8,4})for(double t:winding(b,j))std::cout<<t<<" ";
  std::cout<<"\n";
 }
}
