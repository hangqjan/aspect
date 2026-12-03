// Generated from the documented polynomial mass-flux streamfunction.
#pragma once
#include <cmath>
namespace manufactured
{
  inline double ux(const double x,const double z,const double beta)
  {
    using std::exp;
    using std::pow;
    return 2*pow(x, 2)*z*pow(x - 1, 2)*(z - 1)*(2*z - 1)*exp(beta*(z - 1));
  }
  inline double uz(const double x,const double z,const double beta)
  {
    using std::exp;
    using std::pow;
    return 2*x*pow(z, 2)*(1 - 2*x)*(x - 1)*pow(z - 1, 2)*exp(beta*(z - 1));
  }
  inline double pressure(const double x,const double z,const double beta)
  {
    using std::exp;
    using std::pow;
    return (1.0/30.0)*(-2*pow(beta, 2)*pow(z, 3)*exp(beta*z) + 3*pow(beta, 2)*pow(z, 2)*exp(beta*z) - pow(beta, 2)*z*exp(beta*z) - 12*beta*pow(z, 2)*exp(beta*z) + 12*beta*z*exp(beta*z) - 2*beta*exp(beta*z) + 12*pow(x, 5)*(2*pow(beta, 2)*pow(z, 3) - 3*pow(beta, 2)*pow(z, 2) + pow(beta, 2)*z + 12*beta*pow(z, 2) - 12*beta*z + 2*beta + 12*z - 6)*exp(beta*z) + 30*pow(x, 4)*(-2*pow(beta, 2)*pow(z, 3) + 3*pow(beta, 2)*pow(z, 2) - pow(beta, 2)*z - 12*beta*pow(z, 2) + 12*beta*z - 2*beta - 12*z + 6)*exp(beta*z) + 20*pow(x, 3)*(2*pow(beta, 2)*pow(z, 3) - 3*pow(beta, 2)*pow(z, 2) + pow(beta, 2)*z - 2*beta*pow(z, 4) + 4*beta*pow(z, 3) + 10*beta*pow(z, 2) - 12*beta*z + 2*beta + 24*pow(z, 3) - 36*pow(z, 2) + 24*z - 6)*exp(beta*z) + 60*pow(x, 2)*z*(beta*pow(z, 3) - 2*beta*pow(z, 2) + beta*z - 12*pow(z, 2) + 18*z - 6)*exp(beta*z) - 20*x*z*(beta*pow(z, 3) - 2*beta*pow(z, 2) + beta*z - 12*pow(z, 2) + 18*z - 6)*exp(beta*z) - 12*z*exp(beta*z) + 300*(1 - z)*exp(beta) + 6*exp(beta*z))*exp(-beta);
  }
  inline double density(const double x,const double z,const double beta)
  {
    using std::exp;
    using std::pow;
    return (1.0/30.0)*(2*pow(beta, 3)*pow(z, 3)*exp(beta*z) - 3*pow(beta, 3)*pow(z, 2)*exp(beta*z) + pow(beta, 3)*z*exp(beta*z) + 18*pow(beta, 2)*pow(z, 2)*exp(beta*z) - 18*pow(beta, 2)*z*exp(beta*z) + 3*pow(beta, 2)*exp(beta*z) + 36*beta*z*exp(beta*z) - 18*beta*exp(beta*z) + 12*pow(x, 5)*(-2*pow(beta, 3)*pow(z, 3) + 3*pow(beta, 3)*pow(z, 2) - pow(beta, 3)*z - 18*pow(beta, 2)*pow(z, 2) + 18*pow(beta, 2)*z - 3*pow(beta, 2) - 36*beta*z + 18*beta - 12)*exp(beta*z) + 30*pow(x, 4)*(2*pow(beta, 3)*pow(z, 3) - 3*pow(beta, 3)*pow(z, 2) + pow(beta, 3)*z + 18*pow(beta, 2)*pow(z, 2) - 18*pow(beta, 2)*z + 3*pow(beta, 2) + 36*beta*z - 18*beta + 12)*exp(beta*z) + 20*pow(x, 3)*(-2*pow(beta, 3)*pow(z, 3) + 3*pow(beta, 3)*pow(z, 2) - pow(beta, 3)*z + 2*pow(beta, 2)*pow(z, 4) - 4*pow(beta, 2)*pow(z, 3) - 16*pow(beta, 2)*pow(z, 2) + 18*pow(beta, 2)*z - 3*pow(beta, 2) - 16*beta*pow(z, 3) + 24*beta*pow(z, 2) - 44*beta*z + 18*beta - 72*pow(z, 2) + 72*z - 24)*exp(beta*z) + 60*pow(x, 2)*(-pow(beta, 2)*pow(z, 4) + 2*pow(beta, 2)*pow(z, 3) - pow(beta, 2)*pow(z, 2) + 8*beta*pow(z, 3) - 12*beta*pow(z, 2) + 4*beta*z + 36*pow(z, 2) - 36*z + 6)*exp(beta*z) - 20*x*(-pow(beta, 2)*pow(z, 4) + 2*pow(beta, 2)*pow(z, 3) - pow(beta, 2)*pow(z, 2) + 8*beta*pow(z, 3) - 12*beta*pow(z, 2) + 4*beta*z + 36*pow(z, 2) - 36*z + 6)*exp(beta*z) + 20*(-pow(beta, 2)*x*pow(z, 2)*(x - 1)*(2*x - 1)*pow(z - 1, 2)*exp(beta*(z - 1)) + 2*beta*pow(x, 2)*z*(x - 1)*(z - 1)*(2*z - 1)*exp(beta*(z - 1)) - 4*beta*x*pow(z, 2)*(x - 1)*(2*x - 1)*(z - 1)*exp(beta*(z - 1)) + 2*beta*x*z*pow(x - 1, 2)*(z - 1)*(2*z - 1)*exp(beta*(z - 1)) - 4*beta*x*z*(x - 1)*(2*x - 1)*pow(z - 1, 2)*exp(beta*(z - 1)) + 2*pow(x, 2)*(x - 1)*(pow(z, 2) + 4*z*(z - 1) + pow(z - 1, 2))*exp(beta*(z - 1)) - 2*x*pow(z, 2)*(x - 1)*(2*x - 1)*exp(beta*(z - 1)) - 8*x*z*(x - 1)*(2*x - 1)*(z - 1)*exp(beta*(z - 1)) + 2*x*pow(x - 1, 2)*(pow(z, 2) + 4*z*(z - 1) + pow(z - 1, 2))*exp(beta*(z - 1)) - 2*x*(x - 1)*(2*x - 1)*pow(z - 1, 2)*exp(beta*(z - 1)) - 3*x*(x - 1)*(2*x - 1)*(pow(beta, 2)*pow(z, 2)*pow(z - 1, 2) + 4*beta*pow(z, 2)*(z - 1) + 4*beta*z*pow(z - 1, 2) + 2*pow(z, 2) + 8*z*(z - 1) + 2*pow(z - 1, 2))*exp(beta*(z - 1)) + 18*pow(z, 2)*(1 - 2*x)*pow(z - 1, 2)*exp(beta*(z - 1)) + 15)*exp(beta) + 12*exp(beta*z))*exp(-beta);
  }
}
