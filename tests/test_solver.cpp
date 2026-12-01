#include "solver.cpp"
#include <cassert>
#include <iostream>
int main() {
    const double m=1e10;
    CSR a{2,2,{0,2,4},{0,1,0,1},{m+1,m,m,m+1}};
    fem::Spmv multiply=[&](const CSR&,const fem::Vector&x,fem::Vector&y) {
        y={(m+1)*x[0]+m*x[1],m*x[0]+(m+1)*x[1]};
    };
    auto diagonal=fem::build_jacobi_inverse(a);
    fem::CgOptions options; options.max_iterations=1000;options.record_history=true;
    auto result=fem::refined_jacobi_pcg(a,{1,2},multiply,diagonal,options);
    assert(result.status=="converged" && result.x_extended.size()==2 && result.iterations<=1000);
    auto independent=[&](const fem::ExtendedVector& x) {
        long double s=x[0]+x[1], d=x[0]-x[1];
        long double r0=1-((2*static_cast<long double>(m)+1)*s+d)/2;
        long double r1=2-((2*static_cast<long double>(m)+1)*s-d)/2;
        return std::sqrt((r0*r0+r1*r1)/5);
    };
    assert(independent(result.x_extended)<=1e-8L);
    fem::ExtendedVector rounded(result.x.begin(),result.x.end());
    assert(independent(rounded)>1e-8L);
    options.max_iterations=0;
    auto limit=fem::refined_jacobi_pcg(a,{1,2},multiply,diagonal,options);
    assert(limit.status=="max_iterations" && limit.iterations==0);
    auto zero=fem::refined_jacobi_pcg(a,{0,0},multiply,diagonal,options);
    assert(zero.status=="converged" && zero.iterations==0);
    bool rejected=false;
    try { fem::refined_jacobi_pcg(a,{1,2},multiply,{-1,1}); }
    catch(const std::invalid_argument&) { rejected=true; }
    assert(rejected);
    CSR indefinite{2,2,{0,2,4},{0,1,0,1},{1,2,2,1}};
    fem::Spmv bad=[](const CSR&,const fem::Vector&x,fem::Vector&y){y={x[0]+2*x[1],2*x[0]+x[1]};};
    auto failed=fem::refined_jacobi_pcg(indefinite,{1,-1},bad,{1,1});
    assert(failed.status=="nonpositive_curvature");
    fem::Spmv invalid=[](const CSR&,const fem::Vector&,fem::Vector&y){y={NAN,NAN};};
    auto invalid_result=fem::refined_jacobi_pcg(a,{1,2},invalid,diagonal);
    assert(invalid_result.status=="numerical_failure");
    // The native API still solves the original teaching fixture.
    CSR small{2,2,{0,2,4},{0,1,0,1},{4,1,1,3}};
    fem::Spmv small_multiply=[](const CSR&,const fem::Vector&x,fem::Vector&y){y={4*x[0]+x[1],x[0]+3*x[1]};};
    auto native=fem::conjugate_gradient(small,{1,2},small_multiply);
    assert(native.status=="converged" && std::abs(native.x[0]-1.0/11)<1e-14);
    std::cout<<"PASS: independent analytic residual, retained precision, budget/zero RHS, invalid preconditioner/backend, curvature rejection and native regression\n";
    std::cout<<"refined residual="<<result.relative_residual<<" rounded residual="<<static_cast<double>(independent(rounded))<<"\n";
}
