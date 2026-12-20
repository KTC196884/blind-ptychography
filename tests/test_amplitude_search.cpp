#include "amplitude_search.hpp"
#include <complex>
#include <random>
#include <stdexcept>

using namespace epie::search;
using Z=std::complex<double>;
struct Pixel { Z a,b,c,d; double target; };
using Frame=std::vector<Pixel>;

double loss(const Frame &pixels,double x,double y,double xy) {
    double sum=0;
    for(auto [a,b,c,d,t]:pixels) {
        double e=std::abs(a+x*b+y*c+xy*d)-t;
        sum+=.5*e*e;
    }
    return sum;
}

bool covered(const Solution &s,double u,double v) {
    for(auto r:s.regions) {
        double x=r[4]*u+r[5]*v+r[6]*u*v,y=r[7]*u+r[8]*v+r[9]*u*v;
        if(r[0]<=x && x<=r[1] && r[2]<=y && y<=r[3]) return true;
    }
    return false;
}

Solution solve(const Frame &pixels,Displacement weights={1,1}) {
    Norms n;
    for(auto [a,b,c,d,t]:pixels) {
        n.bb+=norm(b);n.cc+=norm(c);n.dd+=norm(d);n.aa+=norm(a);n.tt+=t*t;
        n.bd+=real(conj(b)*d);n.cd+=real(conj(c)*d);n.bc+=real(conj(b)*c);
    }
    auto component=[&](int i,int col) {
        const auto &p=pixels[i/2];
        auto z=col==0?p.b:col==1?p.c:p.d;
        return i%2 ? z.imag() : z.real();
    };
    auto s=minimize([&](double x,double y,double xy){return loss(pixels,x,y,xy);},
                    n,2*pixels.size(),component,weights);
    if(!(s.alpha>=0 && s.beta>=0 && s.relative_gap<=relative_tolerance &&
         s.value==loss(pixels,s.alpha,s.beta,s.alpha*s.beta) && !s.regions.empty()))
        throw std::runtime_error("Invalid minimum");
    for(auto r:s.regions)
        if(std::hypot(r[1]-r[0],r[3]-r[2])>diameter_tolerance)
            throw std::runtime_error("Incomplete localization");
    return s;
}

void known(const Frame &pixels,double minimum,std::vector<std::pair<double,double>> points) {
    auto s=solve(pixels);
    if(std::abs(s.value-minimum)>s.relative_gap*loss(pixels,0,0,0)+1e-12)
        throw std::runtime_error("Invalid optimality gap");
    for(auto [x,y]:points)
        if(!covered(s,x,y) || std::abs(loss(pixels,x,y,x*y)-minimum)>1e-12)
            throw std::runtime_error("Missed global minimizer");
}

int main(){
    // Four isolated ties, including boundary solutions, with a positive minimum.
    known({{-1,1,0,0,1},{-1,0,1,0,.5},{1,-1,-1,1,.5},{1,0,0,0,1.5}},
          .125,{{0,.5},{0,1.5},{2,.5},{2,1.5}});
    // Loss zero at the origin must not bypass other minimizers.
    known({{-2,1,0,0,2},{-3,0,1,0,3}},0,{{0,0},{4,0},{0,6},{4,6}});
    known({{0,1,0,0,6},{0,0,1,0,9},{0,0,0,1,54}},0,{{6,9}});
    // One-pixel ePIE. Both branches of |(1-alpha/2)(1-beta/2)|=1/2.
    known({{1,-.5,-.5,.25,.5}},0,{{0,1},{1,0},{0,3},{3,0},{3,4},{1026,2+1./512}});
    known({{1,0,0,0,2}},.5,{{0,0},{1000,2000}});
    known({{0,3,1,0,6}},0,{{0,6},{1,3},{2,0}});
    known({{0,1,1,1,3}},0,{{1,1},{0,3},{3,0}});
    known({{0,1,-2,0,5}},0,{{5,0},{0,2.5},{2005,1000}});
    known({{0,0,1,0,3}},0,{{0,3},{1e6,3}});
    known({{0,0,0,1,4}},0,{{1,4},{8,.5}});
    // Singular along beta=1 or alpha=1, with an independent second column.
    known({{0,-1,0,1,2},{0,0,1,0,3}},0,{{1,3}});
    known({{0,0,-1,1,2},{0,1,0,0,.5}},0,{{.5,4}});
    known({{0,-1,0,1,0},{0,0,1,0,1}},0,{{0,1},{1e6,1}});
    // The infimum at beta=1 and |alpha*(beta-1)|=1 is unattainable.
    // A point on the open boundary must never supply a fictitious zero upper bound.
    auto limit=solve({{0,-1,0,1,1},{0,0,1,0,1}});
    if(!(limit.possible_limit && limit.value>0 && limit.value<=relative_tolerance)) throw std::runtime_error("Invalid limit");

    // For x=3a+b=6 and h=a^2+3b^2, the closest point is (27/14,3/14).
    auto linear=solve({{0,3,1,0,6}},{1,3});
    if(std::hypot(linear.alpha-27./14,linear.beta-3./14)>1e-4)
        throw std::runtime_error("Incorrect weighted linear tie");
    auto isolated=solve({{-1,1,0,0,.5},{-2,0,1,0,.5},{1,0,0,0,1.5}});
    if(std::hypot(isolated.alpha-.5,isolated.beta-1.5)>1e-4)
        throw std::runtime_error("Incorrect isolated tie");
    // |(1-a/2)(1-b/2)|=1/2. Equal weights favor updating both fields.
    auto both=solve({{1,-.5,-.5,.25,.5}});
    if(std::hypot(both.alpha-2+std::sqrt(2.),both.beta-2+std::sqrt(2.))>3e-4)
        throw std::runtime_error("Incorrect hyperbolic tie");
    auto weighted=solve({{0,0,0,1,4}},{16,1});
    if(std::hypot(weighted.alpha-1,weighted.beta-4)>2e-4)
        throw std::runtime_error("Incorrect weighted product tie");
    auto zero=solve({{-2,1,0,0,2},{-3,0,1,0,3}});
    if(zero.alpha!=0 || zero.beta!=0) throw std::runtime_error("Non-minimal zero loss step");

    std::mt19937 rng(42);
    std::normal_distribution<double> normal;
    auto draw=[&](){return Z(normal(rng),normal(rng));};
    // Compare each constrained hyperbola minimum with a known feasible
    // point, including both signs of the shifts and unequal field weights.
    std::mt19937 gen(370);
    std::uniform_real_distribution<double> draw_pos(.05,5.);
    for(int trial=0;trial<1000;++trial) {
        Domain q;
        q.mode=Mode::product;
        q.r=(trial%2 ? 1 : -1)*draw_pos(gen);
        q.s=(trial%4<2 ? 1 : -1)*draw_pos(gen);
        const double a=draw_pos(gen),b=draw_pos(gen),x=q.r*a+q.s*b+a*b;
        Displacement h{draw_pos(gen),draw_pos(gen)};
        auto [u,v]=product_minimum(q,x,h);
        if(!(u>=0 && v>=0 && std::abs(q.r*u+q.s*v+u*v-x)<1e-10 &&
             h(u,v)<=h(a,b)+1e-10)) throw std::runtime_error("Invalid hyperbola minimum");
    }
    for(int trial=0;trial<400;++trial){
        Frame pixels;
        double u=trial%5==0?2.:std::generate_canonical<double,32>(rng)*6;
        double v=trial%7==0?0.:std::generate_canonical<double,32>(rng)*6;
        for(int k=0;k<8;++k){
            auto a=draw(),b=draw(),c=draw(),d=draw();
            pixels.push_back({a,b,c,d,trial%2 ? std::abs(a+u*b+v*c+u*v*d) : std::abs(draw())});
        }
        auto s=solve(pixels);
        if(trial%2 && !covered(s,u,v)) throw std::runtime_error("Known zero missing");
        double upper=loss(pixels,u,v,u*v);
        for(int i=0;i<=40;++i)for(int j=0;j<=40;++j)
            upper=std::min(upper,loss(pixels,i/10.,j/10.,i*j/100.));
        if(s.value>upper+s.relative_gap*loss(pixels,0,0,0)+1e-12)
            throw std::runtime_error("Better grid point");
    }
}
