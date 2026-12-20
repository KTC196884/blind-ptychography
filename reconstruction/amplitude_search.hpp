#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <map>
#include <queue>
#include <stdexcept>
#include <utility>
#include <vector>
#include <numeric>

namespace epie::search {
inline constexpr double relative_tolerance = 1e-8;
inline constexpr double diameter_tolerance = 1e-4;
inline constexpr int evaluation_limit = 100000;
// [x0,x1,y0,y1] followed by the two rows of the map (alpha,beta,alpha*beta) -> (x,y).
using Region = std::array<double,10>;
struct Solution {
    double alpha=0, beta=0, value=0, relative_gap=0, displacement_sq=0;
    int evaluations=0;
    bool possible_limit=false;
    std::vector<Region> regions;
};
struct Box {
    double x,y,right,top,lower,wx,wy;
    bool operator<(const Box& other) const { return lower>other.lower; }
};

// Minimize the bilinear interpolant of the four corner losses minus
// a*t*(1-t)+b*s*(1-s), where t,s are local coordinates in [0,1].
inline double quadratic_min(double f00,double f10,double f01,double f11,double a,double b) {
    const double c=(f11-f10)-(f01-f00), g=f10-f00-a, h=f01-f00-b;
    auto edge=[](double l,double q) {
        if(q<=0) return std::min(l,0.);
        double t=std::clamp(-.5*l/q,0.,1.);
        return t*(l+q*t);
    };
    double z=std::min({f00+edge(g,a), f00+edge(h,b), f01+edge(g+c,a), f10+edge(h+c,b)});
    const double det=4*a*b-c*c;
    if(det>0) {
        const double t=(c*h-2*b*g)/det,s=(c*g-2*a*h)/det;
        if(t>0 && t<1 && s>0 && s<1) z=std::min(z,f00+(g*t+h*s)*.5);
    }
    // A singular PSD quadratic attains its minimum on an edge as well.
    return std::max(0.,z);
}

// Real Gram entries on the valid pixels. tt is the squared norm of the target.
struct Norms { double bb=0,cc=0,dd=0,bd=0,cd=0,bc=0,aa=0,tt=0; };
struct Projection { double ratio, distance; };

// Distance to the real span. Check the actual components before treating nearly
// parallel directions as identical. An uncertain rank must not discard a dimension.
template<class Component>
Projection project(double uu,double uv,double vv,int u,int v,int size,Component component) {
    if(uu==0) return {0,0};
    double r=uv/vv, residual=std::fma(-r,uv,uu);
    if(residual>1e-9*uu) return {r,std::sqrt(residual)*(1-1e-10*uu/residual)};
    int pivot=0;
    for(int i=1;i<size;++i)
        if(std::abs(component(i,v))>std::abs(component(pivot,v))) pivot=i;
    const double pu=component(pivot,u),pv=component(pivot,v);
    r=pu/pv;
    double sum=0, dot=0;
    bool parallel=true;
    for(int i=0;i<size;++i) {
        const double z=std::fma(-r,component(i,v),component(i,u));
        // Compare cross products, including the rounding residual. A ratio
        // such as 1/3 need not be representable even for exactly parallel data.
        double a=component(i,u), b=component(i,v);
        double left=a*pv,right=b*pu;
        parallel &= left==right && std::fma(a,pv,-left)==std::fma(b,pu,-right);
        sum+=z*z;
        dot+=z*component(i,v);
    }
    if(parallel) return {r,0};
    residual=std::fma(-dot/vv,dot,sum);
    if(!(residual>1e-10*sum)) throw std::runtime_error("Ambiguous amplitude direction rank");
    return {r+dot/vv,std::sqrt(residual)*(1-1e-9)};
}

// Each reduced coordinate is a linear combination of alpha, beta and alpha*beta.
// In a collapsed direction the preimage of a small rectangle can be unbounded.
enum class Mode { direct, linear, product, fold_alpha, fold_beta };
struct Domain {
    Mode mode=Mode::direct;
    double r=0,s=0;
    Norms curvature{};
    std::vector<Region> roots;
    void add(double x,double right,double y,double top,
             double a=1,double b=0,double c=0,double d=0,double e=1,double f=0) {
        if(!(std::isfinite(x) && std::isfinite(right) && std::isfinite(y) && std::isfinite(top)
             && x<=right && y<=top)) throw std::runtime_error("Invalid amplitude search domain");
        roots.push_back({x,right,y,top,a,b,c,d,e,f});
    }
    // Return a feasible representative. Fold boundary x=-r,y!=0 is a limit only.
    std::pair<double,double> lift(double x,double y) const {
        if(mode==Mode::direct) return {x,y};
        if(mode==Mode::linear || mode==Mode::product) {
            if(x==0) return {0,0};
            if((x>0 && r>0) || (x<0 && r<0)) return {x/r,0};
            if((x>0 && s>0) || (x<0 && s<0)) return {0,x/s};
            // r,s <= 0 and x > 0. Solve (alpha+s)(beta+r)=x+rs.
            const double z=std::sqrt(x+r*s);
            return {z-s,z-r};
        }
        double a=y==0 ? 0 : y/(x+r);
        return mode==Mode::fold_alpha ? std::pair{a,x} : std::pair{x,a};
    }
};

template<class Component>
Domain domain(Norms n,double K,int size,Component component) {
    Domain q;
    q.curvature=n;
    const double B=std::sqrt(n.bb),C=std::sqrt(n.cc),D=std::sqrt(n.dd);
    // Rank one: search a single scalar x. Its inverse image describes all ties.
    auto scalar=[&](Mode mode,double r,double s,double norm) {
        q.mode=mode; q.r=r; q.s=s; q.curvature={norm*norm};
        const double top=norm==0 ? 0 : K/norm;
        q.add(r<0 || s<0 ? -top : 0,top,0,0,r,s,mode==Mode::product,0,0,0);
        return q;
    };
    if(D==0) {
        if(B==0) return scalar(Mode::linear,0,C>0,C);
        if(C==0) return scalar(Mode::linear,1,0,B);
        auto p=project(n.cc,n.bc,n.bb,1,0,size,component);
        if(p.distance==0) return scalar(Mode::linear,1,p.ratio,B);
        if(n.bc>=0) q.add(0,K/B,0,K/C);
        else q.add(0,(K/B)*(C/p.distance),0,K/p.distance);
        return q;
    }
    auto b=project(n.bb,n.bd,n.dd,0,2,size,component);
    auto c=project(n.cc,n.cd,n.dd,1,2,size,component);
    // Distances to the rays -tD, t >= 0.
    double db=b.ratio<0 ? b.distance : B, dc=c.ratio<0 ? c.distance : C;
    if(b.distance==0 && c.distance==0)
        return scalar(Mode::product,b.ratio,c.ratio,D);
    if(db>0 && dc>0) {
        // alpha ||B+beta D|| <= K + beta ||C|| and
        // beta ||D|| <= ||B+beta D|| + ||B||. Swap axes for beta.
        q.add(0,K/db+(C/D)*(1+B/db),0,K/dc+(B/D)*(1+C/dc));
    } else {
        // B=rD: x=beta, y=alpha*(beta+r), Z=A+xC+yD.
        // The two sectors have opposite signs of y. For C=sD swap alpha,beta.
        const bool fold=db==0;
        q.mode=fold ? Mode::fold_alpha : Mode::fold_beta;
        q.r=fold ? b.ratio : c.ratio;
        const double length=fold ? C : B;
        const double X=K/(fold ? c.distance : b.distance), Y=X*length/D;
        q.curvature={length*length,n.dd};
        auto sector=[&](double l,double h,double v,double w) {
            q.add(l,h,v,w,!fold,fold,0,fold?q.r:0,fold?0:q.r,1);
        };
        if(q.r<0) sector(0,std::min(X,-q.r),-Y,0);
        if(X>=-q.r) sector(-q.r,X,0,Y);
    }
    return q;
}

// Secondary objective for the physical steps, even when the search uses
// reduced coordinates. p and o are computed once from the pre-update fields.
struct Displacement {
    double p, o;
    double operator()(double a,double b) const {return p*a*a+o*b*b;}
};
using Step=std::pair<double,double>;

// Split the quartic at its stationary points. F''(t)=6p*t*(2t-s)
// gives all monotonicity intervals of F', including a possible double root.
template<class F>
inline std::vector<double> partition_roots(const std::vector<double> &cuts,F f) {
    std::vector<double> points{cuts.front()};
    for(size_t i=1;i<cuts.size();++i) {
        double a=cuts[i-1],b=cuts[i];
        if((f(a)<0)!=(f(b)<0)) {
            const bool sign=f(a)<0;
            for(int j=0;j<100;++j) {
                const double m=std::midpoint(a,b);
                if(m==a || m==b) break;
                if((f(m)<0)==sign) a=m;
                else b=m;
            }
            points.push_back(std::midpoint(a,b));
        }
        points.push_back(cuts[i]);
    }
    return points;
}

// Minimize h on r*a+s*b+a*b=x, a,b>=0. Check both axes and every
// stationary point. With t=a+s, b=(x+r*s)/t-r, h'(t)*t^3/2 is quartic.
inline Step product_minimum(const Domain &q,double x,Displacement h) {
    Step best=q.lift(x,0);
    if(x==0) return best;
    auto consider=[&](double a,double b) {
        if(a>=0 && b>=0 && h(a,b)<h(best.first,best.second)) best={a,b};
    };
    const double r=q.r,s=q.s,k=x+r*s;
    if(r!=0) consider(x/r,0);
    if(s!=0) consider(0,x/s);
    if(k==0) return best; // two lines, closest points occur on the axes
    double upper=s+std::sqrt(h(best.first,best.second)/h.p);
    std::vector<double> cuts{s,upper};
    for(double t:{0.,s*.5}) if(s<t && t<upper) cuts.push_back(t);
    std::sort(cuts.begin(),cuts.end());
    auto extrema=partition_roots(cuts,[&](double t){
        return h.p*t*t*(4*t-3*s)+h.o*k*r;
    });
    auto roots=partition_roots(extrema,[&](double t){
        return h.p*(t-s)*t*t*t+h.o*k*(r*t-k);
    });
    for(double t:roots) if(t!=0) consider(t-s,(x-r*(t-s))/t);
    return best;
}

// Minimum over the entire preimage of a retained search rectangle.
inline Step least_motion(const Domain &q,const Box &b,Displacement h) {
    if(q.mode==Mode::direct) return {b.x,b.y};
    // Scaling any feasible step toward (0,0) crosses every intermediate
    // scalar level by continuity and decreases displacement.
    if(q.mode==Mode::linear || q.mode==Mode::product) {
        double x=std::clamp(0.,b.x,b.right);
        if(x==0) return {0,0};
        if(q.mode==Mode::product) return product_minimum(q,x,h);
        double r=x*q.r>0 ? q.r : 0, s=x*q.s>0 ? q.s : 0;
        if(r==0 || s==0) return q.lift(x,0);
        const double scale=x/(r*r/h.p+s*s/h.o);
        return {scale*r/h.p,scale*s/h.o};
    }
    // Fold: h = w*x^2 + z*y^2/(x+r)^2. Choose |y| smallest. On the
    // negative branch h increases, on the positive branch it is convex.
    double y=std::clamp(0.,b.y,b.top), lo=b.x,hi=b.right;
    if(y==0 || hi<=-q.r) return q.lift(lo,y);
    const double w=q.mode==Mode::fold_alpha ? h.o : h.p;
    const double z=q.mode==Mode::fold_alpha ? h.p : h.o;
    for(int i=0;i<100;++i) {
        double m=std::midpoint(lo,hi),t=m+q.r;
        if(lo==m || hi==m) break;
        if(w*m*t*t*t<z*y*y) lo=m;
        else hi=m;
    }
    return q.lift(hi,y);
}

// evaluate(u,v,w) returns || |A+uB+vC+wD| - target ||^2/2.
// component(i,j) indexes real and imaginary parts of columns B,C,D.
template<class Evaluate,class Component>
Solution minimize(Evaluate evaluate, Norms n,int size,Component component,Displacement hcost) {
    if(!std::isfinite(hcost.p) || !std::isfinite(hcost.o) || hcost.p<0 || hcost.o<0)
        throw std::runtime_error("Invalid relative displacement weights");
    std::priority_queue<Box> queue;
    std::map<std::pair<double,double>,double> memo;
    Solution best;
    best.value=std::numeric_limits<double>::infinity();
    auto loss=[&](double u,double v,double w) {
        if(++best.evaluations>evaluation_limit)
            throw std::runtime_error("Amplitude search evaluation limit before complete cover");
        double f=evaluate(u,v,w);
        if(!std::isfinite(f) || f<0) throw std::runtime_error("Invalid amplitude loss");
        return f;
    };
    auto trial=[&](double u,double v) {
        const double f=loss(u,v,u*v);
        if(f<best.value) {best.value=f; best.alpha=u; best.beta=v;}
        return f;
    };
    const double start=trial(0,0);
    memo[{0,0}]=start;
    // Every minimizer satisfies ||alpha B + beta C + alpha beta D|| <= K.
    const double K=(std::sqrt(n.aa)+std::sqrt(n.tt)+std::sqrt(2*start))*(1+1e-10);
    const auto q=domain(n,K,size,component);
    auto value=[&](double x,double y) {
        auto [it,inserted]=memo.try_emplace({x,y},0.);
        if(inserted) {
            if(q.mode==Mode::direct) it->second=trial(x,y);
            else {
                // Evaluate the continuous extension for the lower bound only.
                // Only finite, feasible steps may improve the upper bound.
                if(q.mode==Mode::fold_alpha) it->second=loss(0,x,y);
                if(q.mode==Mode::fold_beta) it->second=loss(x,0,y);
                if(q.mode==Mode::product) it->second=loss(0,0,x);
                if(q.mode==Mode::linear) it->second=q.r==0 ? loss(0,x,0) : loss(x,0,0);
                if(it->second<=best.value &&
                   !((q.mode==Mode::fold_alpha || q.mode==Mode::fold_beta) && x==-q.r && y!=0)) {
                    auto [u,v]=q.lift(x,y);
                    if(u>=0 && v>=0 && std::isfinite(u) && std::isfinite(v)) trial(u,v);
                }
            }
        }
        return it->second;
    };
    // For fixed y, -target*|Z| is concave in x. The remaining quadratic
    // has exact chord error .5*w^2*t*(1-t)*||B+yD||^2. Repeat along y.
    const auto &m=q.curvature;
    auto nx=[&](double t){return m.bb+t*(2*m.bd+t*m.dd);};
    auto ny=[&](double t){return m.cc+t*(2*m.cd+t*m.dd);};
    auto add=[&](double x,double right,double y,double top) {
        const double w=right-x,h=top-y;
        const double a=.5*w*w*std::max({0.,nx(y),nx(top)});
        const double b=.5*h*h*std::max({0.,ny(x),ny(right)});
        const double f00=value(x,y),f10=value(right,y),f01=value(x,top),f11=value(right,top);
        const double margin=1e-12*(start+a+b+f00+f10+f01+f11);
        if(!std::isfinite(margin)) throw std::runtime_error("Nonfinite chord bound");
        const double lo=std::max(0.,quadratic_min(f00,f10,f01,f11,a,b)-margin);
        if(lo<=best.value) queue.push({x,y,right,top,lo,a,b});
    };
    for(const auto &r:q.roots) add(r[0],r[1],r[2],r[3]);
    // Reserve half the loss tolerance for the primary optimum, half for
    // the minimum-displacement representative of each surviving box.
    const double half_gap=0.5*relative_tolerance*start;
    struct Leaf {Box box; Step step; double value;};
    std::vector<Leaf> leaves;
    while(!queue.empty()) {
        auto b=queue.top(); queue.pop();
        if(b.lower>best.value) break;
        double w=b.right-b.x,h=b.top-b.y;
        const bool small=std::hypot(w,h)<=diameter_tolerance;
        const bool localize=small && best.value-b.lower<=half_gap;
        if(localize) {
            if(start==0) {
                leaves.push_back({b,{0,0},0});
                continue;
            }
            if((q.mode==Mode::fold_alpha || q.mode==Mode::fold_beta) &&
               b.x==b.right && b.x==-q.r && (b.y>0 || b.top<0)) continue;
            auto [u,v]=least_motion(q,b,hcost);
            if(!(u>=0 && v>=0 && std::isfinite(u) && std::isfinite(v)))
                throw std::runtime_error("Invalid minimum displacement step");
            const double f=q.mode==Mode::direct ? value(u,v) : trial(u,v);
            if(f-b.lower<=half_gap) {
                leaves.push_back({b,{u,v},f});
                continue;
            }
        }
        bool split_x=w>=h;
        if(!localize && w>0 && h>0 && ((w>diameter_tolerance)==(h>diameter_tolerance)))
            split_x=b.wx==b.wy ? w>=h : b.wx>b.wy;
        if(split_x) {
            const double mid=std::midpoint(b.x,b.right);
            if(mid==b.x || mid==b.right) throw std::runtime_error("Amplitude search stalled on x");
            add(b.x,mid,b.y,b.top); add(mid,b.right,b.y,b.top);
        } else {
            const double mid=std::midpoint(b.y,b.top);
            if(mid==b.y || mid==b.top) throw std::runtime_error("Amplitude search stalled on y");
            add(b.x,b.right,b.y,mid); add(b.x,b.right,mid,b.top);
        }
    }
    // A later incumbent can invalidate a previously retained leaf.
    const double upper=best.value;
    double lower=upper;
    for(const auto &[b,step,f]:leaves) if(b.lower<=upper) {
        lower=std::min(lower,b.lower);
        const auto [u,v]=step;
        const double cost=hcost(u,v),old=hcost(best.alpha,best.beta);
        if(f<=start && (cost<old || (cost==old && f<best.value))) {
            best.alpha=u; best.beta=v; best.value=f;
        }
        auto region=q.roots.front();
        region[0]=b.x; region[1]=b.right; region[2]=b.y; region[3]=b.top;
        best.regions.push_back(region);
        if((q.mode==Mode::fold_alpha || q.mode==Mode::fold_beta) &&
           b.x<=-q.r && -q.r<=b.right && (b.y!=0 || b.top!=0))
            best.possible_limit=true;
    }
    if(start>0) best.relative_gap=std::max(0.,(best.value-lower)/start);
    if(best.relative_gap>relative_tolerance) throw std::runtime_error("Displacement step exceeds loss tolerance");
    best.displacement_sq=hcost(best.alpha,best.beta);
    if(best.regions.empty()) throw std::runtime_error("Empty amplitude search cover");
    return best;
}
}
