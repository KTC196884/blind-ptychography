#include "epie_internal.hpp"
#include "amplitude_search.hpp"

namespace epie {
bool exact_method() { return true; }

namespace {
using namespace detail;
double dot(Complex a, Complex b) {
    return a.real()*b.real() + a.imag()*b.imag();
}

// Keep valid pixels contiguous so all trial points reuse the same four FFTs.
struct Pixels {
    static constexpr int width=256;
    double ar[width],ai[width],br[width],bi[width],cr[width],ci[width],dr[width],di[width],target[width];
};

search::Solution optimize(const Workspace &ws, const bool *valid, const double *amplitude,
                          const Complex *a,const Complex *b,const Complex *c,
                          std::vector<Pixels> &blocks,search::Displacement weights) {
    search::Norms total;
    int count=0;
    for(int i=0;i<ws.n;i+=Pixels::width) {
        search::Norms n;
        for(int k=i;k<std::min(ws.n,i+Pixels::width);++k) {
            if(!valid[k])continue;
            const int l=ws.detector_indices[k];
            const auto d=ws.buffer[l]*ws.scale;
            const auto B=b[l]*ws.scale,C=c[l]*ws.scale;
            auto &p=blocks[count/Pixels::width];
            int j=count++%Pixels::width;
            p.ar[j]=a[k].real(); p.ai[j]=a[k].imag();
            p.br[j]=B.real(); p.bi[j]=B.imag();
            p.cr[j]=C.real(); p.ci[j]=C.imag();
            p.dr[j]=d.real(); p.di[j]=d.imag(); p.target[j]=amplitude[k];
            n.bb+=std::norm(B); n.cc+=std::norm(C); n.dd+=std::norm(d);
            n.bd+=dot(B,d); n.cd+=dot(C,d); n.bc+=dot(B,C);
            n.aa+=std::norm(a[k]); n.tt+=amplitude[k]*amplitude[k];
        }
        total.bb+=n.bb; total.cc+=n.cc; total.dd+=n.dd;
        total.bd+=n.bd; total.cd+=n.cd; total.bc+=n.bc;
        total.aa+=n.aa; total.tt+=n.tt;
    }
    auto evaluate=[&](double x,double y,double xy) {
        double sum=0;
        for(int i=0;i<count;i+=Pixels::width) {
            const auto &p=blocks[i/Pixels::width];
            double local=0;
#ifdef __clang__
#pragma clang loop vectorize(enable)
#endif
            for(int k=0;k<std::min(count-i,Pixels::width);++k) {
                const double re=p.ar[k]+x*p.br[k]+y*p.cr[k]+xy*p.dr[k];
                const double im=p.ai[k]+x*p.bi[k]+y*p.ci[k]+xy*p.di[k];
                const double diff=std::sqrt(re*re+im*im)-p.target[k];
                local+=diff*diff;
            }
            sum+=local;
        }
        return .5*sum;
    };
    auto component=[&](int i,int col) {
        const auto &p=blocks[(i/2)/Pixels::width];
        int k=(i/2)%Pixels::width;
        if(col==0) return i%2 ? p.bi[k] : p.br[k];
        if(col==1) return i%2 ? p.ci[k] : p.cr[k];
        return i%2 ? p.di[k] : p.dr[k];
    };
    return search::minimize(evaluate,total,2*count,component,weights);
}

// Reuse the forward plan on buffers with the same FFTW alignment and layout.
using Buffer=decltype(Workspace::buffer);
Buffer aligned_buffer(size_t n) {
    Buffer p(static_cast<Complex *>(fftw_malloc(n*sizeof(Complex))),fftw_free);
    if(!p) throw std::bad_alloc();
    std::uninitialized_value_construct_n(p.get(),n);
    return p;
}

// Short reductions keep the accumulation error small on full object fields.
double energy(std::span<const Complex> field) {
    double total=0;
    for(size_t first=0;first<field.size();first+=256) {
        double local=0;
        const auto last=std::min(field.size(),first+256);
#ifdef __clang__
#pragma clang loop vectorize(enable)
#endif
        for(size_t k=first;k<last;++k) local+=std::norm(field[k]);
        total+=local;
    }
    return total;
}

struct Scratch {
    Field object_direction;
    std::vector<Complex> dp, a;
    Buffer b, c;
    std::vector<Pixels> blocks;
    explicit Scratch(const Field &probe)
        : object_direction{probe.height+1,probe.width+1,
                           std::vector<Complex>(size_t(probe.height+1)*(probe.width+1))},
          dp(probe.values.size()), a(dp.size()), b(aligned_buffer(dp.size())), c(aligned_buffer(dp.size())),
          blocks((dp.size()+Pixels::width-1)/Pixels::width) {}
};

search::Solution exact_step(Field &obj, Field &probe, Workspace &ws,
                                    const Frames &frames, int f, Scratch &tmp) {
    BilinearPatch sampling(frames.positions[f]);
    auto &[direction, dp, a, b, c, blocks] = tmp;
    auto [p2,q2]=project(ws,obj,probe,sampling,frames,f,a.data());
    const int y0=sampling.top, x0=sampling.left;
    sampling.top=sampling.left=0;
    const double gain_o=p2>0 ? 1/p2 : 0, gain_p=q2>0 ? 1/q2 : 0;
    std::fill(direction.values.begin(),direction.values.end(),Complex{});
    for (int y=0; y<ws.h; ++y)
        for (int x=0; x<ws.w; ++x) {
            const int k=y*ws.w+x;
            const Complex delta=ws.buffer[ws.shifted[k]]*ws.scale;
            sampling.scatter(direction,y,x,gain_o*std::conj(probe.values[k])*delta);
            dp[k]=gain_p*std::conj(ws.patch.values[k])*delta;
        }
    // dp and direction are the actual updates to the full fields. For
    // fractional positions, direction is S_j* applied before taking the norm.
    auto weight=[](const auto &delta,const Field &field) {
        const double change=energy(delta);
        if(change==0) return 0.;
        const double norm=energy(field.values);
        // With a zero field only its own direction can be nonzero.
        return norm>0 ? change/norm : 1.;
    };
    const search::Displacement weights{weight(dp,probe),weight(direction.values,obj)};

    // Form B,C,D together, splitting each row at the ifftshift wrap.
    // The scatter buffer has one zero-padded row and column, so sampling
    // S_j S_j* is safe on every pixel, including integer positions.
    auto multiply=[](Complex u,Complex v) {
        return Complex(u.real()*v.real()-u.imag()*v.imag(),u.real()*v.imag()+u.imag()*v.real());
    };
    const auto w=sampling.weights;
    for(int y=0;y<ws.h;++y) for(int part=0;part<2;++part) {
        const int first=part ? ws.w/2 : 0, end=part ? ws.w : ws.w/2;
        const int shift=ws.shifted[y*ws.w+first]-first;
        const auto *v0=&direction(y,0),*v1=&direction(y+1,0);
#ifdef __clang__
#pragma clang loop vectorize(enable)
#endif
        for(int x=first;x<end;++x) {
            const int k=y*ws.w+x,j=shift+x;
            const auto dq=w[0]*v0[x]+w[1]*v0[x+1]+w[2]*v1[x]+w[3]*v1[x+1];
            b[j]=multiply(ws.patch.values[k],dp[k]);
            c[j]=multiply(probe.values[k],dq);
            ws.buffer[j]=multiply(dp[k],dq);
        }
    }
    for(auto *data:{b.get(),c.get()}) {
        auto *z=reinterpret_cast<fftw_complex *>(data);
        fftw_execute_dft(ws.forward.get(),z,z);
    }
    fftw_execute(ws.forward.get()); // D
    const auto *valid=frames.mask.data()+(frames.mask.size()==size_t(ws.n) ? 0 : size_t(f)*ws.n);
    auto step=optimize(ws,valid,frames.amplitudes.data()+size_t(f)*ws.n,
                             a.data(),b.get(),c.get(),blocks,weights);
    if(step.possible_limit)
        std::fprintf(stderr,"Frame %d: search cover reaches infinity. Using a finite feasible step, attainment uncertain.\n",f);
    const int rows=ws.h+(sampling.weights[2]!=0 || sampling.weights[3]!=0);
    const int cols=ws.w+(sampling.weights[1]!=0 || sampling.weights[3]!=0);
    for (int y=0;y<rows;++y)
        for (int x=0;x<cols;++x) obj(y0+y,x0+x)+=step.beta*direction(y,x);
    for (int k=0;k<ws.n;++k) probe.values[k]+=step.alpha*dp[k];
    return step;
}
}

FftwWisdom reconstruct(Field &obj, Field &probe, const Frames &frames,
                       std::span<const std::vector<int>> orders, Parameters params,
                       std::vector<SweepHistory> &history, const FftwWisdom *saved) {
    Scratch tmp(probe);
    auto update=[&](Field &o, Field &p, detail::Workspace &ws, const Frames &data, int f, Parameters) {
        return exact_step(o,p,ws,data,f,tmp);
    };
    return detail::solve(obj,probe,frames,orders,params,history,saved,update);
}
} // namespace epie
