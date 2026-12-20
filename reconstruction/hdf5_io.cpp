#include "amplitude_search.hpp"
#include "hdf5_io.hpp"
#include <H5Cpp.h>
#include <climits>
#include <stdexcept>
#include <unistd.h>

namespace ptycho {
namespace {
using namespace H5;
using Dims = std::vector<hsize_t>;

Dims shape(const DataSet &d) {
    auto space = d.getSpace();
    Dims dims(space.getSimpleExtentNdims());
    space.getSimpleExtentDims(dims.data());
    return dims;
}

void require(bool ok, const std::string &message) {
    if (!ok) throw std::runtime_error(message);
}

DataSet dataset(const H5File &file, const std::string &key, const Dims &expected) {
    auto d = file.openDataSet(key);
    require(shape(d) == expected, "Unexpected shape for " + key);
    return d;
}

CompType complex_type() {
    CompType type(sizeof(epie::Complex));
    type.insertMember("r", 0, PredType::NATIVE_DOUBLE);
    type.insertMember("i", sizeof(double), PredType::NATIVE_DOUBLE);
    return type;
}

Orders read_orders(const DataSet &d) {
    auto dims = shape(d);
    require(dims.size() == 2 && dims[0] && dims[1], "Expected a nonempty sweep-by-frame table");
    std::vector<int> flat(dims[0] * dims[1]);
    d.read(flat.data(), PredType::NATIVE_INT);
    Orders orders;
    for (size_t i = 0; i < flat.size(); i += dims[1]) {
        auto &row = orders.emplace_back(flat.begin() + i, flat.begin() + i + dims[1]);
        std::vector<bool> seen(row.size());
        for (int j : row) {
            require(j >= 0 && size_t(j) < row.size() && !seen[j], "Invalid frame permutation");
            seen[j] = true;
        }
    }
    return orders;
}

template<typename T>
T scalar(const H5File &f, const char *key, const PredType &type) {
    T value;
    dataset(f, key, {}).read(&value, type);
    return value;
}

void write_field(H5File &f, const char *key, const epie::Field &field) {
    require(std::all_of(field.values.begin(), field.values.end(), [](auto z) {
        return std::isfinite(z.real()) && std::isfinite(z.imag());
    }), std::string("Non-finite ") + key);
    hsize_t dims[]{hsize_t(field.height), hsize_t(field.width)};
    auto type = complex_type();
    f.createDataSet(key, type, DataSpace(2, dims)).write(field.values.data(), type);
}
} // namespace

Measurements read_measurements(const Path &path) {
    H5File f(path.string(), H5F_ACC_RDONLY);
    auto intensity = f.openDataSet("I");
    auto dims = shape(intensity);
    require(dims.size() == 3 && dims[0] && dims[1] && dims[2] &&
            dims[1] <= INT_MAX && dims[2] <= INT_MAX / dims[1], "Invalid detector dimensions");
    auto frames = dims[0], pixels = dims[1] * dims[2];
    Measurements m{};
    m.height = int(dims[1]);
    m.width = int(dims[2]);
    auto mask = f.openDataSet("valid_mask");
    auto md = shape(mask);
    require(md == dims || md == Dims{dims[1], dims[2]}, "Invalid mask dimensions");
    m.mask_size = md.size() == 3 ? frames * pixels : pixels;
    m.mask = std::make_unique<bool[]>(m.mask_size);
    static_assert(sizeof(bool) == 1);
    mask.read(m.mask.get(), PredType::NATIVE_UCHAR);
    double center[2];
    dataset(f, "beam_center_yx", {2}).read(center, PredType::NATIVE_DOUBLE);
    for (size_t i = 0; i < 2; ++i) {
        require(center[i] >= 0 && center[i] < dims[i+1] && std::floor(center[i]) == center[i], "Invalid beam center");
        m.beam_center_yx[i] = int(center[i]);
    }
    std::vector<int> ids(frames);
    dataset(f, "frame_ids", {frames}).read(ids.data(), PredType::NATIVE_INT);
    std::vector<double> positions(frames * 2);
    dataset(f, "positions", {frames, 2}).read(positions.data(), PredType::NATIVE_DOUBLE);
    for (size_t i = 0; i < frames; ++i) {
        require(ids[i] == int(i+1), "Frame IDs do not follow acquisition order");
        m.positions.push_back({positions[2*i], positions[2*i+1]});
    }
    m.amplitudes.resize(frames * pixels);
    intensity.read(m.amplitudes.data(), PredType::NATIVE_DOUBLE);
    for (size_t frame = 0; frame < frames; ++frame) {
        const bool *valid = m.mask.get() + (md.size() == 3 ? frame * pixels : 0);
        auto *a = m.amplitudes.data() + frame * pixels;
        for (size_t k = 0; k < pixels; ++k)
            if (valid[k]) a[k] = std::sqrt(a[k]);
    }
    return m;
}

epie::Field read_field(const Path &path, const std::string &key) {
    H5File f(path.string(), H5F_ACC_RDONLY);
    auto d = f.openDataSet(key);
    auto dims = shape(d);
    require(dims.size() == 2 && dims[0] && dims[1] && dims[0] <= INT_MAX && dims[1] <= INT_MAX, "Invalid field " + key);
    epie::Field field{int(dims[0]), int(dims[1]), std::vector<epie::Complex>(dims[0]*dims[1])};
    d.read(field.values.data(), complex_type());
    return field;
}

Orders read_checkpoint_orders(const Path &path) {
    H5File f(path.string(), H5F_ACC_RDONLY);
    return read_orders(f.openDataSet("parameters/scan_orders"));
}

std::vector<epie::SweepHistory> read_history(const Path &path, const epie::Parameters &settings, const Orders &orders) {
    require(result_exists(path, settings, orders, true), "Missing checkpoint history: " + path.string());
    H5File f(path.string(), H5F_ACC_RDONLY);
    std::vector<int> sweep(orders.size());
    f.openDataSet("history/sweep").read(sweep.data(), PredType::NATIVE_INT);
    auto column = [&](const char *key) {
        std::vector<double> values(orders.size());
        f.openDataSet(key).read(values.data(), PredType::NATIVE_DOUBLE);
        return values;
    };
    auto loss = column("history/loss");
    auto pg = column("history/probe_gradient_norm");
    auto og = column("history/object_gradient_norm");
    const auto probe_peak = column("history/probe_max_abs");
    const auto object_peak = column("history/object_max_abs");
    const size_t n = orders.front().size();
    auto gains = [&](const char *key) {
        std::vector<double> values(n * orders.size());
        dataset(f,key,{orders.size(),n}).read(values.data(),PredType::NATIVE_DOUBLE);
        return values;
    };
    auto a = gains("history/alpha"), b = gains("history/beta");
    std::vector<double> gap, evaluations, counts, displacement;
    std::vector<epie::search::Region> regions;
    size_t offset=0;
    if(epie::exact_method()){
        gap=gains("history/relative_gap");
        evaluations=gains("history/evaluations");
        counts=gains("history/region_counts");
        displacement=gains("history/relative_displacement_sq");
        auto ds=f.openDataSet("history/regions");
        const auto dims=shape(ds);
        require(dims.size()==2 && dims[1]==10 && dims[0]>0,"Invalid search regions");
        regions.resize(dims[0]);
        ds.read(regions.data(),PredType::NATIVE_DOUBLE);
    }
    std::vector<epie::SweepHistory> history;
    for (size_t i = 0; i < sweep.size(); ++i) {
        require(sweep[i] == int(i + 1), "Invalid checkpoint history sweep");
        history.push_back({i+1,loss[i],pg[i],og[i],probe_peak[i],object_peak[i],
                           {a.begin()+i*n,a.begin()+(i+1)*n}, {b.begin()+i*n,b.begin()+(i+1)*n}});
        if(epie::exact_method()){
            history.back().relative_gap.assign(gap.begin()+i*n,gap.begin()+(i+1)*n);
            history.back().displacement_sq.assign(displacement.begin()+i*n,displacement.begin()+(i+1)*n);
            history.back().evaluations.assign(evaluations.begin()+i*n,evaluations.begin()+(i+1)*n);
            for(size_t j=i*n;j<(i+1)*n;++j) {
                const double count=counts[j];
                require(count>=1 && count<=regions.size()-offset && count==std::floor(count),
                        "Invalid search region count");
                history.back().regions.emplace_back(regions.begin()+offset,regions.begin()+offset+size_t(count));
                offset+=size_t(count);
            }
        }
    }
    require(offset==regions.size(),"Excess search regions");
    return history;
}

epie::FftwWisdom read_fftw_wisdom(const Path &path) {
    H5File f(path.string(), H5F_ACC_RDONLY);
    require(f.nameExists("fftw"), "No FFTW wisdom in checkpoint: " + path.string());
    auto read_text = [&](const char *key) {
        auto ds = dataset(f, key, {});
        std::string value;
        ds.read(value, ds.getStrType());
        return value;
    };
    return {read_text("fftw/wisdom"), scalar<int>(f, "fftw/threads", PredType::NATIVE_INT),
            read_text("fftw/version")};
}

std::map<std::string, Orders> read_scan_orders(const Path &path) {
    H5File f(path.string(), H5F_ACC_RDONLY);
    std::map<std::string, Orders> schedules;
    for (hsize_t i = 0; i < f.getNumObjs(); ++i) {
        auto name = f.getObjnameByIdx(i);
        schedules.emplace(name, read_orders(f.openDataSet(name)));
    }
    require(!schedules.empty(), "Empty scan-order file");
    return schedules;
}

bool result_exists(const Path &path, const epie::Parameters &settings, const Orders &orders, bool is_history) {
    if (!std::filesystem::exists(path)) return false;
    H5File f(path.string(), H5F_ACC_RDONLY);
    const int rule = scalar<int>(f,"parameters/exact",PredType::NATIVE_INT);
    if(epie::exact_method())
        require(f.nameExists("parameters/minimum_relative_displacement") &&
                scalar<double>(f,"parameters/minimum_relative_displacement",PredType::NATIVE_DOUBLE)==1 &&
                f.nameExists("parameters/search_diameter_tolerance") &&
                scalar<double>(f,"parameters/search_diameter_tolerance",PredType::NATIVE_DOUBLE)==epie::search::diameter_tolerance &&
                f.nameExists("parameters/amplitude_gap_tolerance") &&
                scalar<double>(f,"parameters/amplitude_gap_tolerance",PredType::NATIVE_DOUBLE)==epie::search::relative_tolerance,
                "Wrong objective or tolerance: "+path.string());
    require(rule == int(epie::exact_method()), "Checkpoint step rule differs: " + path.string());
    require(scalar<int>(f,"parameters/sweeps",PredType::NATIVE_INT) == int(orders.size()) &&
            (rule || (scalar<double>(f,"parameters/alpha",PredType::NATIVE_DOUBLE) == settings.alpha &&
                      scalar<double>(f,"parameters/beta",PredType::NATIVE_DOUBLE) == settings.beta)) &&
            read_orders(f.openDataSet("parameters/scan_orders")) == orders,
            "Conflicting result: " + path.string());
    if (is_history) {
        for (const char *key : {"history/sweep", "history/loss", "history/probe_gradient_norm", "history/object_gradient_norm"})
            dataset(f, key, {orders.size()});
        dataset(f, "history/probe_max_abs", {orders.size()});
        dataset(f, "history/object_max_abs", {orders.size()});
        if(epie::exact_method()) {
            for (const auto *name : {"history/relative_gap","history/evaluations","history/relative_displacement_sq","history/region_counts"})
                dataset(f,name,{orders.size(),orders.front().size()});
            auto dims=shape(f.openDataSet("history/regions"));
            require(dims.size()==2 && dims[1]==10 && dims[0]>=orders.size()*orders.front().size(),
                    "Invalid search cover");
        }
        for (const auto *name : {"history/alpha","history/beta"})
            dataset(f,name,{orders.size(),orders.front().size()});
    } else {
        require(shape(f.openDataSet("obj")).size() == 2 && shape(f.openDataSet("probe")).size() == 2,
                "Invalid fields in " + path.string());
    }
    return true;
}

template<class Write>
static void save_run(const Path &path, const epie::Parameters &settings, const Orders &orders, bool is_history, Write write) {
    std::filesystem::create_directories(path.parent_path());
    auto tmp = path.string() + ".tmp." + std::to_string(getpid());
    try {
        {
            H5File f(tmp, H5F_ACC_TRUNC);
            auto params = f.createGroup("parameters");
            int sweeps = int(orders.size());
            DataSpace scalar_space(H5S_SCALAR);
            const int exact = epie::exact_method();
            params.createDataSet("exact", PredType::NATIVE_INT, scalar_space).write(&exact, PredType::NATIVE_INT);
            auto parameter=[&](const char *name, double v) {
                params.createDataSet(name,PredType::NATIVE_DOUBLE,scalar_space).write(&v,PredType::NATIVE_DOUBLE);
            };
            if(exact) {
                parameter("minimum_relative_displacement",1);
                parameter("amplitude_gap_tolerance",epie::search::relative_tolerance);
                parameter("search_diameter_tolerance",epie::search::diameter_tolerance);
            } else {
                parameter("alpha",settings.alpha);
                parameter("beta",settings.beta);
            }
            params.createDataSet("sweeps", PredType::NATIVE_INT, scalar_space).write(&sweeps, PredType::NATIVE_INT);
            std::vector<int> flat;
            for (const auto &row : orders) flat.insert(flat.end(), row.begin(), row.end());
            hsize_t dims[]{orders.size(), orders.front().size()};
            params.createDataSet("scan_orders", PredType::NATIVE_INT, DataSpace(2, dims)).write(flat.data(), PredType::NATIVE_INT);
            write(f);
            f.flush(H5F_SCOPE_LOCAL);
        }
        // Publish a complete file without replacing a concurrent writer's result.
        std::error_code ec;
        std::filesystem::create_hard_link(tmp, path, ec);
        if (ec && (ec != std::errc::file_exists || !result_exists(path, settings, orders, is_history)))
            throw std::system_error(ec, path.string());
    } catch (...) {
        std::filesystem::remove(tmp);
        throw;
    }
    std::filesystem::remove(tmp);
}

void save_result(const Path &path, const epie::Parameters &settings, const Orders &orders,
                 const epie::Field &object, const epie::Field &probe, const epie::FftwWisdom &wisdom) {
    save_run(path, settings, orders, false, [&](H5File &file) {
        write_field(file, "obj", object);
        write_field(file, "probe", probe);
        auto group = file.createGroup("fftw");
        DataSpace space(H5S_SCALAR);
        StrType text(PredType::C_S1, H5T_VARIABLE);
        group.createDataSet("wisdom", text, space).write(wisdom.text, text);
        group.createDataSet("version", text, space).write(wisdom.version, text);
        group.createDataSet("threads", PredType::NATIVE_INT, space).write(&wisdom.threads, PredType::NATIVE_INT);
    });
}

void save_history(const Path &path, const epie::Parameters &settings, const Orders &orders,
                  std::span<const epie::SweepHistory> history) {
    require(history.size() == orders.size(), "Expected one history entry per sweep");
    std::vector<int> sweep;
    std::vector<double> loss, probe_norm, object_norm, probe_peak, object_peak;
    std::vector<double> alpha, beta, gap, evaluations, counts, displacement;
    std::vector<epie::search::Region> regions;
    const size_t frames = orders.front().size();
    for (const auto &row : history) {
        require(row.sweep == sweep.size()+1 && std::isfinite(row.loss) &&
                std::isfinite(row.probe_gradient_norm) && std::isfinite(row.object_gradient_norm),
                "Invalid history entry");
        require(row.alpha.size()==frames && row.beta.size()==frames,"Incomplete per-frame gains");
        if(epie::exact_method()){
            require(row.relative_gap.size()==frames && row.evaluations.size()==frames && row.displacement_sq.size()==frames && row.regions.size()==frames,"Missing search diagnostics");
            for(size_t k=0;k<frames;++k) {
                require(row.relative_gap[k]>=0 && row.relative_gap[k]<=epie::search::relative_tolerance &&
                        row.evaluations[k]>=1 && row.evaluations[k]<=epie::search::evaluation_limit,"Invalid search diagnostics");
                gap.push_back(row.relative_gap[k]);
                evaluations.push_back(row.evaluations[k]);
                require(std::isfinite(row.displacement_sq[k]) && row.displacement_sq[k]>=0,"Invalid displacement");
                displacement.push_back(row.displacement_sq[k]);
                const auto &cover=row.regions[k];
                require(!cover.empty(),"Missing search regions");
                counts.push_back(cover.size());
                for(const auto &r:cover) {
                    require(std::all_of(r.begin(),r.end(),[](double x){return std::isfinite(x);}) &&
                            r[1]>=r[0] && r[3]>=r[2] &&
                            std::hypot(r[1]-r[0],r[3]-r[2])<=epie::search::diameter_tolerance,
                            "Invalid search rectangle");
                    regions.push_back(r);
                }
            }
        }
        for (size_t k=0;k<frames;++k) {
            const double a=row.alpha[k], b=row.beta[k];
            require(a>=0 && std::isfinite(a) && b>=0 && std::isfinite(b) &&
                    (epie::exact_method() || (a==settings.alpha && b==settings.beta)), "Invalid gain");
            alpha.push_back(a);
            beta.push_back(b);
        }
        sweep.push_back(int(row.sweep));
        loss.push_back(row.loss);
        probe_norm.push_back(row.probe_gradient_norm);
        object_norm.push_back(row.object_gradient_norm);
        require(std::isfinite(row.probe_max_abs) && row.probe_max_abs >= 0 &&
                 std::isfinite(row.object_max_abs) && row.object_max_abs >= 0,
                "Invalid history peak amplitudes");
        probe_peak.push_back(row.probe_max_abs);
        object_peak.push_back(row.object_max_abs);
    }
    save_run(path, settings, orders, true, [&](H5File &file) {
        auto group = file.createGroup("history");
        hsize_t n = history.size();
        DataSpace space(1, &n);
        group.createDataSet("sweep", PredType::NATIVE_INT, space).write(sweep.data(), PredType::NATIVE_INT);
        auto write = [&](const char *key, const std::vector<double> &values) {
            group.createDataSet(key, PredType::NATIVE_DOUBLE, space).write(values.data(), PredType::NATIVE_DOUBLE);
        };
        write("loss", loss);
        write("probe_gradient_norm", probe_norm);
        write("object_gradient_norm", object_norm);
        write("probe_max_abs", probe_peak);
        write("object_max_abs", object_peak);
        hsize_t shape[]{n,frames};
        if(epie::exact_method()) {
            auto per_frame=[&](const char *name, const std::vector<double> &v) {
                group.createDataSet(name,PredType::NATIVE_DOUBLE,DataSpace(2,shape))
                     .write(v.data(),PredType::NATIVE_DOUBLE);
            };
            per_frame("relative_gap",gap);
            per_frame("evaluations",evaluations);
            per_frame("region_counts",counts);
            per_frame("relative_displacement_sq",displacement);
            hsize_t dims[]{regions.size(),10};
            group.createDataSet("regions",PredType::NATIVE_DOUBLE,DataSpace(2,dims))
                 .write(regions.data(),PredType::NATIVE_DOUBLE);
        }
        for (auto key : {"alpha","beta"}) {
            const auto &values = std::string_view(key)=="alpha" ? alpha : beta;
            group.createDataSet(key,PredType::NATIVE_DOUBLE,DataSpace(2,shape))
                 .write(values.data(),PredType::NATIVE_DOUBLE);
        }
    });
}
} // namespace ptycho
