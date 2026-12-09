#include "experiment.hpp"
#include <H5Cpp.h>
#include <fcntl.h>
#include <sys/file.h>
#include <unistd.h>
#include <cerrno>
#include <charconv>
#include <fstream>
#include <regex>
#include <set>

namespace experiment {
namespace fs = std::filesystem;

Path results_root() {
    if (const char *p = std::getenv("PTYCHO_RESULTS_ROOT"); p && *p) {
        std::string value(p);
        if (value.starts_with("~/") && std::getenv("HOME")) return Path(std::getenv("HOME")) / value.substr(2);
        return value;
    }
    if (const char *home = std::getenv("HOME")) {
        Path cloud = Path(home) / "Library/Mobile Documents/com~apple~CloudDocs";
        if (fs::is_directory(cloud)) return cloud / "ptychography-results";
    }
    throw std::runtime_error("Set PTYCHO_RESULTS_ROOT or pass --results DIR");
}

Lock::Lock(const Path &dir) {
    fs::create_directories(dir);
    fd = ::open((dir / ".writer.lock").c_str(), O_CREAT | O_WRONLY | O_CLOEXEC, 0600);
    if (fd < 0) throw std::system_error(errno, std::generic_category(), "Open lock: " + dir.string());
    while (::flock(fd, LOCK_EX) < 0) {
        if (errno == EINTR) continue;
        int e = errno;
        ::close(fd);
        throw std::system_error(e, std::generic_category(), "Lock: " + dir.string());
    }
}
Lock::~Lock() { ::close(fd); }

namespace {
class Staging {
public:
    Path dir;
    explicit Staging(const Path &parent) {
        auto pattern = (parent / ".stage-XXXXXX").string();
        if (!::mkdtemp(pattern.data())) throw std::system_error(errno, std::generic_category(), "mkdtemp");
        dir = pattern;
    }
    ~Staging() { std::error_code ignored; fs::remove_all(dir, ignored); }
};
void write_text(const Path &file, const std::string &text) {
    std::ofstream stream;
    stream.exceptions(std::ios::badbit | std::ios::failbit);
    stream.open(file);
    stream << text;
    stream.close();
}
}
Json read_json(const Path &file) {
    std::ifstream in(file);
    if (!in) throw std::runtime_error("Cannot open " + file.string());
    try { return Json::parse(in); }
    catch (const Json::exception &e) { throw std::runtime_error(file.string() + ": " + e.what()); }
}
void write_json(const Path &file, const Json &data) {
    Staging stage(file.parent_path());
    write_text(stage.dir / "data", data.dump(2) + "\n");
    fs::rename(stage.dir / "data", file);
}

namespace {
Json codes_for(const Path &root) {
    auto file = root / "parameters.json";
    if (fs::exists(file)) return read_json(file);
    Json objects = {{"O1","ones"},{"O2","ones_phase_uniform_pi_seed0"},{"O3","ones_phase_rms0p3_sigma8_seed0"}};
    for (int i = 0; i < 3; ++i) {
        objects["O" + std::to_string(i+4)] = "uniform_seed" + std::to_string(i);
        objects["O" + std::to_string(i+7)] = "uniform_0p5_1_seed" + std::to_string(i);
    }
    return {{"object",objects}, {"probe",{{"P0","P0"},{"P1","P0_D80_d36_z600_w50"}}},
            {"stepsize",{{"stepsize0",{0.5,0.5}},{"stepsize1",{1.,1.}}}},
            {"scan",{{"scan0","acquisition"},{"scan1","random0"},{"scan2","random1"},{"scan3","random2"}}}};
}

int suffix(const std::string &s, const std::string &prefix) {
    if (!s.starts_with(prefix)) throw std::runtime_error("Unexpected code: " + s);
    int n = -1;
    const char *end = s.data()+s.size();
    auto [pos, err] = std::from_chars(s.data()+prefix.size(),end,n);
    if (err != std::errc{} || pos != end || n < 0 || prefix+std::to_string(n) != s)
        throw std::runtime_error("Invalid numeric code: " + s);
    return n;
}

std::string code(Json &table, const std::string &prefix, const Json &value, bool add) {
    std::string found;
    int largest = -1;
    for (const auto &[k,v] : table.items()) {
        largest = std::max(largest, suffix(k,prefix));
        if (v == value) {
            if (!found.empty()) throw std::runtime_error("Duplicate parameter code: " + k);
            found = k;
        }
    }
    if (!found.empty()) return found;
    if (!add) throw std::runtime_error("Missing parameter code for " + value.dump());
    auto key = prefix + std::to_string(largest + 1);
    table[key] = value;
    return key;
}

Path run_path(const Config &c, Json &codes, bool add) {
    static const std::regex valid("[A-Za-z0-9][A-Za-z0-9_.-]*");
    for (const auto *v : {&c.dataset,&c.window,&c.object,&c.probe,&c.order,&c.series})
        if (!std::regex_match(*v,valid)) throw std::runtime_error("Invalid configuration component: " + *v);
    return Path(c.dataset + "_" + c.window) / code(codes.at("object"),"O",c.object,add)
        / code(codes.at("probe"),"P",c.probe,add) / code(codes.at("stepsize"),"stepsize",{c.alpha,c.beta},add)
        / code(codes.at("scan"),"scan",c.order,add) / c.series;
}

std::map<int,Record> entries(const Path &root, Json &codes) {
    std::map<int,Record> result;
    for (fs::recursive_directory_iterator it(root), end; it != end; ++it) {
        const Path file = it->path();
        if (it->is_directory() && (file.filename().string().starts_with(".") || it.depth() >= 6)) {
            it.disable_recursion_pending();
            continue;
        }
        if (file.filename() != "run.json" || !it->is_regular_file()) continue;
        const auto doc = read_json(file);
        Record rec{suffix(doc.at("run_id").get<std::string>(),"R"),file.parent_path(),doc.at("configuration").get<Config>()};
        if (rec.id == 0 || root / run_path(rec.config,codes,false) != rec.directory ||
            !result.emplace(rec.id,rec).second) throw std::runtime_error("Conflicting run: " + file.string());
    }
    return result;
}

Json input_manifest(const Config &cfg, const Path &project) {
    const Path dir = Path("datasets") / cfg.dataset / cfg.window;
    auto probe_dir = cfg.dataset == "cameraman" && cfg.probe == "P0_D80_d36_z600_w50"
        ? Path("datasets/9880") / cfg.window : dir;
    const auto meta = read_json(project / dir / "metadata.json");
    const auto pm = probe_dir == dir ? meta : read_json(project / probe_dir / "metadata.json");
    auto inputs = meta.value("object_initializations",Json::object());
    return {{"measurements",{{"file",(dir/"measurements.h5").string()},{"sha256",meta.value("measurements_sha256",Json(nullptr))}}},
            {"object",{{"file",(dir/"objects.h5").string()},{"key","O0_"+cfg.object},{"sha256",meta.value("objects_sha256",Json(nullptr))},
                       {"initialization",inputs.value(cfg.object,Json(nullptr))}}},
            {"probe",{{"file",(probe_dir/"probes.h5").string()},{"key",cfg.probe},{"sha256",pm.value("probes_sha256",Json(nullptr))}}}};
}
}

std::vector<Record> allocate(const Path &root, const Path &project, const std::vector<Config> &configs) {
    Lock lock(root);
    auto codes = codes_for(root);
    auto registered = entries(root,codes);
    std::map<Path,Record> known;
    for (const auto &[id,rec] : registered) known.emplace(rec.directory,rec);
    int number = registered.empty() ? 0 : registered.rbegin()->first;
    std::vector<Record> selected;
    for (const auto &c : configs) {
        auto before = codes;
        auto dir = root / run_path(c,codes,true);
        if (!known.contains(dir)) {
            if (fs::exists(dir)) throw std::runtime_error("Occupied run directory: " + dir.string());
            if (before != codes || !fs::exists(root/"parameters.json")) write_json(root/"parameters.json",codes);
            Record rec{++number,dir,c};
            const std::string revision = PTYCHO_GIT_REVISION;
            Json doc = {{"run_id","R"+std::to_string(number)},{"configuration",c},{"method","ePIE"},
                        {"git_revision",revision.empty() ? Json(nullptr) : Json(revision)},{"inputs",input_manifest(c,project)}};
            fs::create_directories(dir.parent_path());
            Staging stage(dir.parent_path());
            auto ready = stage.dir/"run";
            fs::create_directory(ready);
            write_text(ready/"run.json",doc.dump(2)+"\n");
            fs::rename(ready,dir);
            known.emplace(dir,rec);
        }
        selected.push_back(known.at(dir));
    }
    return selected;
}

void collect(const Path &root) {
    Lock lock(root);
    auto codes = codes_for(root);
    auto records = entries(root,codes);
    Staging stage(root);
    std::ofstream table;
    table.exceptions(std::ios::badbit | std::ios::failbit);
    table.open(stage.dir/"runs.csv");
    table << "run_id,series,dataset,window,object,probe,alpha,beta,order,field_checkpoints,run_path\r\n";
    {
        H5::H5File index((stage.dir/"metrics.h5").string(),H5F_ACC_TRUNC);
        H5::DataSpace scalar(H5S_SCALAR);
        H5::StrType text(H5::PredType::C_S1,H5T_VARIABLE);
        text.setCset(H5T_CSET_UTF8);
        const std::regex checkpoint("sweep[1-9][0-9]*\\.h5");
        for (const auto &[id,run] : records) {
            const auto &c = run.config;
            auto rid = "R"+std::to_string(id);
            auto relative = run.directory.lexically_relative(root).generic_string();
            // A worker publishes its field before its metric. Snapshot metrics first so that
            // concurrent checkpoint completion cannot introduce a reference missing from fields.
            const auto file = run.directory/"metrics.json";
            auto metrics = fs::exists(file) ? read_json(file) : Json::object();
            if (!metrics.is_object()) throw std::runtime_error("Invalid metrics: " + file.string());
            std::set<std::string> fields;
            for (const auto &f : fs::directory_iterator(run.directory))
                if (f.is_regular_file() && std::regex_match(f.path().filename().string(),checkpoint))
                    fields.insert(f.path().filename().string());
            table << rid << ',' << c.series << ',' << c.dataset << ',' << c.window << ',' << c.object << ',' << c.probe
                  << ',' << Json(c.alpha).dump() << ',' << Json(c.beta).dump() << ',' << c.order << ',';
            for (auto it=fields.begin(); it!=fields.end(); ++it) table << (it==fields.begin() ? "" : " ") << *it;
            table << ',' << relative << "\r\n";
            if (metrics.empty()) continue;
            auto group = index.createGroup(rid);
            for (const auto &[name,value] : metrics.items()) {
                double error = value.get<double>();
                if (!fields.contains(name) || !std::isfinite(error) || error<0)
                    throw std::runtime_error("Invalid metric: " + (run.directory/name).string());
                auto item = group.createGroup(Path(name).stem().string()).createDataSet(
                    "relative_amplitude_error",H5::PredType::NATIVE_DOUBLE,scalar);
                item.write(&error,H5::PredType::NATIVE_DOUBLE);
                auto path = relative+"/"+name;
                item.createAttribute("checkpoint",text,scalar).write(text,path);
            }
        }
    }
    table.close();
    fs::rename(stage.dir/"metrics.h5",root/"metrics.h5");
    fs::rename(stage.dir/"runs.csv",root/"runs.csv");
}
}
