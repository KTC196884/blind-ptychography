#include "experiment.hpp"
#include <H5Cpp.h>
#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>
#include <cerrno>
#include <charconv>
#include <fstream>
#include <regex>
#include <set>
#include <sstream>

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
    Json objects = {{"O1","ones"}};
    for (int i = 0; i < 3; ++i) {
        objects["O" + std::to_string(i+2)] = "uniform_seed" + std::to_string(i);
    }
    return {{"object",objects}, {"probe",{{"P0","P0"},{"P1","P0_D80_d36_z600_w50"}}},
            {"stepsize",{{"stepsize0",{0.5,0.5}},{"stepsize1",{1.,1.}},{"stepsize2",{2.,2.}}}},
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

std::string code(Json &codes, const std::string &category, const std::string &prefix, const Json &value, bool add) {
    auto &table = codes.at(category);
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
    const auto floors = codes.value("allocation_floor", Json::object());
    const int next = std::max(largest + 1, floors.value(category, 0));
    auto key = prefix + std::to_string(next);
    table[key] = value;
    return key;
}

Path run_path(const Config &c, Json &codes, bool add) {
    static const std::regex valid("[A-Za-z0-9][A-Za-z0-9_.-]*");
    for (const auto *v : {&c.dataset,&c.window,&c.object,&c.probe,&c.order,&c.series})
        if (!std::regex_match(*v,valid)) throw std::runtime_error("Invalid configuration component: " + *v);
    return Path(c.dataset + "_" + c.window) / code(codes,"object","O",c.object,add)
        / code(codes,"probe","P",c.probe,add) / code(codes,"stepsize","stepsize",{c.alpha,c.beta},add)
        / code(codes,"scan","scan",c.order,add) / c.series;
}

// iCloud exposes names, logical sizes and modification times before downloading file contents.
// Only reuse a published index for evicted files which predate that index. Local sources
// (including edited and newly allocated descriptors) are always validated directly.
bool indexed_placeholder(const Path &file, const Path &index) {
#ifdef SF_DATALESS
    struct stat source{}, snapshot{};
    return ::stat(file.c_str(), &source) == 0 && source.st_size > 0 &&
           (source.st_flags & SF_DATALESS) && ::stat(index.c_str(), &snapshot) == 0 &&
           snapshot.st_size > 0 && fs::last_write_time(file) < fs::last_write_time(index);
#else
    (void)file;
    (void)index;
    return false;
#endif
}

std::map<Path,Record> indexed_records(const Path &root, Json &codes) {
    std::ifstream table(root / "runs.csv");
    std::string line;
    std::getline(table, line);
    if (line.ends_with('\r')) line.pop_back();
    if (line != "run_id,series,dataset,window,object,probe,alpha,beta,order,field_checkpoints,run_path")
        throw std::runtime_error("Unexpected runs.csv columns");
    std::map<Path,Record> records;
    std::set<int> ids;
    while (std::getline(table, line)) {
        if (line.ends_with('\r')) line.pop_back();
        std::array<std::string,11> values;
        std::istringstream row(line);
        for (auto &v : values)
            if (!std::getline(row, v, ',')) throw std::runtime_error("Invalid runs.csv row");
        if (row.peek()!=std::char_traits<char>::eof()) throw std::runtime_error("Extra runs.csv columns");
        auto gain = [](const std::string &s) {
            size_t used = 0;
            double x = std::stod(s, &used);
            if (used != s.size() || !std::isfinite(x)) throw std::runtime_error("Invalid indexed gain");
            return x;
        };
        Config c{values[2],values[3],values[4],values[5],gain(values[6]),gain(values[7]),values[8],values[1]};
        const auto id = suffix(values[0], "R");
        const auto rel = run_path(c, codes, false);
        if (id == 0 || rel.generic_string() != values[10] || !ids.insert(id).second ||
            !records.emplace(root / rel, Record{id, root / rel, c}).second)
            throw std::runtime_error("Conflicting indexed run: " + values[0]);
    }
    if (table.bad()) throw std::runtime_error("Could not read runs.csv");
    return records;
}

std::map<int,Record> entries(const Path &root, Json &codes) {
    std::map<int,Record> result;
    std::optional<std::map<Path,Record>> snapshot;
    const auto index = root / "runs.csv";
    for (fs::recursive_directory_iterator it(root), end; it != end; ++it) {
        const Path file = it->path();
        if (it->is_directory() && (file.filename().string().starts_with(".") || it.depth() >= 6)) {
            it.disable_recursion_pending();
            continue;
        }
        if (file.filename() != "run.json" || !it->is_regular_file()) continue;
        const auto directory = file.parent_path();
        if (indexed_placeholder(file, index)) {
            if (!snapshot) {
                try { snapshot = indexed_records(root,codes); }
                catch (const std::exception &) { snapshot.emplace(); } // authoritative descriptor fallback
            }
            if (auto r = snapshot->find(directory); r != snapshot->end()) {
                if (!result.emplace(r->second.id,r->second).second)
                    throw std::runtime_error("Conflicting run: " + file.string());
                continue;
            }
        }
        const auto doc = read_json(file);
        Record rec{suffix(doc.at("run_id").get<std::string>(),"R"),directory,doc.at("configuration").get<Config>()};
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
            Json doc = {{"run_id","R"+std::to_string(number)},{"configuration",c},{"method",epie::exact_method() ? "ePIE-exact-amplitude" : "ePIE"},
                        {"git_revision",revision.empty() ? Json(nullptr) : Json(revision)},{"inputs",input_manifest(c,project)}};
            if (epie::exact_method()) doc["gain_semantics"] = "nonnegative adaptive search with minimum relative displacement, history/alpha scales probe and history/beta scales object, see history/regions";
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

namespace {
std::optional<Json> indexed_metrics(const Path &index_file, const std::string &run_id,
                                    const std::string &relative, const std::set<std::string> &fields) {
    H5::H5File index(index_file.string(), H5F_ACC_RDONLY);
    if (!index.nameExists(run_id)) return std::nullopt;
    auto group = index.openGroup(run_id);
    if (group.getNumObjs() != fields.size()) return std::nullopt;
    Json metrics = Json::object();
    for (const auto &name : fields) {
        auto sweep = Path(name).stem().string();
        if (!group.nameExists(sweep)) return std::nullopt;
        auto item_group = group.openGroup(sweep);
        if (!item_group.nameExists("relative_amplitude_error")) return std::nullopt;
        auto item = item_group.openDataSet("relative_amplitude_error");
        if (item.getSpace().getSimpleExtentType() != H5S_SCALAR || !item.attrExists("checkpoint")) return std::nullopt;
        auto attr = item.openAttribute("checkpoint");
        if (attr.getSpace().getSimpleExtentType()!=H5S_SCALAR || attr.getTypeClass()!=H5T_STRING)
            return std::nullopt;
        std::string checkpoint;
        attr.read(attr.getStrType(),checkpoint);
        if (checkpoint != relative+"/"+name) return std::nullopt;
        double value;
        item.read(&value,H5::PredType::NATIVE_DOUBLE);
        if (!std::isfinite(value) || value<0) return std::nullopt;
        metrics[name] = value;
    }
    return metrics;
}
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
            const auto older_index = root/"metrics.h5";
            const bool evicted = indexed_placeholder(file,older_index);
            auto metrics = !evicted && fs::exists(file) ? read_json(file) : Json::object();
            std::set<std::string> fields;
            for (const auto &f : fs::directory_iterator(run.directory))
                if (f.is_regular_file() && std::regex_match(f.path().filename().string(),checkpoint))
                    fields.insert(f.path().filename().string());
            for (const auto &name : fields)
                if (!fs::is_regular_file(run.directory/("history_"+name)))
                    throw std::runtime_error("Field without history: "+(run.directory/name).string());
            if (evicted) {
                std::optional<Json> stored;
                try { stored = indexed_metrics(older_index,rid,relative,fields); }
                catch (const H5::Exception &) {} // a missing or damaged index can be regenerated from JSON
                metrics = stored ? *stored : read_json(file);
                // A worker can publish a new field before its metric. If we had to
                // hydrate a changing JSON, refresh the field snapshot before checking it.
                if (!stored)
                    for (const auto &f : fs::directory_iterator(run.directory))
                        if (f.is_regular_file() && std::regex_match(f.path().filename().string(),checkpoint))
                            fields.insert(f.path().filename().string());
            }
            if (!metrics.is_object()) throw std::runtime_error("Invalid metrics: " + file.string());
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
