#include "experiment.hpp"
#include <H5Cpp.h>
#include <sys/wait.h>
#include <unistd.h>
#include <cerrno>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <set>

namespace experiment {
namespace fs = std::filesystem;
namespace {
std::string field_name(int sweep) { return "sweep" + std::to_string(sweep) + ".h5"; }

Path previous_field(const Path &dir, int target) {
    Path parent;
    int best = 0;
    for (const auto &entry : fs::directory_iterator(dir)) {
        const auto name = entry.path().filename().string();
        if (!entry.is_regular_file() || !name.starts_with("sweep") || !name.ends_with(".h5")) continue;
        auto digits = name.substr(5,name.size()-8);
        if (digits.empty() || digits.find_first_not_of("0123456789") != std::string::npos) continue;
        int sweep = std::stoi(digits);
        if (sweep > best && sweep < target) { best = sweep; parent = entry.path(); }
    }
    return parent;
}

void trajectory(const Path &project, const Record &run, const Batch &batch, const ptycho::Measurements &m) {
    Lock lock(run.directory);
    const auto metrics_file = run.directory / "metrics.json";
    auto errors = fs::exists(metrics_file) ? read_json(metrics_file) : Json::object();
    if (!errors.is_object()) throw std::runtime_error("Invalid metrics: " + metrics_file.string());
    for (int sweep : batch.checkpoints) {
        auto name = field_name(sweep);
        auto field = run.directory / name;
        if (errors.contains(name)) {
            if (!fs::is_regular_file(field) || !fs::is_regular_file(run.directory/("history_"+name)) || !errors.at(name).is_number() || errors.at(name).get<double>() < 0)
                throw std::runtime_error("Invalid cached metric for " + field.string());
            continue;
        }
        ptycho::Orders orders;
        if (run.config.order == "acquisition") {
            const auto dir = project / "datasets" / run.config.dataset / run.config.window;
            const auto frames = read_json(dir / "metadata.json").at("intensity_shape").at(0).get<int>();
            if (frames < 1) throw std::runtime_error("Invalid frame count in " + dir.string());
            std::vector<int> row(frames);
            std::iota(row.begin(),row.end(),0);
            orders.assign(sweep,row);
        } else {
            auto schedules = ptycho::read_scan_orders(project / batch.orders_file);
            orders = schedules.at(run.config.order);
            if (orders.size() < static_cast<size_t>(sweep))
                throw std::runtime_error("Saved scan order is shorter than the requested checkpoint");
            orders.resize(sweep);
        }
        Options options{.project=project, .output=run.directory, .fft_threads=batch.fft_threads,
                        .report_error=true, .shared=&m};
        if (!fs::exists(field)) {
            options.resume = previous_field(run.directory,sweep);
            if (!options.resume.empty() && !H5::H5File(options.resume.string(),H5F_ACC_RDONLY).nameExists("fftw")) {
                options.allow_new_plan = true;
                write_json(run.directory / ("sweep"+std::to_string(sweep)+"_plan.json"),
                    {{"parent",options.resume.filename().string()},{"new_plan",true},{"threads",batch.fft_threads}});
            }
        }
        const auto error = reconstruct(options,run.config,orders).error.value();
        if (!std::isfinite(error) || error < 0) throw std::runtime_error("Invalid amplitude error: " + field.string());
        errors[name] = error;
        write_json(metrics_file,errors);
    }
}

// Each child owns its FFTW plans and HDF5 handles. Only the parent writes shared indexes.
void execute(const Path &project, const std::vector<Record> &runs, const Batch &batch) {
    // Read once before fork. All workers share the read-only data via copy-on-write.
    const auto &cfg = runs.front().config;
    for (const auto &r : runs)
        if (r.config.dataset != cfg.dataset || r.config.window != cfg.window)
            throw std::runtime_error("Shared batch requires one measurement grid");
    const auto measurements = ptycho::read_measurements(project/"datasets"/cfg.dataset/cfg.window/"measurements.h5");
    std::map<pid_t,int> active;
    size_t next = 0;
    std::string failure;
    while (next < runs.size() || !active.empty()) {
        while (failure.empty() && next < runs.size() && active.size() < static_cast<size_t>(batch.workers)) {
            const auto &run = runs[next++];
            std::cout.flush();
            const auto pid = ::fork();
            if (pid < 0) {
                failure = std::system_error(errno,std::generic_category(),"fork").what();
                break;
            }
            if (pid == 0) {
                try { trajectory(project,run,batch,measurements); ::_exit(0); }
                catch (const H5::Exception &e) { std::cerr << run.directory << ": " << e.getDetailMsg() << std::endl; }
                catch (const std::exception &e) { std::cerr << run.directory << ": " << e.what() << std::endl; }
                ::_exit(1);
            }
            active.emplace(pid,run.id);
        }
        if (active.empty()) break;
        int status = 0;
        auto pid = ::waitpid(-1,&status,0);
        if (pid < 0) {
            if (errno == EINTR) continue;
            throw std::system_error(errno,std::generic_category(),"waitpid");
        }
        if (!WIFEXITED(status) || WEXITSTATUS(status) != 0)
            failure = "Experiment failed for R" + std::to_string(active.at(pid));
        active.erase(pid);
        if (!failure.empty() && active.empty()) break;
    }
    if (!failure.empty()) throw std::runtime_error(failure);
}
}

int batch_main(int argc, char **argv) {
    Path project = ".", output;
    bool plan = false;
    std::optional<int> through;
    std::optional<std::string> object;
    for (int i=2; i<argc; ++i) {
        std::string flag = argv[i];
        if (flag == "--plan") plan = true;
        else if (flag == "--root" && i+1<argc) project = argv[++i];
        else if (flag == "--results" && i+1<argc) output = argv[++i];
        else if (flag == "--object" && i+1<argc) object=argv[++i];
        else if (flag == "--through" && i+1<argc) {
            std::string value = argv[++i];
            size_t consumed = 0;
            through = std::stoi(value, &consumed);
            if (consumed != value.size() || *through < 1) throw std::runtime_error("Invalid checkpoint limit");
        } else throw std::runtime_error("Expected [--root PROJECT] [--results DIR] [--through SWEEP] [--object NAME] [--plan]");
    }
    auto batch = comparison_768();
    if (object) {
        std::erase_if(batch.configs, [&](const Config &c) { return c.object != *object; });
        if (batch.configs.empty()) throw std::runtime_error("No configured run for object: " + *object);
    }
    if (through) {
        if (std::find(batch.checkpoints.begin(), batch.checkpoints.end(), *through) == batch.checkpoints.end())
            throw std::runtime_error("Choose a checkpoint present in the configured batch");
        std::erase_if(batch.checkpoints, [&](int sweep) { return sweep > *through; });
    }
    if (batch.configs.empty() || batch.workers < 1 || batch.fft_threads < 1 ||
        batch.omp_threads < 1 || batch.checkpoints.empty() ||
        batch.checkpoints.front() < 1 || !std::is_sorted(batch.checkpoints.begin(),batch.checkpoints.end()) ||
        std::adjacent_find(batch.checkpoints.begin(),batch.checkpoints.end()) != batch.checkpoints.end())
        throw std::runtime_error("Invalid batch parameters or checkpoint sequence");
    if (plan) {
        std::cout << Json{{"configs", batch.configs}, {"checkpoints", batch.checkpoints},
                          {"workers", batch.workers}, {"default_omp_threads", batch.omp_threads},
                          {"fft_threads", batch.fft_threads}, {"exact", epie::exact_method()},
                          {"history", true}, {"orders_file", batch.orders_file.string()}}.dump(2) << '\n';
        return 0;
    }
    project = fs::absolute(project).lexically_normal();
    output = fs::absolute(output.empty() ? results_root() : output).lexically_normal();
    const auto runs = allocate(output,project,batch.configs);
    // Set a per-worker default before fork without starting an OpenMP runtime in the parent.
    if (setenv("OMP_NUM_THREADS", std::to_string(batch.omp_threads).c_str(), 0) != 0)
        throw std::runtime_error("Cannot set OpenMP worker thread count");
    execute(project,runs,batch);
    collect(output);
    std::cout << "run,dataset,object,probe";
    for (int n : batch.checkpoints) std::cout << ",sweep" << n;
    std::cout << '\n' << std::setprecision(17);
    for (const auto &r : runs) {
        const auto errors = read_json(r.directory/"metrics.json");
        std::cout << 'R' << r.id << ',' << r.config.dataset << ',' << r.config.object << ',' << r.config.probe;
        for (int n : batch.checkpoints) std::cout << ',' << errors.at(field_name(n)).get<double>();
        std::cout << '\n';
    }
    return 0;
}
}
