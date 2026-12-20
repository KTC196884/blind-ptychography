#pragma once

#include "hdf5_io.hpp"
#include <nlohmann/json.hpp>
#include <optional>

namespace experiment {
using ptycho::Path;
using Json = nlohmann::json;

struct Config {
    std::string dataset, window, object, probe;
    double alpha, beta;
    std::string order, series;
};
NLOHMANN_DEFINE_TYPE_NON_INTRUSIVE(Config, dataset, window, object, probe, alpha, beta, order, series)

struct Batch {
    std::vector<Config> configs;
    std::vector<int> checkpoints;
    int workers, fft_threads, omp_threads;
    Path orders_file = "datasets/scan_orders.h5";
};
Batch comparison_768();
int batch_main(int argc, char **argv);

struct Record {
    int id;
    Path directory;
    Config config;
};
Path results_root();
Json read_json(const Path &path);
void write_json(const Path &path, const Json &value);
std::vector<Record> allocate(const Path &root, const Path &project, const std::vector<Config> &configs);
void collect(const Path &root);

class Lock {
    int fd;
public:
    explicit Lock(const Path &directory);
    ~Lock();
    Lock(const Lock &) = delete;
    Lock &operator=(const Lock &) = delete;
};

struct Options {
    Path project, output, resume, wisdom;
    int fft_threads = 2;
    bool report_error = false, allow_new_plan = false;
    const ptycho::Measurements *shared = nullptr;
};
struct CheckpointResult {
    bool saved;
    std::optional<double> error;
};
CheckpointResult reconstruct(const Options &options, const Config &config, const ptycho::Orders &orders);
}
