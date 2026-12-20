#pragma once
#include "epie.hpp"
#include <memory>
#include <filesystem>
#include <map>
#include <string>

namespace ptycho {
using Path = std::filesystem::path;
using Orders = std::vector<std::vector<int>>;

struct Measurements {
    int height, width;
    std::array<int, 2> beam_center_yx;
    std::vector<epie::Position> positions;
    std::vector<double> amplitudes;
    std::unique_ptr<bool[]> mask;
    size_t mask_size;
};

Measurements read_measurements(const Path &file);
epie::Field read_field(const Path &file, const std::string &key);
Orders read_checkpoint_orders(const Path &file);
std::vector<epie::SweepHistory> read_history(const Path &file, const epie::Parameters &settings, const Orders &orders);
epie::FftwWisdom read_fftw_wisdom(const Path &file);
std::map<std::string, Orders> read_scan_orders(const Path &file);
bool result_exists(const Path &file, const epie::Parameters &settings, const Orders &orders, bool is_history = false);
void save_history(const Path &file, const epie::Parameters &settings, const Orders &orders,
                  std::span<const epie::SweepHistory> history);
void save_result(const Path &file, const epie::Parameters &settings, const Orders &orders,
                 const epie::Field &object, const epie::Field &probe, const epie::FftwWisdom &wisdom);
}
