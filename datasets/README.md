# Ptychography datasets

[Measured-scan demo](measured_scan_demo.ipynb) 可選 `9394` 或 `9880`，用五張 raw frames 核對 intensity、mask 與 beam center，並顯示 initial fields 和 scan coverage。讀取 raw HDF5 需安裝 [preparation dependencies](9394/requirements-preparation.txt)。[Cameraman demo](cameraman/demo.ipynb) 顯示模擬資料與 ground truth。

Dataset 準備、展示用 notebooks 和 tests 沿用 Python 環境及 repo 根目錄的 `requirements.txt`。若 768 inputs 缺少 random-phase objects，可在 repo 根目錄執行 `python -m datasets.prepare_phase_object`。還原時由 [C++ 實驗設定](../experiments/acquisition_768.cpp) 選取已準備的 HDF5 keys。

Inputs 使用本機的 `datasets/<dataset>/<window>/`。Results 使用 dataset 和 window 合併的第一層，例如 `9880_768`。目錄編號如 `O2`、`P1` 對應原始 HDF5 keys，實際生成方法見下表。[Results 命名與編號](../README.md#results)

---

## Detector geometry

每個 dataset 的 `full/`、`768/`、`448/` 各有 `measurements.h5`、`objects.h5`、`probes.h5` 和 `metadata.json`。兩個實測 scans 各有 287 張 $1065\times1030$ frames，嵌入 $1080\times1050$ full grid 的位置為 $(6,10)$。有效零計數保留；padding、detector gaps 及無效計數由 `valid_mask` 排除。所有 frames 共用同一個 intensity divisor，取自 full frames 有效總計數的中位數。

| Scan | Detector distance (m) | Full beam center (y, x) | Full sample pitch (y, x), nm | Full object shape |
|---|---:|---|---|---|
| [9394](9394/full/metadata.json) | 2.0540 | (765, 463) | (3.50931, 3.60958) | 1514 × 1469 |
| [9880](9880/full/metadata.json) | 2.0410 | (257, 357) | (3.48710, 3.58673) | 1946 × 1887 |

每個 window 使用自己的 beam center、fractional scan positions 與 FFT grid。沿軸 $a$ 的 sample pitch 為 $s_a=\lambda L/(N_a p_a)$，其中 $p_a=75$ µm、$\lambda=0.13839066$ nm。縮小 detector window 時，sample pitch 增大，probe FOV $N_a s_a$ 固定。有效 pixels 上的預測使用 unitary FFT，零頻對齊該 window 的 beam center。Object 各軸的長度為 probe 長度加上以 pixels 表示的 scan 跨距（無條件進位），兩端各留 4 px。Positions 以 (row, column) 記錄 patch 左上角；motor 軸向與單位採用 manifest 的未校準假設。

---

## Initial probe

兩組 initial probes 均從 `Zoneplate_9keV_100um.mat` 的 complex pupil 出發，以 Fresnel propagation 傳到 sample plane，再取樣到各 scan 的 full grid。9394 沿用 9880 的光學模型。Probe amplitude 依該 scan 的有效量測能量縮放。448 和 768 各自從 full probe 的 detector Fourier coefficients 截取相應 window，再做 inverse transform。

| HDF5 key | Pupil illumination | Outer diameter / central stop | Model defocus |
|---|---|---|---|
| `P0` | Uniform | 100 / 30.2 µm | +550.47 µm |
| `P0_D80_d36_z600_w50` | Gaussian amplitude $\exp(-r^2/w^2)$，$w=50$ µm | 80 / 36 µm | +600 µm |

`P0` 的設計值為 $f_0=43$ mm、$\Delta z_0=586$ µm、$\lambda_0=0.130$ nm。兩個距離都乘上 $\lambda_0/\lambda$，得到模型焦距 40.393 mm 和表中的 defocus。實際 sample defocus 仍待校準。[Optical initializer](zoneplate_initialization.py) · [Gaussian pupil model](zoneplate_probes.py)

---

## Initial object

| HDF5 key | 生成方式 | Window |
|---|---|---|
| `O0_ones` | $O_0=1+0i$，amplitude 1、phase 0 | 全部 |
| `O0_uniform_seed{0,1,2}` | NumPy 依 seed 在 full grid 獨立取實數 Uniform $[0,1)$；其他 windows 依實體 pixel pitch 映射至 full grid 取樣 | 全部 |
| `O0_uniform_0p5_1_seed{0,1,2}` | 依各 seed 用 C++ `mt19937_64` 按 row-major 順序直接取實數 Uniform $[0.5,1)$ | 448 |
| `O0_ones_phase_uniform_pi_seed0` | $O_0=\exp(i\phi)$；NumPy PCG64、seed 0，在 native grid 逐 pixel 獨立取 $\phi\sim\mathrm{Uniform}[-\pi,\pi)$ | 768 |
| `O0_ones_phase_rms0p3_sigma8_seed0` | $O_0=\exp(i\phi)$；PCG64、seed 0 生成 standard normal white noise，以 Gaussian $\sigma=8$ px 平滑（reflect、truncate 4）；扣除中央 $256\times256$ px 擬合的 phase plane，再將該區 RMS 縮放到 0.3 rad | 768 |

各 window 的 manifest 列出實際可用 keys 和來源。[Uniform object generator](prepare_uniform_object.py) · [Random-phase object generator](prepare_phase_object.py)

---

## Cameraman ground truth

Cameraman 使用 9880 的 scan geometry。將 `object_source.h5` 的 complex image 以 bilinear interpolation 映射到 full object grid，以 Gaussian-illuminated zone plate 產生 true probe，再從各位置的 exit wave 生成 noiseless diffraction intensity。Full ground truth 存在 `cameraman/full/truth.h5`，448 和 768 的 measurements 由 full detector 裁切。重建使用的 original initial probe 來自 9880，Gaussian initial probe 也讀取 9880 同一 window 的設定。[Simulation source](prepare_zoneplate_simulations.py)

---
