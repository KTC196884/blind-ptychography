# Blind ptychography

C++20 的兩個 solver 使用相同的 bilinear sampling、unitary FFT、detector mask、輸入及 history。每個 frame 以更新前的 O 和 P 同時計算兩個方向。原始 HDF5 與 [dataset 工具](datasets/README.md) 位於本機，正式結果在外部目錄。

## Build and run

從 repo 根目錄執行。macOS 可使用 Homebrew 安裝依賴。

```sh
brew install cmake fftw hdf5 nlohmann-json libomp
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j 2
ctest --test-dir build --output-on-failure
./build/run_epie compare-768 --plan
```

CMake 會為 Fixed ePIE 尋找 OpenMP。AppleClang 使用 Homebrew 的 `libomp`，若有自訂安裝位置，設定 CMake 時加入 `-DOpenMP_ROOT=/path/to/libomp`。兩個 solver 都使用 FP64 與 FFTW。Exact solver 不連結 OpenMP。CTest 會在非方形 grid 上比對 1、2、4 個 OpenMP threads 的場與 history，並以序列計算檢查最後一輪的 loss 與 gradient。

### Fixed ePIE 平行設定

[OpenMP](https://www.openmp.org/) 讓同一個 process 內的 CPU threads 共用資料、分工執行迴圈。這裡用 `#pragma omp parallel for` 分派工作。不同的 reconstruction 由獨立的 worker process 執行。

| 執行方式 | Processes | 每個 process 的 OpenMP threads | 每個新 plan 的 FFTW threads |
|---|---:|---:|---:|
| 單次 `run_epie` | 1 | 最多 4 | 2 |
| `run_epie compare-768` | 2 workers | 每個預設 2 | 2 |

`OMP_NUM_THREADS` 可覆寫 pixel 計算的上限，小 grid 會自動減少工作分區。CLI 預設 `OMP_WAIT_POLICY=PASSIVE`。單次執行可用 `--fft-threads N` 調整新 plan，從 checkpoint 讀取的 FFTW wisdom 與 thread 數優先。OpenMP 與 FFTW 分別控制 pixel loop 和 Fourier transform。若要比較兩版程式，使用相同初始場與順序，指定 `--wisdom-from` 指向舊 checkpoint 並另選輸出目錄。這樣會從第一輪開始，`--resume-from` 則會接續先前進度。

每張 frame 依指定順序更新，平行工作只切分同一張 frame 內的 rows。每輪結束後固定 O、P 重算 history。當 pixel 工作分區至少 4 個、frame 至少 2 張，兩張 frame 會以獨立的 FFTW workspace 同時計算，再依量測順序累加 loss 與 gradient。記憶體有限時可設 `OMP_NUM_THREADS=2`，使用單一 workspace。

移除 `--plan` 開始計算。每批只載入一份量測，fork 後 workers 唯讀共用。可用 `--through 10` 或 `--through 40` 限制終點。再次執行從已存的 checkpoint 接續。每個 checkpoint 的 P/O 和 history 必須成對存在。

[比較設定](reconstruction/acquisition_768.cpp) 固定 Cameraman 768、287 個位置、acquisition order，組合為 O2/P0、O2/P1、O3/P0、O3/P1、O4/P0，在 sweep 10、40、100 保存結果。Exact amplitude search 只保留單次執行介面。可用 `--object uniform_seed0` 選擇子集。

### 單次執行

單次計算使用不同輸出目錄。下例使用 40 輪的預存順序，兩個 solver 都支援 full 和 768。

```sh
./build/run_epie --output tmp/fixed --orders datasets/scan_orders_40.h5 --scan cameraman --window 768 --object uniform_seed0 --probe P0 --step 0.5 --order acquisition
./build/run_exact_epie --output tmp/exact --orders datasets/scan_orders_40.h5 --scan cameraman --window 768 --object uniform_seed0 --probe P0 --order acquisition
```

單次執行可選 `--report-error`、`--fft-threads N`，以及 `--resume-from FIELD.h5` 或 `--wisdom-from FIELD.h5`。接續時要求相同 solver、參數、history 與嚴格的 scan order 前綴。缺少 FFTW plan 時須明確指定 `--allow-new-plan`。Python 環境安裝 `requirements.txt` 後，執行 `python -m unittest discover -s tests`。

## Solvers

- [Fixed ePIE](reconstruction/epie.cpp) 以 α 乘上 P 的單幀負 gradient 並除以 object patch 的 peak amplitude 平方。以 β 乘上 O 的單幀負 gradient 並除以 probe 的 peak amplitude 平方。比較實驗兩者都設為 0.5。
- [Exact amplitude search](reconstruction/exact_epie.cpp) 排除 O1。每個 frame 同時選擇兩個步長，α 更新 P，β 更新 O。搜尋 α, β ≥ 0 上的原始 masked amplitude loss。預先計算 Fourier fields，使每個 trial 的預測為 $Z=A+αB+βC+αβD$，目標是 $g=‖|Z|-b‖²/2$。每次評估重新取 amplitude。分數位置的 object direction 使用 sampling adjoint 散射後重新取樣。A 沿用 projection 的結果，B、C、D 一次組好輸入，分別執行 2D FFT。連同 history，每個 frame 共 5 次 FFT 和 2 次 IFFT。
- **Minimum relative displacement** 在原始 loss 容差內，選擇 $h=α^2‖δP‖_F^2/‖P‖_F^2+β^2‖δO‖_F^2/‖O‖_F^2$ 最小的候選步長。分母取更新前的完整場，δO 在散射後計算。方向為零時該項為零。整個場為零且其方向非零時僅該場可更新，改以該步長的平方比較。
- [Branch and bound](reconstruction/amplitude_search.hpp) 將搜尋矩形分割。固定 β 時，$-b|Z|$ 對 α 為凹函數，可用弦線給下界。二次項的弦線誤差恰為 $w²t(1-t)‖B+βD‖²/2$，其中 w 是子區間寬，t 是局部座標。對 β 同理。以另一軸兩端的最大平方範數估計誤差，從四角 loss 的雙線性插值扣除兩個誤差界。在矩形四邊與內部駐點求此二次下界的最小值。此推導也適用於零 Fourier coefficient。
- 搜尋上界取自每個 frame。設 $K=‖A‖+‖b‖+\sqrt{2g(0,0)}$，所有優於或等於初始值的點都滿足 $‖αB+βC+αβD‖≤K$。令 $d_B=\min_{t≥0}‖B+tD‖$，同理定義 $d_C$。若 $‖D‖,d_B,d_C>0$，則 $α≤K/d_B+(‖C‖/‖D‖)(1+‖B‖/d_B)$。交換 B、C 得 β 上界。D 為零時改用線性模型。
- 只在下界 L 嚴格大於最佳可行值 U 時排除矩形。每個保留區域的直徑 ≤ 1e-4。將 $10^{-8}g(0,0)$ 的誤差預算平分，分別限制 $U-L$ 和該區域最小位移代表點的 loss 與 L 的差，超過就繼續細分。最後以實際採用步長的 loss 重算 gap。即使只有一個真解，容差內仍可能選到鄰近步長。初始 loss 為零時沿用原場，仍搜尋其他同值解，relative gap 記為零。程式使用 double 和數值保護量，未採 interval arithmetic。評估超過 100000 次或無法繼續細分就報錯。單幀下降不保證整輪 loss 下降。
- 若步長只透過一個組合影響預測，直接搜尋這個量。若 $B=rD$ 且 $r≤0$，可取 $x=β$、$y=α(β+r)$，在兩個區域搜尋 $A+xC+yD$。交換兩軸可處理 C 的退化情形。直徑限制作用在搜尋座標，原步長的解集合可能無界。當候選區接觸只能在無限遠逼近的邊界，程式會警告。此時 gap 相對於 infimum，更新只用有限可行步長。

## Results

`PTYCHO_RESULTS_ROOT` 可指定輸出目錄。預設為 iCloud Drive 的 `ptychography-results`。同一 results root 請使用單一機器寫入。以 `./build/run_epie collect` 更新 `runs.csv` 和 `metrics.h5`。

路徑例如 `cameraman_768/O2/P1/stepsize0/scan0/fixed_768/sweep100.h5`。對照表見 `parameters.json`，每組的 input keys 和來源見 `run.json`。

| 路徑 | 意義 |
|---|---|
| O1 | 全一 object |
| O2、O3、O4 | Uniform amplitude，依序為 seed 0、1、2 |
| P0、P1 | Uniform pupil、Gaussian pupil |
| stepsize0、stepsize1 | 固定 (0.5,0.5)、(1,1) |
| stepsize2 | 保留代碼 (2,2)，目前 batch 未使用 |
| scan0、scan1–3 | acquisition、random0–2 |
| fixed_768 | Fixed ePIE batch |

每個 `sweepN.h5` 保存未對齊的複數 obj、probe、實際順序與 FFTW plan。`history_sweepN.h5` 的 history 包含每輪結束後固定 P/O 重算的 full masked amplitude loss、兩個 gradient 的 Frobenius norm、兩個全場 peak。另存 shape 為 (N, frames) 的 `history/alpha`、`history/beta`，欄位按 `parameters/scan_orders` 的處理順序。Normalized gradient 以另一個完整場的 peak amplitude 一次方作分母。各 checkpoint 的 relative diffraction amplitude error 見 `metrics.json`。

Exact 另存同一 shape 的 `history/relative_displacement_sq`（上述 h）、`history/relative_gap`、`history/evaluations` 和 `history/region_counts`。依 sweep、frame 順序用 counts 切分 `history/regions`。每列前四欄是 x 下限、x 上限、y 下限、y 上限，後六欄按列排成 2×3 矩陣，乘上 $(α,β,αβ)^T$ 得到 $(x,y)^T$。一般情形即 $(α,β)$。這些區域涵蓋候選解，區域數量不代表解的數量。實際更新使用 `history/alpha` 和 `history/beta`。Exact 的 `parameters` 保存兩個 tolerance，並用 `minimum_relative_displacement=1` 標記選步規則。舊版 Exact checkpoint 無法直接續跑。
